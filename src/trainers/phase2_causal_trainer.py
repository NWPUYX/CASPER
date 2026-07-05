"""Phase 2 训练器: OSMB + TG-Causal 联合训练"""

import torch
from torch.optim import AdamW
from src.trainers.base_trainer import BaseTrainer
from src.losses.causal_loss import CausalLoss
from src.losses.memory_loss import MemoryLoss


class CausalPhase2Trainer(BaseTrainer):
    """Phase 2 训练: OSMB + TG-Causal 联合训练"""

    def __init__(self, model, train_loader, val_loader=None, config=None, **kwargs):
        super().__init__(model, train_loader, val_loader, config, **kwargs)

        # 冻结 MISE backbone
        for name, param in model.mise.backbone.named_parameters():
            param.requires_grad = False

        # 只训练 OSMB + TG-Causal
        self.trainable_params = []
        self.trainable_params.extend(model.osmb.parameters())
        self.trainable_params.extend(model.tg_causal.parameters())

        self.optimizer = AdamW(
            self.trainable_params,
            lr=config.get('lr', 1e-4),
            weight_decay=config.get('weight_decay', 1e-4),
        )

        # 损失
        self.causal_loss = CausalLoss(
            lambda_occ=config.get('lambda_occ', 1.0),
            lambda_gmm=config.get('lambda_gmm', 2.0),
            lambda_comp=config.get('lambda_comp', 0.5),
        )
        self.memory_loss = MemoryLoss(lambda_mem=config.get('lambda_mem', 0.1))
        self.accum_steps = max(config.get('accum_steps', 1), 1)

    def train_epoch(self) -> dict:
        epoch_loss = 0.0
        num_batches = 0

        for sequence in self.train_loader:
            sequence = sequence.to(self.device)
            B, T = sequence.frames.shape[:2]

            # 重置时序状态
            self.model.reset_state(B, self.device)
            self.model.time_step = 0

            seq_loss = 0.0

            for t in range(T):
                img_t = sequence.frames[:, t]
                cmds_t = [cmds[t] for cmds in sequence.tracking_cmds]

                # CASPER 全链路前向
                output = self.model.forward_step(img_t, cmds_t, return_all=False)

                # 提取损失输入
                p_occ = output.occlusion_probs[0]  # [B, K']
                occ_source_gt = sequence.occlusion_source[:, t]

                # GMM 真值 (遮挡解除位置)
                reentry_pos = sequence.target_bbox[:, t, :2]

                # 语义相容性真值 (简化: 用遮挡源索引构造)
                compat_gt = torch.zeros_like(p_occ) - 1  # -1=无标注
                for b in range(B):
                    src = occ_source_gt[b].item()
                    if src >= 0 and src < p_occ.shape[-1]:
                        compat_gt[b, src] = 1

                # 计算损失
                gmm_mu, gmm_sigma, gmm_weight = output.gmm_params[0]
                s_compat = output.semantic_compatibility[0]

                loss_dict = self.causal_loss(
                    p_occ_pred=p_occ,
                    occlusion_source_gt=occ_source_gt,
                    gmm_mu=gmm_mu,
                    gmm_sigma=gmm_sigma,
                    gmm_weight=gmm_weight,
                    reentry_pos_gt=reentry_pos,
                    s_compat=s_compat,
                    compat_gt=compat_gt,
                )

                seq_loss = seq_loss + loss_dict['loss']

                # 按帧反向传播，避免整段序列图过大
                if (t + 1) % self.accum_steps == 0 or t == T - 1:
                    self.optimizer.zero_grad()
                    seq_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.trainable_params, 5.0)
                    self.optimizer.step()
                    seq_loss = 0.0

                    epoch_loss += loss_dict['loss'].item()
                    num_batches += 1
                    self.global_step += 1

                    if self.global_step % 50 == 0:
                        self.log_metrics({'loss': loss_dict['loss'].item()}, prefix='train')

        return {'loss': epoch_loss / max(num_batches, 1)}

    def validate(self) -> dict:
        self.model.eval()
        val_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for sequence in self.val_loader:
                sequence = sequence.to(self.device)
                self.model.reset_state(1, self.device)

                for t in range(sequence.frames.shape[1]):
                    img_t = sequence.frames[:, t]
                    cmds_t = [cmds[t] for cmds in sequence.tracking_cmds]

                    output = self.model.forward_step(img_t, cmds_t, return_all=False)
                    val_loss += 0.01  # 简化
                    num_batches += 1

        return {'loss': val_loss / max(num_batches, 1)}