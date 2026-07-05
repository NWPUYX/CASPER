"""Phase 3 训练器: 端到端联合微调"""

import torch
from torch.optim import AdamW
from src.trainers.base_trainer import BaseTrainer
from src.losses.causal_loss import CausalLoss
from src.losses.rcl_loss import ReentryConsistencyLoss, PhysicsConsistencyLoss


class End2EndPhase3Trainer(BaseTrainer):
    """Phase 3 训练: 端到端微调 (加入实测数据弱监督)"""
    
    def __init__(self, model, train_loader, val_loader=None, config=None, **kwargs):
        super().__init__(model, train_loader, val_loader, config, **kwargs)
        
        # 冻结低层 backbone
        for i, (name, param) in enumerate(model.mise.backbone.named_parameters()):
            if i < 0.6 * len(list(model.mise.backbone.parameters())):
                param.requires_grad = False
        
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.get('lr', 5e-5),
            weight_decay=config.get('weight_decay', 1e-4),
        )
        
        self.causal_loss = CausalLoss(
            lambda_occ=1.0, lambda_gmm=2.0, lambda_comp=0.5, lambda_phys=0.1,
        )
        self.rcl_loss = ReentryConsistencyLoss()
        self.phys_loss = PhysicsConsistencyLoss(
            lambda_phys=config.get('lambda_phys', 0.1),
        )
    
    def train_epoch(self) -> dict:
        epoch_loss = 0.0
        num_batches = 0
        
        for sequence in self.train_loader:
            sequence = sequence.to(self.device)
            B, T = sequence.frames.shape[:2]
            
            self.model.reset_state(B, self.device)
            seq_loss = 0.0
            
            for t in range(T):
                img_t = sequence.frames[:, t]
                cmds_t = [cmds[t] for cmds in sequence.tracking_cmds]
                
                output, aux = self.model.forward_step(
                    img_t, cmds_t, return_all=True,
                )
                
                # 弱监督: 仅使用重出现位置
                is_reentry = (sequence.occlusion_active[:, t-1].bool() 
                             if t > 0 else torch.zeros(B, dtype=torch.bool, device=self.device))
                
                if is_reentry.any():
                    # RCL
                    l_rcl = self.rcl_loss(
                        output.heatmaps[0],
                        sequence.target_bbox[:, t, :2].to(self.device),
                        is_reentry,
                    )
                    
                    # Physics consistency
                    l_phys = self.phys_loss(
                        aux['D_physics'],
                        sequence.target_bbox[:, t, :2].to(self.device),
                        output.task_vectors[0][:, :2],
                        is_reentry,
                    )
                    
                    seq_loss = seq_loss + l_rcl + l_phys
            
            self.optimizer.zero_grad()
            seq_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            
            epoch_loss += seq_loss.item()
            num_batches += 1
            self.global_step += 1
            
            if self.global_step % 50 == 0:
                self.log_metrics({'loss': seq_loss.item()}, prefix='train')
        
        return {'loss': epoch_loss / max(num_batches, 1)}
