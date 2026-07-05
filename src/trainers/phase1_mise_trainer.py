"""Phase 1 训练器: MISE 预训练"""

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from src.trainers.base_trainer import BaseTrainer
from src.losses.semantic_loss import SemanticLoss, SlotConsistencyLoss


class MISEPhase1Trainer(BaseTrainer):
    """Phase 1 训练: MISE 语义头 + Slot Attention 预训练"""
    
    def __init__(self, model, train_loader, val_loader=None, config=None, **kwargs):
        super().__init__(model, train_loader, val_loader, config, **kwargs)
        
        # 只训练 MISE 部分
        self.mise = model.mise
        
        # 优化器
        self.optimizer = AdamW(
            self.mise.parameters(),
            lr=config.get('lr', 3e-4),
            weight_decay=config.get('weight_decay', 1e-4),
        )
        
        # 调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('num_epochs', 100),
        )
        
        # 损失
        lambda_ce = config.get('lambda_ce', 1.0)
        lambda_slot = config.get('lambda_slot', 0.1)
        self.semantic_loss = SemanticLoss(lambda_ce=lambda_ce, lambda_slot=lambda_slot)
        self.slot_loss = SlotConsistencyLoss()
    
    def train_epoch(self) -> dict:
        """单 epoch 训练"""
        epoch_loss = 0.0
        num_batches = 0
        
        for batch_idx, sequence in enumerate(self.train_loader):
            sequence = sequence.to(self.device)
            B, T = sequence.frames.shape[:2]
            
            batch_loss = 0.0
            
            for t in range(T):
                img = sequence.frames[:, t]  # [B, 1, H, W]
                cmds_t = [cmds[t] for cmds in sequence.tracking_cmds]
                
                # MISE 前向
                scene_graph, z_task, energy_map, temporal_map, slots, slot_masks, f_global = \
                    self.mise(img, cmds_t)
                
                # 语义损失
                loss_dict = self.semantic_loss(
                    energy_pred=energy_map,
                    temporal_pred=temporal_map,
                    energy_gt=sequence.energy_gt[:, t],
                    temporal_gt=sequence.temporal_gt[:, t],
                )
                
                # Slot 一致性损失
                slot_consistency = self.slot_loss(slots, slot_masks)
                loss_dict['loss'] = loss_dict['loss'] + 0.1 * slot_consistency
                loss_dict['L_slot_consistency'] = slot_consistency
                
                loss = loss_dict['loss']
                batch_loss += loss
            
            # 平均损失
            batch_loss = batch_loss / T
            
            # 反向传播
            self.optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.mise.parameters(), 5.0)
            self.optimizer.step()
            
            epoch_loss += batch_loss.item()
            num_batches += 1
            
            # 日志
            self.global_step += 1
            if self.global_step % 50 == 0:
                self.log_metrics({'loss': batch_loss.item()}, prefix='train')
        
        self.scheduler.step()
        
        return {'loss': epoch_loss / max(num_batches, 1)}
    
    def validate(self) -> dict:
        """验证"""
        self.mise.eval()
        val_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for sequence in self.val_loader:
                sequence = sequence.to(self.device)
                
                for t in range(sequence.frames.shape[1]):
                    img = sequence.frames[:, t]
                    cmds_t = [cmds[t] for cmds in sequence.tracking_cmds]
                    
                    _, _, energy_map, temporal_map, slots, slot_masks, _ = \
                        self.mise(img, cmds_t)
                    
                    loss_dict = self.semantic_loss(
                        energy_pred=energy_map,
                        temporal_pred=temporal_map,
                        energy_gt=sequence.energy_gt[:, t],
                        temporal_gt=sequence.temporal_gt[:, t],
                    )
                    
                    val_loss += loss_dict['loss'].item()
                    num_batches += 1
        
        return {'loss': val_loss / max(num_batches, 1)}
