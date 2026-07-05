"""Phase 1 损失: 三路语义 CE + slot 一致性"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticLoss(nn.Module):
    """语义损失: 三路 pixel-level CE + slot 帧间一致性
    
    L_1 = λ_ce · (L_energy + L_temp + L_topo) + λ_slot · L_slot_consistency
    """
    
    def __init__(self, lambda_ce: float = 1.0, lambda_slot: float = 0.1):
        super().__init__()
        self.lambda_ce = lambda_ce
        self.lambda_slot = lambda_slot
        
        # 各类别权重 (能量4类/时序5类可以不均衡)
        self.energy_weights = torch.tensor([0.1, 1.0, 1.0, 0.5])  # 背景少给权重
        self.temporal_weights = torch.tensor([0.1, 1.0, 1.0, 0.5, 0.5])
    
    def forward(
        self,
        energy_pred: torch.Tensor,   # [B, 4, H/4, W/4]
        temporal_pred: torch.Tensor, # [B, 5, H/4, W/4]
        energy_gt: torch.Tensor,     # [B, 1, H/4, W/4] 或 [B, H/4, W/4]
        temporal_gt: torch.Tensor,   # [B, 1, H/4, W/4] 或 [B, H/4, W/4]
        slot_consistency: torch.Tensor = None,  # slot 跨帧对应损失
    ) -> dict:
        """返回损失字典"""
        losses = {}
        
        # 1. 能量语义 CE
        energy_gt_sq = energy_gt.squeeze(1) if energy_gt.dim() == 4 else energy_gt  # [B, H/4, W/4]
        L_energy = F.cross_entropy(
            energy_pred, energy_gt_sq.long(),
            weight=self.energy_weights.to(energy_pred.device),
        )
        losses['L_energy'] = L_energy
        
        # 2. 时序语义 CE
        temporal_gt_sq = temporal_gt.squeeze(1) if temporal_gt.dim() == 4 else temporal_gt
        L_temp = F.cross_entropy(
            temporal_pred, temporal_gt_sq.long(),
            weight=self.temporal_weights.to(temporal_pred.device),
        )
        losses['L_temp'] = L_temp
        
        # 3. 拓扑损失 (简化: 使用能量头的第二个输出, 实际拓扑应来自 graph constructor)
        L_topo = (L_energy + L_temp) * 0.5  # 占位, 实际图监督从 gt 图谱计算
        losses['L_topo'] = L_topo
        
        # 4. Slot 一致性
        if slot_consistency is not None:
            losses['L_slot'] = slot_consistency * self.lambda_slot
        else:
            losses['L_slot'] = torch.tensor(0.0, device=energy_pred.device)
        
        # 总损失
        losses['loss'] = (self.lambda_ce * (L_energy + L_temp + L_topo) 
                         + losses['L_slot'])
        
        return losses


class SlotConsistencyLoss(nn.Module):
    """Slot 帧间一致性损失: 鼓励相同 slot 在不同帧间跟踪同一实体
    
    通过匈牙利匹配对齐相邻帧的 slot assignments。
    对匹配上的 slot 对计算特征差异作为一致性损失。
    """
    
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.register_buffer('prev_slots', None)
    
    def forward(
        self,
        slots_t: torch.Tensor,  # [B, K, d_model] 当前帧 slots
        masks_t: torch.Tensor,  # [B, K, H_f, W_f] 当前帧 masks
    ) -> torch.Tensor:
        """返回标量损失"""
        B, K, d = slots_t.shape
        
        if self.prev_slots is not None and self.prev_slots.shape == slots_t.shape:
            # 计算帧间 slot 匹配的 cosine 代价
            slots_prev = self.prev_slots  # [B, K, d]
            
            # 对每个 batch: K×K 代价矩阵
            loss_per_batch = []
            for b in range(B):
                cos_sim = F.cosine_similarity(
                    slots_t[b].unsqueeze(1),  # [K, 1, d]
                    slots_prev[b].unsqueeze(0),  # [1, K, d]
                    dim=-1,
                )  # [K, K]
                
                cost = 1.0 - cos_sim
                
                # 匈牙利匹配 (Python 循环, batch 小时可接受)
                from scipy.optimize import linear_sum_assignment
                row_idx, col_idx = linear_sum_assignment(cost.cpu().detach().numpy())
                
                # 匹配上的 slot 对的特征差异
                matched_loss = (slots_t[b, row_idx] - slots_prev[b, col_idx]).norm(dim=-1).mean()
                loss_per_batch.append(matched_loss)
            
            loss = torch.stack(loss_per_batch).mean()
        else:
            loss = torch.tensor(0.0, device=slots_t.device)
        
        # 更新缓存
        self.prev_slots = slots_t.detach().clone()
        
        return loss
