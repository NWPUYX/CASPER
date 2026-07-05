"""Re-entry Consistency Loss (Phase 3 弱监督关键损失)

L_RCL = ||p_reentry_pred - p_reentry_observed||^2

不要求遮挡期间的跟踪真值,
只要求"目标重新出现时的位置"。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReentryConsistencyLoss(nn.Module):
    """重出现一致性损失
    
    L_RCL = ||p_reentry_pred - p_reentry_observed||^2
    
    仅在全遮挡帧 → 目标重新出现的过渡帧计算。
    预测位置取热力图的 argmax, 真值位置为目标重新出现时的中心坐标。
    """
    
    def __init__(self, H: int = 128, W: int = 160):
        super().__init__()
        self.H = H
        self.W = W
        
        # 坐标网格
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0, 1, H),
            torch.linspace(0, 1, W),
            indexing='ij',
        )
        self.register_buffer('grid_y', grid_y)  # [H, W]
        self.register_buffer('grid_x', grid_x)  # [H, W]
    
    def forward(
        self,
        heatmap: torch.Tensor,     # [B, H, W] 预测热力图
        p_reentry_gt: torch.Tensor,# [B, 2] 真值归一化中心位置
        is_reentry_frame: torch.Tensor,  # [B] bool mask
    ) -> torch.Tensor:
        """计算 RCL"""
        B = heatmap.shape[0]
        
        if not is_reentry_frame.any():
            return torch.tensor(0.0, device=heatmap.device, requires_grad=True)
        
        losses = []
        for b in range(B):
            if not is_reentry_frame[b]:
                continue
            
            # 预测位置: 热力图 argmax
            flat = heatmap[b].reshape(-1)
            max_idx = flat.argmax()
            pred_y = self.grid_y.reshape(-1)[max_idx]
            pred_x = self.grid_x.reshape(-1)[max_idx]
            pred = torch.stack([pred_y, pred_x])  # [2]
            
            # L2 损失
            gt = p_reentry_gt[b].clamp(0, 1)
            loss = F.mse_loss(pred, gt)
            losses.append(loss)
        
        if len(losses) > 0:
            return torch.stack(losses).mean()
        else:
            return torch.tensor(0.0, device=heatmap.device, requires_grad=True)


class PhysicsConsistencyLoss(nn.Module):
    """物理项一致性损失
    
    L_physics = ||D_physics - (p_reentry_obs - μ_prior)||^2
    
    约束: 物理先验偏移场应与实际的遮挡解除偏移方向一致
    """
    
    def __init__(self, H: int = 128, W: int = 160, lambda_phys: float = 0.1):
        super().__init__()
        self.lambda_phys = lambda_phys
        self.H = H
        self.W = W
    
    def forward(
        self,
        D_physics: torch.Tensor,     # [B, 1, H, W] 物理先验偏移场
        p_reentry_gt: torch.Tensor,  # [B, 2] 真实出视位置
        mu_prior: torch.Tensor,      # [B, 2] 惯性预测位置
        is_reentry_frame: torch.Tensor,
    ) -> torch.Tensor:
        """计算物理一致性损失"""
        if not is_reentry_frame.any():
            return torch.tensor(0.0, device=D_physics.device, requires_grad=True)
        
        losses = []
        for b in range(B):
            if not is_reentry_frame[b]:
                continue
            
            # 实际偏移向量
            actual_disp = p_reentry_gt[b] - mu_prior[b]  # [2]
            
            # D_physics 在目标位置处的值 (作为置信度)
            y_idx = int(p_reentry_gt[b, 0].item() * (self.H - 1))
            x_idx = int(p_reentry_gt[b, 1].item() * (self.W - 1))
            y_idx = y_idx.clamp(0, self.H - 1)
            x_idx = x_idx.clamp(0, self.W - 1)
            
            phys_value = D_physics[b, 0, y_idx, x_idx]
            
            # 物理先验应预测正确的偏移方向 (正相关)
            direction_correct = actual_disp.norm() * torch.sigmoid(phys_value)
            loss = -direction_correct  # 最大化方向一致性
            losses.append(loss)
        
        if len(losses) > 0:
            return torch.stack(losses).mean() * self.lambda_phys
        else:
            return torch.tensor(0.0, device=D_physics.device, requires_grad=True)
