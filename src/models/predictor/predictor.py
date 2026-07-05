"""Event Predictor 完整模块 (Module 2-3)"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .physics_prior import PhysicsPriorGenerator
from .pcrf_unet import PCRFUNet
from .heatmap_fusion import compute_heatmap


class EventPredictor(nn.Module):
    """事件驱动出视预测器 (Module 2-3)
    
    三步:
        1. PhysicsPriorGenerator → D_physics
        2. PCRF UNet → D_residual
        3. HeatmapFusion → P
    """
    
    def __init__(self, H: int = 128, W: int = 160, d_mem: int = 128):
        super().__init__()
        
        # 1. 物理先验项
        self.physics_prior = PhysicsPriorGenerator(H=H, W=W)
        
        # 2. PCRF 残差偏移场 UNet (创新 3)
        self.pcrf_unet = PCRFUNet(base_channels=16, depth=4)
        
        # 3. 条件编码器: c_mem + 干扰状态 → 32 维条件向量
        self.cond_encoder = nn.Sequential(
            nn.Linear(d_mem + 64, 64),  # 128 + 2*K'
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        
        self.H = H
        self.W = W
    
    def forward(
        self,
        target_last_center: torch.Tensor,  # [B, 2] 归一化中心
        v_target_last: torch.Tensor,       # [B, 2] 最后速度
        v_eject: torch.Tensor,             # [B, 2] 诱饵弹射方向
        t_since_occ: torch.Tensor,         # [B] 遮挡持续帧数
        c_mem: torch.Tensor,               # [B, d_out] 记忆上下文
        decoy_positions: torch.Tensor,     # [B, K', 2] 干扰位置
        p_occ: torch.Tensor,               # [B, K'] 遮挡概率
        gmm_mu: Optional[torch.Tensor] = None,
        gmm_sigma: Optional[torch.Tensor] = None,
        sigma_prior: float = 50.0,         # 基础高斯标准差 (像素)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """生成出视概率热力图
        
        Returns:
            P:           [B, H, W] 最终概率热力图
            D_physics:   [B, 1, H, W] 物理先验偏移场
            D_residual:  [B, 1, H, W] 残差偏移场
        """
        B = target_last_center.shape[0]
        device = target_last_center.device
        
        # 1. 物理先验项
        D_physics = self.physics_prior(
            target_last_center, v_target_last, v_eject, t_since_occ
        ).unsqueeze(1)  # [B, 1, H, W]
        
        # 2. 编码条件
        decoy_state = decoy_positions.reshape(B, -1)  # [B, K'*2]
        # 将 decoy_state 填充/截断到固定 64 维, 以匹配 cond_encoder 输入
        target_decoy_dim = 64
        if decoy_state.shape[-1] < target_decoy_dim:
            decoy_state = F.pad(decoy_state, (0, target_decoy_dim - decoy_state.shape[-1]))
        elif decoy_state.shape[-1] > target_decoy_dim:
            decoy_state = decoy_state[..., :target_decoy_dim]
        cond_raw = torch.cat([c_mem, decoy_state], dim=-1)  # [B, d_mem + 64]
        cond = self.cond_encoder(cond_raw)  # [B, 32]
        
        # 3. PCRF 残差偏移场
        D_residual = self.pcrf_unet(D_physics, cond)  # [B, 1, H, W]
        
        # 4. 热力图融合
        P = compute_heatmap(
            target_last_center, sigma_prior,
            D_physics, D_residual,
            self.H, self.W,
            gmm_mu, gmm_sigma,
        )
        
        return P, D_physics, D_residual
