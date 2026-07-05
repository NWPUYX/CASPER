"""条件热力图融合: 从先验+偏移场生成最终出视概率分布"""

import torch
import torch.nn.functional as F
from typing import Tuple


def compute_heatmap(
    mu_prior: torch.Tensor,      # [B, 2] 基础高斯均值 (归一化)
    sigma_prior: float,          # 基础高斯标准差 (像素)
    D_physics: torch.Tensor,     # [B, 1, H, W] 物理偏移场
    D_residual: torch.Tensor,    # [B, 1, H, W] 残差偏移场
    H: int = 128, W: int = 160,
    gmm_mu: torch.Tensor = None,    # [B, n, 2] 可选 GMM 均值偏移
    gmm_sigma: torch.Tensor = None, # [B, n, 2] 可选 GMM 标准差
) -> torch.Tensor:
    """生成最终出视概率热力图
    
    步骤:
        1. 基础高斯: N(p|μ_prior + Δμ, σ_prior + Δσ)
        2. Log 空间加偏移场: logP = log(N_base) + D_physics + D_residual
        3. 全图 softmax 归一化
    
    Returns:
        P: [B, H, W] 出视概率热力图 (归一化)
    """
    B = mu_prior.shape[0]
    device = mu_prior.device
    
    # 1. 坐标网格
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(0, 1, H, device=device),
        torch.linspace(0, 1, W, device=device),
        indexing='ij',
    )  # [H, W]
    
    # 2. 基础高斯
    mu = mu_prior.clone()  # [B, 2]
    if gmm_mu is not None:
        mu = mu + gmm_mu.mean(dim=1)  # 融合 GMM 期望
    
    # 生成各向同性高斯
    sigma_h = sigma_prior / H
    sigma_w = sigma_prior / W
    
    log_N_list = []
    for b in range(B):
        dy = grid_y - mu[b, 0].clamp(0, 1)
        dx = grid_x - mu[b, 1].clamp(0, 1)
        log_N = -(dy**2 / (2*sigma_h**2 + 1e-8) + dx**2 / (2*sigma_w**2 + 1e-8))
        log_N_list.append(log_N)
    
    log_N = torch.stack(log_N_list)  # [B, H, W]
    
    # 3. 融合偏移场 (Log 空间)
    D_physics_sq = D_physics.squeeze(1)   # [B, H, W]
    D_residual_sq = D_residual.squeeze(1) # [B, H, W]
    
    log_P = log_N + D_physics_sq + D_residual_sq
    
    # 4. 全图 softmax 归一化
    log_P_flat = log_P.reshape(B, -1)  # [B, H*W]
    P_flat = F.softmax(log_P_flat, dim=-1)  # [B, H*W]
    P = P_flat.reshape(B, H, W)  # [B, H, W]
    
    return P
