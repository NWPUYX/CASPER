"""PCRF: Physics-Conditioned Residual Field ★ 核心创新 3

物理先验引导的残差偏移场 UNet。
将目标出视位置预测分解为"物理先验项 + 学习残差项":
    P(p|...) ∝ N(p|μ_prior) · exp( D_physics(p) + D_residual(p) )

D_physics: 可微分物理模型 (PhysicsPriorGenerator)
D_residual: 小型条件 UNet (由记忆上下文 + 干扰状态调制)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv2d + BN + ReLU) × 2"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DownBlock(nn.Module):
    """下采样块: Conv + MaxPool"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x: torch.Tensor) -> tuple:
        feat = self.conv(x)
        return self.pool(feat), feat


class UpBlock(nn.Module):
    """上采样块: Upsample + Skip + Conv"""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # 处理尺寸不匹配 (pad 到 skip 的尺寸)
        diff_y = skip.shape[-2] - x.shape[-2]
        diff_x = skip.shape[-1] - x.shape[-1]
        x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                      diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation: γ·x + β"""
    def __init__(self, in_ch: int):
        super().__init__()
        self.gamma = nn.Linear(32, in_ch)
        self.beta = nn.Linear(32, in_ch)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma(cond).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(cond).unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class PCRFUNet(nn.Module):
    """物理先验引导的条件残差 UNet
    
    输入:
        D_physics: [B, 1, H, W] — 物理先验偏移场
        cond:      [B, 32]      — 条件向量 (编码后的 c_mem + 干扰状态)
    输出:
        D_residual:[B, 1, H, W] — 残差偏移场
    
    架构: 4 层 UNet + FiLM 条件调制
    """
    
    def __init__(self, base_channels: int = 16, depth: int = 4):
        super().__init__()
        self.depth = depth
        
        # 编码器
        self.inc = DoubleConv(1, base_channels)
        self.downs = nn.ModuleList()
        self.films = nn.ModuleList()
        
        ch = base_channels
        for i in range(depth):
            self.downs.append(DownBlock(ch, ch * 2))
            self.films.append(FiLMBlock(ch * 2))
            ch = ch * 2
        
        # 底部
        self.bottleneck = DoubleConv(ch, ch)
        self.bottleneck_film = FiLMBlock(ch)
        
        # 解码器
        self.ups = nn.ModuleList()
        for i in range(depth):
            skip_ch = base_channels * (2 ** (depth - i))
            out_ch = base_channels * (2 ** (depth - i - 1))
            self.ups.append(UpBlock(ch, skip_ch, out_ch))
            ch = out_ch
        
        # 输出
        self.outc = nn.Conv2d(ch, 1, kernel_size=1)
        
        # 残差幅值约束
        self.eps = nn.Parameter(torch.tensor(0.5))
    
    def forward(
        self,
        D_physics: torch.Tensor,  # [B, 1, H, W]
        cond: torch.Tensor,       # [B, 32]
    ) -> torch.Tensor:
        """返回残差偏移场"""
        # 编码器
        x = self.inc(D_physics)
        skips = []
        
        for i in range(self.depth):
            x, feat = self.downs[i](x)
            x = self.films[i](x, cond)
            skips.append(feat)
        
        # 底部
        x = self.bottleneck(x)
        x = self.bottleneck_film(x, cond)
        
        # 解码器
        for i in range(self.depth):
            x = self.ups[i](x, skips[-(i + 1)])
        
        # 输出 + 幅值约束
        D_residual = torch.tanh(self.outc(x))  # [B, 1, H, W]
        D_residual = D_residual * self.eps.abs()
        
        return D_residual  # [B, 1, H, W]
