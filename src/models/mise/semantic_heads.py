"""三路并行语义头: 能量 / 时序 / 拓扑"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPConv(nn.Sequential):
    """ASPP 空洞卷积"""
    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        modules = [
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        ]
        super().__init__(*modules)


class ASPP(nn.Module):
    """空洞空间金字塔池化"""
    def __init__(self, in_channels: int, out_channels: int = 256, dilations: list = None):
        super().__init__()
        if dilations is None:
            dilations = [6, 12, 18]
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.conv2 = ASPPConv(in_channels, out_channels, dilations[0])
        self.conv3 = ASPPConv(in_channels, out_channels, dilations[1])
        self.conv4 = ASPPConv(in_channels, out_channels, dilations[2])
        
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.ReLU(),
        )
        
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        
        feat5 = self.image_pool(x)
        feat5 = F.interpolate(feat5, size=feat1.shape[-2:], mode='bilinear', align_corners=False)
        
        out = torch.cat([feat1, feat2, feat3, feat4, feat5], dim=1)
        return self.project(out)


class SemanticHead(nn.Module):
    """单路语义头: ASPP + 上采样
    
    输入: 高层特征 [B, 1280, H/32, W/32]
    输出: 语义图  [B, num_classes, H/4, W/4]
    
    上采样路径: H/32 → H/8 (4x) → H/4 (2x)
    """
    def __init__(self, in_channels: int = 1280, num_classes: int = 4,
                 low_level_channels: int = 48):
        super().__init__()
        
        self.aspp = ASPP(in_channels, 256)
        
        # 低层特征融合
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )
        
        # 上采样 decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # H/8 -> H/4
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, 1),
        )
    
    def forward(self, x: torch.Tensor, F_low: torch.Tensor) -> torch.Tensor:
        aspp_out = self.aspp(x)
        
        # 低层特征对齐
        low_feat = self.low_level_proj(F_low)
        aspp_out = F.interpolate(aspp_out, size=low_feat.shape[-2:],
                                 mode='bilinear', align_corners=False)
        
        # 融合 + 上采样
        fused = torch.cat([aspp_out, low_feat], dim=1)
        out = self.decoder(fused)
        
        return out  # [B, num_classes, H/4, W/4]


class SemanticHeads(nn.Module):
    """三路并行语义头
    
    输出:
        energy_map:   [B, 4, H/4, W/4]   能量语义 (4 类)
        temporal_map: [B, 5, H/4, W/4]   时序语义 (5 类)
        topo_feat:    [B, 4, H/4, W/4]   拓扑特征 (用于 slot attention 辅助)
    """
    
    def __init__(self, in_channels: int = 1280, low_level_channels: int = 48):
        super().__init__()
        
        self.energy_head = SemanticHead(in_channels, num_classes=4, low_level_channels=low_level_channels)
        self.temporal_head = SemanticHead(in_channels, num_classes=5, low_level_channels=low_level_channels)
        self.topo_feat_head = SemanticHead(in_channels, num_classes=4, low_level_channels=low_level_channels)
    
    def forward(self, F_high: torch.Tensor, F_low: torch.Tensor) -> tuple:
        """返回三路语义图"""
        energy_map = self.energy_head(F_high, F_low)      # [B, 4, H/4, W/4]
        temporal_map = self.temporal_head(F_high, F_low)  # [B, 5, H/4, W/4]
        topo_feat = self.topo_feat_head(F_high, F_low)    # [B, 4, H/4, W/4]
        
        return energy_map, temporal_map, topo_feat
