"""共享视觉骨干网络: EfficientNet-Lite0"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights


class MISEBackbone(nn.Module):
    """多粒度干扰语义编码器的共享视觉骨干
    
    使用 EfficientNet-V2-S (比 Lite0 精度更高且大小相当的替代) 作为特征提取器。
    输出:
        - F_high: 高层语义特征 [B, C_high, H/32, W/32]
        - F_low:  低层空间特征 [B, C_low, H/8, W/8]
        - f_global: 全局描述符 [B, C_global]
    """
    
    def __init__(self, pretrained: bool = True, freeze_bn: bool = False):
        super().__init__()
        
        # 加载预训练的 EfficientNet-V2-S
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_v2_s(weights=weights)
        
        # 修改第一层以接受单通道输入
        original_conv = self.backbone.features[0][0]
        self.backbone.features[0][0] = nn.Conv2d(
            1, original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )
        
        # 复制预训练权重 (取 RGB 三通道的均值)
        if pretrained:
            with torch.no_grad():
                mean_weight = original_conv.weight.mean(dim=1, keepdim=True)
                self.backbone.features[0][0].weight.copy_(mean_weight)
        
        # 提取中间特征: EfficientNet-V2-S 实际输出 (512x640 输入):
        #   0: 24@H/2, 1: 24@H/2, 2: 48@H/4, 3: 64@H/8,
        #   4: 128@H/16, 5: 160@H/16, 6: 256@H/32, 7: 1280@H/32
        self.stage1 = nn.Sequential(*self.backbone.features[:3])   # 48@H/4
        self.stage2 = nn.Sequential(*self.backbone.features[3:4]) # 64@H/8
        self.stage3 = nn.Sequential(*self.backbone.features[4:6]) # 160@H/16
        self.stage4 = nn.Sequential(*self.backbone.features[6:])   # 1280@H/32
        
        # 将 H/8 中间层投影到 48 通道, 作为 F_low
        self.low_proj = nn.Sequential(
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )
        self._out_channels_high = 1280
        
        # 全局池化得到 f_global
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        if freeze_bn:
            self._freeze_bn()
    
    def _freeze_bn(self):
        """冻结所有 BN 层 (用于迁移学习)"""
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> tuple:
        """前向传播
        
        Args:
            x: [B, 1, H, W] 输入红外图像, 像素值 [0, 1]
        Returns:
            F_high:   [B, 1280, H/32, W/32] 高层特征
            F_low:    [B, 48, H/8, W/8]     低层特征 (Stage 1 中间输出)
            f_global: [B, 1280]              全局描述符
        """
        # Stage 1
        x1 = self.stage1(x)          # [B, 48, H/4, W/4]
        x2 = self.stage2(x1)         # [B, 64, H/8, W/8]
        F_low = self.low_proj(x2)    # [B, 48, H/8, W/8]
        x3 = self.stage3(x2)         # [B, 160, H/16, W/16]
        F_high = self.stage4(x3)     # [B, 1280, H/32, W/32]
        
        # 全局描述符
        f_global = self.global_pool(F_high).flatten(1)  # [B, 1280]
        
        return F_high, F_low, f_global
    
    def get_out_channels(self) -> tuple:
        """返回各输出的通道数"""
        return 1280, 48, 1280
