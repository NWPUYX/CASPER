"""GMM 态势转移预测头: 预测遮挡解除时的目标相对位移"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.time_encoding import TimeEncoder


class GMMTransitionPredictor(nn.Module):
    """GMM 态势转移预测头
    
    预测: 遮挡解除时目标与遮挡源的相对位移 GMM 参数
    输出: n_components 个二维高斯分量的均值、标准差、权重
    """
    
    def __init__(self, d_out: int = 128, n_components: int = 5):
        super().__init__()
        self.n_components = n_components
        
        self.time_enc = TimeEncoder(32)
        
        self.fc = nn.Sequential(
            nn.Linear(d_out * 2 + 32, 128),
            nn.ReLU(),
        )
        
        self.fc_mu = nn.Linear(128, n_components * 2)
        self.fc_sigma = nn.Linear(128, n_components * 2)
        self.fc_weight = nn.Linear(128, n_components)
    
    def forward(
        self,
        h_target: torch.Tensor,     # [B, d_out]
        h_occ_source: torch.Tensor, # [B, d_out] 遮挡源(概率最大)的隐状态
        delta_t: torch.Tensor,      # [B] 距遮挡开始帧数
    ) -> tuple:
        """
        Returns:
            mu:     [B, n_components, 2] 均值 (像素偏移)
            sigma:  [B, n_components, 2] 标准差
            weight: [B, n_components] 混合权重
        """
        B = h_target.shape[0]
        
        # 时间编码
        t_enc = self.time_enc(delta_t.float()).squeeze(1)  # [B, 32]
        
        # 特征融合
        feat = torch.cat([h_target, h_occ_source, t_enc], dim=-1)
        feat = self.fc(feat)
        
        # GMM 参数
        mu = self.fc_mu(feat).reshape(B, self.n_components, 2)          # [B, n, 2]
        sigma = F.softplus(self.fc_sigma(feat).reshape(B, self.n_components, 2)) + 1e-4
        weight = F.softmax(self.fc_weight(feat), dim=-1)                # [B, n]
        
        return mu, sigma, weight
