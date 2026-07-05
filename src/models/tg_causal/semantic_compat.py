"""语义相容性检查: 度量学习"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticCompatibility(nn.Module):
    """语义相容性检查
    
    比较遮挡源类别与被遮挡目标之间是否语义兼容。
    通过对比学习训练:
        正样本: (被困目标, 有效遮挡源)
        负样本: (被困目标, 非遮挡源)
    
    使用双线性相似度: s = h_target^T · W · h_j
    """
    
    def __init__(self, d_out: int = 128):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d_out, d_out))
        nn.init.xavier_normal_(self.W)
    
    def forward(
        self,
        h_target: torch.Tensor,  # [B, d_out]
        h_j: torch.Tensor,       # [B, K', d_out] 候选干扰隐状态
    ) -> torch.Tensor:
        """计算目标与每个候选干扰的语义相容性得分
        
        Returns:
            s_compat: [B, K'] 归一化到 [-1, 1]
        """
        # 双线性: h_target^T · W · h_j
        s = torch.matmul(h_target.unsqueeze(1), self.W.unsqueeze(0))  # [B, 1, d_out]
        s = torch.matmul(s, h_j.transpose(-2, -1)).squeeze(1)         # [B, K']
        
        # L2 归一化
        s = s / (s.norm(dim=-1, keepdim=True) + 1e-8)
        return s  # [B, K']
