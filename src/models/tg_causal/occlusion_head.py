"""遮挡源预测头: 预测哪个干扰节点遮挡了目标"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OcclusionSourcePredictor(nn.Module):
    """遮挡源预测头
    
    输入:
        h_target: [B, d_out] — 目标节点的 TGAT 隐状态
        h_all:    [B, K, d_out] — 所有节点的隐状态
        c_mem:    [B, d_out] — 记忆上下文
        decoy_idx:[K'] — 干扰节点索引列表
    输出:
        p_occ:    [B, K'] — 每个干扰节点的遮挡概率 (softmax 归一化)
    
    架构: 对每个目标-干扰对, 拼接特征后过 MLP 得到单 logit
    """
    
    def __init__(self, d_out: int = 128):
        super().__init__()
        
        self.feat_mlp = nn.Sequential(
            nn.Linear(d_out * 2, d_out),
            nn.ReLU(),
            nn.Linear(d_out, 1),
        )
    
    def forward(
        self,
        h_target: torch.Tensor,    # [B, d_out]
        h_all: torch.Tensor,       # [B, K, d_out]
        c_mem: torch.Tensor,       # [B, d_out]
        decoy_idx: list,           # [K'] 干扰节点索引
    ) -> torch.Tensor:
        """返回每个干扰节点的遮挡概率
        
        Returns:
            p_occ: [B, K'] 软max 归一化
        """
        B = h_target.shape[0]
        
        # 注入记忆上下文 (残差)
        h_target_aug = h_target + 0.1 * c_mem  # [B, d_out]
        
        if len(decoy_idx) == 0:
            # 无干扰源时返回空概率分布
            return torch.zeros(B, 0, device=h_target.device)
        
        logits = []
        for j in decoy_idx:
            h_j = h_all[:, j]  # [B, d_out]
            pair_feat = torch.cat([h_target_aug, h_j], dim=-1)  # [B, 2*d_out]
            logit = self.feat_mlp(pair_feat).squeeze(-1)  # [B]
            logits.append(logit)
        
        logits = torch.stack(logits, dim=-1)  # [B, K']
        p_occ = F.softmax(logits, dim=-1)     # [B, K']
        
        return p_occ
