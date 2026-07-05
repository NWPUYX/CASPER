"""记忆污染约束损失"""

import torch
import torch.nn as nn


class MemoryLoss(nn.Module):
    """记忆污染约束损失
    
    全遮挡时, 外观记忆应保持稳定 (特征不变):
    L_mem = ||M_app[t] - detach(M_app[t-1])||^2
    
    运动记忆可部分更新 (通过 Ppre), 语义记忆由推理模块更新。
    """
    
    def __init__(self, lambda_mem: float = 0.1):
        super().__init__()
        self.lambda_mem = lambda_mem
        self.register_buffer('prev_M_app', None)
    
    def forward(
        self,
        M_app_t: torch.Tensor,   # [N, d_app] 当前外观记忆
        alpha_occ: float,        # 平均遮挡置信度
    ) -> torch.Tensor:
        """计算记忆污染约束损失"""
        if self.prev_M_app is not None and alpha_occ > 0.5:
            # 高遮挡时强制外观记忆稳定
            diff = (M_app_t - self.prev_M_app).norm(dim=-1)
            loss = diff.mean() * self.lambda_mem
        else:
            loss = torch.tensor(0.0, device=M_app_t.device)
        
        self.prev_M_app = M_app_t.detach().clone()
        return loss
