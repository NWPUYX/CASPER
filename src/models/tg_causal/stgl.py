"""STGL: State-Transition Graph Layer ★ 核心创新 2

受物理约束的时序图状态转移层。
嵌入领域约束矩阵 T, 在 Softmax 之前对非法转移注入 -∞ mask,
使得模型永远不会预测物理上不可能的边类型转移。

约束矩阵 (M=4 种边类型):
    0: 伴飞     1: 分离     2: 包络     3: 遮挡
    
    允许转移:
        0 ↔ 1
        1 ↔ 2
        2 ↔ 3
    不允许:
        0 → 2, 0 → 3, 1 → 3, 2 → 0, 3 → 0, 3 → 1
    
    自适应松弛: 训练中期加入 Gumbel 噪声
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateTransitionGraphLayer(nn.Module):
    """受物理约束的图状态转移层
    
    输入:
        edge_feat:       [B, E, 2*d_node] 边特征
        edge_type_prev:  [B, E] 上一帧的边类型 {0,1,2,3}
    输出:
        edge_type_probs: [B, E, M] 当前帧边类型概率 (受约束)
    """
    
    def __init__(self, d_node: int = 64, M: int = 4):
        super().__init__()
        self.M = M
        
        # 物理转移约束矩阵
        self.register_buffer('T_constraint', self._build_T_matrix())
        
        # Gumbel 温度参数 (训练时调整)
        self.register_buffer('tau', torch.tensor(0.5))
        self.tau_min = 0.1
        self.tau_max = 1.0
        
        # 边类型预测
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_node * 2, 64),
            nn.ReLU(),
            nn.Linear(64, M),
        )
    
    def _build_T_matrix(self) -> torch.Tensor:
        """构建 M×M 转移约束矩阵
        
        T[i][j] = 0  → 允许 (Softmax 前加 0)
        T[i][j] = -1e9 → 不允许 (Softmax 后 ≈ 0)
        
        转移规则:
            伴飞(0) ↔ 分离(1) ↔ 包络(2) ↔ 遮挡(3)
        """
        T = torch.full((4, 4), -1e9, dtype=torch.float32)
        
        allowed = [
            (0, 0), (0, 1),            # 伴飞 → 伴飞/分离
            (1, 0), (1, 1), (1, 2),    # 分离 → 伴飞/分离/包络
            (2, 1), (2, 2), (2, 3),    # 包络 → 分离/包络/遮挡
            (3, 2), (3, 3),            # 遮挡 → 包络/遮挡
        ]
        for i, j in allowed:
            T[i][j] = 0.0
        
        return T  # [M, M]
    
    def set_tau(self, epoch: int, total_epochs: int, warmup: int = 5):
        """设置 Gumbel 松弛的温度
        
        Epoch 0-5: tau = 0.1 (硬约束)
        Epoch 5-20: tau 线性增加到 1.0
        Epoch 20+: tau = 1.0
        """
        if epoch < warmup:
            new_tau = self.tau_min
        else:
            progress = (epoch - warmup) / (total_epochs - warmup)
            new_tau = self.tau_min + progress * (self.tau_max - self.tau_min)
        
        self.tau = torch.clamp(torch.tensor(new_tau), self.tau_min, self.tau_max)
    
    def forward(
        self,
        edge_feat: torch.Tensor,         # [B, E, 2*d_node]
        edge_type_prev: torch.Tensor,    # [B, E]
        adaptive: bool = True,
    ) -> torch.Tensor:
        """受限边类型预测
        
        Returns:
            edge_type_probs: [B, E, M] 概率分布 (非法转移 ≈ 0)
        """
        B, E, _ = edge_feat.shape
        
        # 1. 无约束的 logits
        logits = self.edge_mlp(edge_feat)  # [B, E, M]
        
        # 2. 注入物理约束
        if adaptive and self.training:
            # Gumbel 松弛
            gumbel = -torch.log(-torch.log(
                torch.rand_like(self.T_constraint) + 1e-8
            ) + 1e-8)
            T_soft = self.T_constraint + self.tau * gumbel
        else:
            T_soft = self.T_constraint
        
        # 根据上一帧边类型索引约束矩阵行
        # edge_type_prev: [B, E] → 索引 T_soft → [B, E, M]
        T_mask = F.embedding(edge_type_prev, T_soft)  # [B, E, M]
        logits_filtered = logits + T_mask
        
        # 3. 受限 Softmax
        edge_type_probs = F.softmax(logits_filtered, dim=-1)  # [B, E, M]
        
        return edge_type_probs
