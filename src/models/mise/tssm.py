"""跟踪状态任务向量调制器 TSSM (原方案公式 2 改进版)"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskStateModulator(nn.Module):
    """跟踪状态任务向量调制器
    
    将离散的跟踪指令（"截获"、"简单跟踪"、"干扰态"、"重捕获"）
    映射为连续、可微的高维任务向量 z_task。
    
    架构:
        正交约束的可学习原型向量 e_cmd + 
        视觉上下文门控调制 → z_task
        
    公式: z_task = σ(LN(W_c·f_global)) ⊙ tanh(W_p·e_cmd) + e_cmd
    """
    
    # 跟踪指令到内部索引的映射
    CMD_MAP = {
        "截获": 0,
        "简单跟踪": 1,
        "干扰态": 2,
        "重捕获": 3,
    }
    
    def __init__(self, d_global: int = 1280, d_task: int = 128):
        super().__init__()
        
        # 4 个可学习的正交约束原型向量
        # 初始化为单位球面上的随机方向
        raw = torch.randn(4, d_task)
        self.prototypes = nn.Parameter(F.normalize(raw, dim=-1))
        
        # 上下文投影
        self.W_c = nn.Linear(d_global, d_task)
        
        # 跟踪状态变换矩阵
        self.W_p = nn.Linear(d_task, d_task)
        
        # LayerNorm 稳定门控值
        self.ln = nn.LayerNorm(d_task)
    
    def forward(
        self,
        tracking_cmd: str,
        f_global: torch.Tensor,
    ) -> torch.Tensor:
        """生成任务向量
        
        Args:
            tracking_cmd: 跟踪指令字符串
            f_global: [B, d_global] 全局视觉描述符
        Returns:
            z_task: [B, d_task] 任务向量
        """
        B = f_global.shape[0]
        
        # 获取指令索引并提取原型向量
        cmd_idx = self.CMD_MAP.get(tracking_cmd, 1)  # 默认简单跟踪
        e_cmd = self.prototypes[cmd_idx].unsqueeze(0).expand(B, -1)  # [B, d_task]
        
        # 单位球面约束 (正交)
        e_cmd = F.normalize(e_cmd, dim=-1)
        
        # 上下文门控: σ(LN(W_c·f_global))
        gate = torch.sigmoid(self.ln(self.W_c(f_global)))  # [B, d_task]
        
        # 状态变换 + tanh 约束残差
        residual = torch.tanh(self.W_p(e_cmd))  # [B, d_task]
        
        # 公式(2) 改进版
        z_task = gate * residual + e_cmd  # [B, d_task]
        
        return z_task
    
    def get_cmd_indices(self, cmds: list) -> torch.Tensor:
        """批量获取指令索引"""
        return torch.tensor([self.CMD_MAP.get(c, 1) for c in cmds], dtype=torch.long)
