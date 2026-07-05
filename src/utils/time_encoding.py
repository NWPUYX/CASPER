"""时间编码工具 (傅里叶特征编码)"""

import torch
import math


class TimeEncoder(torch.nn.Module):
    """时序编码器: 对时间差 Δt 进行傅里叶特征编码
    
    γ(Δt) = [cos(2π·ω_1·Δt), sin(2π·ω_1·Δt), ..., 
              cos(2π·ω_d/2·Δt), sin(2π·ω_d/2·Δt)]
    
    其中 ω_i = ω_min * (ω_max / ω_min)^{i / (d/2-1)}
    对数间隔的频率, 覆盖从细粒度到粗粒度的时间尺度。
    """
    
    def __init__(self, d_time: int = 32, omega_min: float = 1.0, omega_max: float = 1000.0):
        super().__init__()
        assert d_time % 2 == 0, "d_time 必须为偶数"
        
        half_d = d_time // 2
        freqs = torch.logspace(
            math.log10(omega_min), math.log10(omega_max), half_d
        )
        self.register_buffer('freqs', freqs)
    
    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """编码时间差
        
        Args:
            delta_t: [*], 时间差 (可以是标量或任意形状张量)
        Returns:
            encoding: [*, d_time]
        """
        original_shape = delta_t.shape
        delta_t = delta_t.unsqueeze(-1)  # [*, 1]
        freqs = self.freqs.unsqueeze(0)  # [1, half_d]
        
        angles = 2 * math.pi * delta_t * freqs  # [*, half_d]
        encoding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return encoding


def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """Transformer 风格的正弦位置编码
    
    Args:
        seq_len: 序列长度
        d_model: 编码维度
    Returns:
        pe: [seq_len, d_model]
    """
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                        -(math.log(10000.0) / d_model))
    
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe
