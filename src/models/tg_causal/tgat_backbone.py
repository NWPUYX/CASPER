"""TGAT 时序图骨干网络 (参考: TGAT, ICLR 2021)"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.utils.time_encoding import TimeEncoder


class TGATLayer(nn.Module):
    """单层 TGAT: 时序图注意力
    
    节点更新:
        h_i(t) = MLP( concat(
            h_i(t-1),                          # 上一帧隐状态
            agg_{j∈N(i)} α_{ij}·h_j(t),       # 图注意力消息汇聚
            time_enc(Δt)                        # 时间编码
        ))
    """
    
    def __init__(self, d_node: int = 64, d_node_in: int = None, d_time: int = 32,
                 d_out: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        
        if d_node_in is None:
            d_node_in = d_node
        
        self.num_heads = num_heads
        self.d_head = d_out // num_heads
        self.d_out = d_out
        self.d_node = d_node
        self.d_node_in = d_node_in
        
        # 时间编码
        self.time_enc = TimeEncoder(d_time)
        
        # 多头注意力 (在 d_node 经投影到 d_out 后执行)
        self.W_q = nn.Linear(d_out, d_out, bias=False)
        self.W_k = nn.Linear(d_out, d_out, bias=False)
        self.W_v = nn.Linear(d_out, d_out, bias=False)
        
        # 时间门控: 调整注意力权重
        self.W_t = nn.Linear(d_time, num_heads)
        
        # 输入维度适配 (d_node 可能不等于 d_out)
        self.h_proj = nn.Linear(d_node, d_out) if d_node != d_out else nn.Identity()
        self.v_proj = nn.Linear(d_node_in, d_out)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_out + d_time, d_out),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_out, d_out),
        )
        
        self.norm1 = nn.LayerNorm(d_out)
        self.norm2 = nn.LayerNorm(d_out)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        h_prev: torch.Tensor,    # [B, K, d_node] 上一帧隐状态
        V_t: torch.Tensor,       # [B, K, d_node] 当前帧节点特征
        edge_adj: torch.Tensor,  # [B, K, K] 邻接矩阵
        delta_t: torch.Tensor,   # [B, K] 距上一帧的时间差
    ) -> torch.Tensor:
        """返回更新后的节点隐状态 [B, K, d_out]"""
        B, K, d_in = h_prev.shape
        
        # 保证 delta_t 是 [B, K]
        if delta_t.dim() == 1:
            delta_t = delta_t.unsqueeze(-1).expand(-1, K)
        
        # 1. 时间编码
        t_enc = self.time_enc(delta_t)  # [B, K, d_time]
        t_enc_for_attn = t_enc.mean(dim=1, keepdim=True).expand(-1, K, -1)  # [B, K, d_time]
        
        # 2. 多头注意力
        h_prev = self.h_proj(h_prev)
        V_t = self.v_proj(V_t)
        q_proj = self.W_q(h_prev).reshape(B, K, self.num_heads, self.d_head).transpose(1, 2)  # [B, H, K, d_h]
        k_proj = self.W_k(V_t).reshape(B, K, self.num_heads, self.d_head).transpose(1, 2)
        v_proj = self.W_v(V_t).reshape(B, K, self.num_heads, self.d_head).transpose(1, 2)
        
        # 注意力分数的时序调制
        time_mod = self.W_t(t_enc_for_attn).transpose(1, 2).unsqueeze(-1)  # [B, H, K, 1]
        
        # 注意力掩码 (图结构)
        attn_mask = edge_adj.unsqueeze(1).expand(-1, self.num_heads, -1, -1)  # [B, H, K, K]
        attn_mask = (attn_mask < 0.1) * -1e9  # 不存在的边做 mask
        
        # 注意力计算
        attn = torch.matmul(q_proj, k_proj.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = attn + time_mod + attn_mask
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # 消息汇聚
        msg = torch.matmul(attn, v_proj).transpose(1, 2).reshape(B, K, self.d_out)  # [B, K, d_out]
        h_res = self.norm1(h_prev + msg)
        
        # 3. FFN
        h_ffn = self.ffn(torch.cat([h_res, t_enc], dim=-1))  # [B, K, d_out]
        h = self.norm2(h_res + h_ffn)
        
        return h  # [B, K, d_out]


class TemporalGraphBackbone(nn.Module):
    """多层级联 TGAT 骨干"""
    
    def __init__(
        self,
        d_node: int = 64,
        d_time: int = 32,
        d_out: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            TGATLayer(
                d_node=d_node if i == 0 else d_out,
                d_node_in=d_node,
                d_time=d_time,
                d_out=d_out,
                num_heads=num_heads,
            )
            for i in range(num_layers)
        ])
        
    def forward(
        self,
        h_prev: torch.Tensor,
        V_t: torch.Tensor,
        edge_adj: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> dict:
        """返回每一层的节点隐状态字典 {layer_idx: [B, K, d_out]}"""
        layer_states = {}
        
        h = h_prev
        for i, layer in enumerate(self.layers):
            h = layer(h if i > 0 else h_prev, V_t, edge_adj, delta_t)
            layer_states[i] = h
        
        return layer_states  # 最后一层 [B, K, d_out]
