"""TG-Causal (Temporal Graph Causal Reasoner) 完整模块"""

import torch
import torch.nn as nn
from typing import Optional

from .tgat_backbone import TemporalGraphBackbone
from .stgl import StateTransitionGraphLayer
from .occlusion_head import OcclusionSourcePredictor
from .gmm_head import GMMTransitionPredictor
from .semantic_compat import SemanticCompatibility
from src.data.formats import SceneGraph


class TGCausal(nn.Module):
    """时序图因果推理器 (Module 2-2)
    
    将 MISE 输出的场景图谱 + OSMB 输出的记忆上下文→
    遮挡源预测 + GMM 态势转移预测 + 语义相容性检查
    """
    
    def __init__(
        self,
        d_node: int = 64,
        d_time: int = 32,
        d_out: int = 128,
        tgat_layers: int = 2,
        num_heads: int = 4,
        num_edge_types: int = 4,
    ):
        super().__init__()
        
        # TGAT 时序图骨干
        self.tgat = TemporalGraphBackbone(
            d_node=d_node,
            d_time=d_time,
            d_out=d_out,
            num_layers=tgat_layers,
            num_heads=num_heads,
        )
        
        # STGL 物理约束转移层 (创新 2)
        self.stgl = StateTransitionGraphLayer(
            d_node=d_node,
            M=num_edge_types,
        )
        
        # 边类型概率/one-hot 投影为 STGL 边特征
        self.edge_type_proj = nn.Linear(num_edge_types, d_node * 2)
        
        # 时序状态缓存维度投影 (d_out -> d_node, 用于 TGAT 输入)
        self.h_prev_proj = nn.Linear(d_out, d_node) if d_out != d_node else nn.Identity()
        
        # 遮挡源预测头
        self.occ_predictor = OcclusionSourcePredictor(d_out=d_out)
        
        # GMM 转移预测头
        self.gmm_predictor = GMMTransitionPredictor(d_out=d_out)
        
        # 语义相容性检查
        self.semantic_compat = SemanticCompatibility(d_out=d_out)
        
        # 缓存前一帧隐状态
        self.register_buffer('h_prev', None)
        self.register_buffer('prev_edge_types', None)
    
    def reset_state(self, B: int, K: int, d_out: int, device: torch.device):
        """重置时序状态 (新序列开始)"""
        self.h_prev = torch.zeros(B, K, d_out, device=device)
        self.prev_edge_types = torch.zeros(B, 1, dtype=torch.long, device=device)
    
    def forward(
        self,
        scene_graph: SceneGraph,
        c_mem: torch.Tensor,         # [B, d_out]
        delta_t: torch.Tensor,       # [B] 距上一帧时间差
        z_task: Optional[torch.Tensor] = None,  # [B, d_task]
    ) -> tuple:
        """TG-Causal 前向
        
        Returns:
            p_occ:          [B, K'] 遮挡概率
            gmm_params:     (mu, sigma, weight) GMM 参数
            s_compat:       [B, K'] 语义相容性
            h_states:       dict 各层隐状态
            edge_probs:     [B, E, M] STGL 边类型概率
        """
        V = scene_graph.node_features   # [B, K, d_node]
        E_adj = scene_graph.edge_adj    # [B, K, K]
        B, K, _ = V.shape
        
        # 懒初始化时序状态 (h_prev 始终为 d_out 维)
        if self.h_prev is None or self.h_prev.shape[:2] != (B, K) or self.h_prev.shape[-1] != self.tgat.layers[-1].d_out:
            self.reset_state(B, K, self.tgat.layers[-1].d_out, V.device)
        if self.h_prev.device != V.device:
            self.h_prev = self.h_prev.to(V.device)
            self.prev_edge_types = self.prev_edge_types.to(V.device)
        
        # 1. TGAT 时序更新
        h_prev_for_tgat = self.h_prev_proj(self.h_prev)
        h_states = self.tgat(h_prev_for_tgat, V, E_adj, delta_t)
        h_all = h_states[len(h_states) - 1]  # [B, K, d_out]
        
        # 2. STGL 边类型转移
        # 从场景图提取边特征
        edge_feat = self.edge_type_proj(scene_graph.edge_types)  # [B, E, 2*d_node]
        if self.prev_edge_types.shape[-1] != edge_feat.shape[1]:
            # 维度不匹配时创建默认
            self.prev_edge_types = torch.zeros(B, edge_feat.shape[1], 
                                               dtype=torch.long, device=V.device)
        
        edge_probs = self.stgl(edge_feat, self.prev_edge_types)
        
        # 3. 遮挡源预测 (对目标 slot 0)
        h_target = h_all[:, 0]  # [B, d_out]
        decoy_idx = list(range(1, K - 1))  # slot 1..K-2 = 干扰
        
        p_occ = self.occ_predictor(h_target, h_all, c_mem, decoy_idx)
        
        # 4. GMM 态势转移预测
        if p_occ.shape[-1] > 0:
            occ_source_idx = p_occ.argmax(dim=-1)  # [B]
            h_occ_source = torch.stack([
                h_all[b, decoy_idx[occ_source_idx[b]]] for b in range(B)
            ])  # [B, d_out]
        else:
            h_occ_source = torch.zeros_like(h_target)
        
        gmm_params = self.gmm_predictor(h_target, h_occ_source, delta_t)
        
        # 5. 语义相容性检查
        if len(decoy_idx) > 0:
            h_decoy = h_all[:, decoy_idx]  # [B, K', d_out]
            s_compat = self.semantic_compat(h_target, h_decoy)
        else:
            s_compat = torch.zeros(B, 1, device=V.device)
        
        # 更新缓存
        self.h_prev = h_all.detach()
        
        return p_occ, gmm_params, s_compat, h_states, edge_probs
