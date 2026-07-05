"""MISE (Multi-Granularity Interference Semantic Encoder) 完整模块

将 backbone + semantic_heads + slot_attention + graph_constructor + tssm
串联为统一的前向接口。
"""

import torch
import torch.nn as nn
from typing import Optional, List

from .backbone import MISEBackbone
from .semantic_heads import SemanticHeads
from .slot_attention import ISIBindingSlotAttention
from .graph_constructor import GraphConstructor
from .tssm import TaskStateModulator
from src.data.formats import SceneGraph


class MISE(nn.Module):
    """多粒度干扰语义编码器 (Module 1)"""
    
    def __init__(
        self,
        backbone_name: str = "efficientnet_lite0",
        backbone_pretrained: bool = True,
        num_slots: int = 8,
        slot_dim: int = 128,
        slot_iters: int = 3,
        d_node: int = 64,
        num_edge_types: int = 4,
        d_task: int = 128,
    ):
        super().__init__()
        
        # 1. 共享视觉骨干
        self.backbone = MISEBackbone(pretrained=backbone_pretrained)
        
        # 2. 三路并行语义头
        self.semantic_heads = SemanticHeads()
        
        # 3. ISI-Binding Slot Attention (创新 1)
        self.slot_attention = ISIBindingSlotAttention(
            num_slots=num_slots,
            d_model=slot_dim,
            num_iters=slot_iters,
        )
        
        # 4. Graph Constructor
        self.graph_constructor = GraphConstructor(
            d_model=slot_dim,
            d_node=d_node,
            num_types=num_edge_types,
        )
        
        # 5. TSSM 任务向量调制器
        self.tssm = TaskStateModulator(d_task=d_task)
        
        # 缓存: 上一帧的 alpha_occ (用于时序平滑)
        self.register_buffer('prev_alpha_occ', torch.zeros(1, 128))
    
    def forward(
        self,
        images: torch.Tensor,
        tracking_cmds: List[str],
        alpha_occ: Optional[torch.Tensor] = None,
    ) -> tuple:
        """MISE 完整前向传播
        
        Args:
            images:      [B, 1, H, W] 单帧红外图像
            tracking_cmds: [B] 每个 batch 样本的跟踪指令
            alpha_occ:   可选, [B, d_model] 外部传入的遮挡置信度
                         (Phase 2/3 由 OSMB 提供)
        Returns:
            scene_graph: SceneGraph 场景图谱
            z_task:      [B, d_task] 任务向量
            energy_map:  [B, 4, H/4, W/4] 能量语义图
            temporal_map:[B, 5, H/4, W/4] 时序语义图
            slot_features:[B, K, d_model] slot 特征
            slot_masks:  [B, K, H_f, W_f] slot 掩码
            f_global:    [B, 1280] 全局描述符
        """
        B = images.shape[0]
        
        # 1. 骨干网络
        F_high, F_low, f_global = self.backbone(images)
        
        # 2. 三路语义头
        energy_map, temporal_map, topo_feat = self.semantic_heads(F_high, F_low)
        # energy_map: [B, 4, H/4, W/4]
        # temporal_map: [B, 5, H/4, W/4]
        # topo_feat: [B, 4, H/4, W/4]
        
        # 3. ISI-Binding Slot Attention
        # 获取像素特征 (从 F_high 中间层)
        pixel_feat = F_high  # [B, 1280, H/32, W/32]
        
        if alpha_occ is None:
            # Phase 1: 无可用的遮挡置信度, 默认可视
            alpha_occ = torch.zeros(B, 128, device=images.device)
        
        slots, attn_maps, cross_attn, slot_masks = self.slot_attention(
            pixel_features=F_high,
            F_low=F_low,
            topo_feat=topo_feat,
            alpha_occ=alpha_occ,
        )
        # slots: [B, K, d_model]
        
        # 4. Graph Constructor
        V, E_adj, type_probs, edge_feat, topo_sem = self.graph_constructor(slots, slot_masks)
        
        # 构建 SceneGraph
        scene_graph = SceneGraph(
            node_features=V,
            edge_adj=E_adj,
            edge_types=type_probs,
            type_probs=type_probs,
            slot_masks=slot_masks,
            topology_semantics=topo_sem,
            node_labels=['target'] + [f'decoy_{i}' for i in range(1, V.shape[1]-1)] + ['background'],
        )
        
        # 5. TSSM 任务向量
        z_task_list = []
        for b in range(B):
            z_task = self.tssm(tracking_cmds[b], f_global[b:b+1])
            z_task_list.append(z_task)
        z_task = torch.cat(z_task_list, dim=0)  # [B, d_task]
        
        return scene_graph, z_task, energy_map, temporal_map, slots, slot_masks, f_global
