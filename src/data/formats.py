"""数据格式定义: @dataclass + @dataclass 嵌套"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
import torch


@dataclass
class SceneGraph:
    """单帧场景图谱
    
    每个节点代表一个实体 (目标或干扰源), 边代表实体间关系。
    """
    node_features: torch.Tensor          # [K, d_node] 节点特征
    edge_adj: torch.Tensor               # [K, K] 加权邻接矩阵
    edge_types: torch.Tensor             # [E, 4] 边类型概率 (E 为有效边数)
    type_probs: torch.Tensor             # [E, 4] 边类型概率分布
    slot_masks: torch.Tensor             # [K, H/4, W/4] 每个 slot 的空间掩码
    topology_semantics: torch.Tensor     # [K] 每个 slot 的拓扑语义标签
    node_labels: List[str] = field(default_factory=list)  # 节点名称列表
    
    def to(self, device: torch.device) -> 'SceneGraph':
        """将张量字段移动到指定设备"""
        return SceneGraph(
            node_features=self.node_features.to(device),
            edge_adj=self.edge_adj.to(device),
            edge_types=self.edge_types.to(device) if self.edge_types is not None else None,
            type_probs=self.type_probs.to(device) if self.type_probs is not None else None,
            slot_masks=self.slot_masks.to(device),
            topology_semantics=self.topology_semantics.to(device),
            node_labels=self.node_labels,
        )


@dataclass
class SemanticMaps:
    """三路并行语义图真值"""
    energy: torch.Tensor    # [1, H/4, W/4] 能量语义 (4 类)
    temporal: torch.Tensor  # [1, H/4, W/4] 时序语义 (5 类)
    topology: torch.Tensor  # [K] 拓扑语义 (每个 slot 的类别)


@dataclass
class TargetState:
    """目标真值状态"""
    visible: bool                    # 是否可见
    bbox: Optional[torch.Tensor]    # [4] = [x1, y1, x2, y2]
    velocity: Optional[torch.Tensor] # [2] = [vx, vy]
    class_id: int = 1               # 目标类别 ID


@dataclass
class DecoyState:
    """干扰源真值状态"""
    id: int
    bbox: Optional[torch.Tensor]    # [4]
    decoy_type: str                  # "hotspot_dot", "surface_ir", etc.
    lifetime_stage: int              # 0=爆燃, 1=扩散, 2=湮灭


@dataclass
class OcclusionInfo:
    """遮挡事件真值"""
    active: bool
    source_id: Optional[int]         # 遮挡源干扰 ID
    occlusion_ratio: float           # 遮挡比例 [0, 1]
    occlusion_type: str = 'full'     # "partial", "full"


@dataclass
class FrameData:
    """单帧数据"""
    image: torch.Tensor              # [1, H, W] 红外图像
    timestamp: float                  # 时间戳
    target: Optional[TargetState] = None
    decoys: List[DecoyState] = field(default_factory=list)
    occlusion: Optional[OcclusionInfo] = None
    semantic_maps: Optional[SemanticMaps] = None
    tracking_cmd: str = '简单跟踪'    # 当前跟踪指令
    frame_id: int = -1


@dataclass
class SequenceData:
    """批序列数据
    
    Shape 标注:
        B: batch size
        T: 序列长度 (可能 padding)
        K: 节点数量 (变长, 通过 mask 标记)
    """
    frames: torch.Tensor              # [B, T, 1, H, W]
    timestamps: torch.Tensor          # [B, T]
    tracking_cmds: List[List[str]]    # [B, T]
    
    # 真值 (训练时可选)
    target_visible: Optional[torch.Tensor] = None    # [B, T] bool
    target_bbox: Optional[torch.Tensor] = None        # [B, T, 4]
    target_velocity: Optional[torch.Tensor] = None    # [B, T, 2]
    decoy_counts: Optional[torch.Tensor] = None       # [B, T]
    occlusion_active: Optional[torch.Tensor] = None   # [B, T] bool
    occlusion_source: Optional[torch.Tensor] = None   # [B, T] int (-1=无)
    occlusion_ratio: Optional[torch.Tensor] = None    # [B, T] float
    
    # 语义真值 (Phase 1 训练)
    energy_gt: Optional[torch.Tensor] = None           # [B, T, 1, H/4, W/4]
    temporal_gt: Optional[torch.Tensor] = None         # [B, T, 1, H/4, W/4]
    topology_gt: Optional[torch.Tensor] = None         # [B, T, K]
    
    # 序列有效长度 (padding mask)
    lengths: Optional[torch.Tensor] = None             # [B]
    
    @property
    def device(self) -> torch.device:
        return self.frames.device
    
    def to(self, device: torch.device) -> 'SequenceData':
        """将所有张量字段移动到指定设备"""
        kwargs = {}
        for field_name in self.__dataclass_fields__:
            val = getattr(self, field_name)
            if isinstance(val, torch.Tensor):
                kwargs[field_name] = val.to(device)
            else:
                kwargs[field_name] = val
        return SequenceData(**kwargs)


@dataclass
class CASPEROutput:
    """CASPER 模型输出"""
    # 每帧输出的场景图谱
    scene_graphs: List[SceneGraph]          # [T] 每帧一个图
    
    # TSSM 任务向量
    task_vectors: List[torch.Tensor]        # [T, d_task]
    
    # TG-Causal 输出
    occlusion_probs: List[torch.Tensor]     # [T, K'] 每帧遮挡概率
    gmm_params: List[Tuple]                 # [T] (mu, sigma, weight)
    semantic_compatibility: List[torch.Tensor]  # [T, K']
    
    # 预测热力图
    heatmaps: List[torch.Tensor]            # [T, H, W]
    
    # 损失 (训练时)
    loss: Optional[torch.Tensor] = None
    loss_dict: Optional[Dict[str, torch.Tensor]] = None
    
    # 辅助输出
    occlusion_gates: List[torch.Tensor] = field(default_factory=list)  # [T, d]


@dataclass
class LossDict:
    """训练损失字典"""
    loss: torch.Tensor                     # 总损失 (用于 backward)
    loss_components: Dict[str, torch.Tensor]  # 各分量 (用于日志)
