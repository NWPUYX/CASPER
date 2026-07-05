"""CASPER 完整模型: 将四个子模块串成全链路

Causal Anti-interference Structured Perception and Event Reasoning

数据流:
    MISE → OSMB → TG-Causal → Event Predictor
    
forward 接口设计:
    训练时: 输入帧序列, 返回每帧预测 + 损失
    推理时: 输入单帧, 返回出视热力图
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Tuple, Union
from dataclasses import dataclass

from .mise.mise import MISE
from .osmb.osmb import OSMB
from .tg_causal.tg_causal import TGCausal
from .predictor.predictor import EventPredictor
from src.utils.profiler import Profiler
from src.data.formats import CASPEROutput, LossDict


class CASPER(nn.Module):
    """CASPER 完整模型"""
    
    def __init__(
        self,
        # MISE config
        num_slots: int = 8,
        slot_dim: int = 128,
        slot_iters: int = 3,
        d_node: int = 64,
        d_task: int = 128,
        # OSMB config
        num_memory_slots: int = 64,
        d_app: int = 128,
        d_mot: int = 64,
        d_sem: int = 128,
        d_out: int = 128,
        # TG-Causal config
        d_time: int = 32,
        tgat_layers: int = 2,
        num_heads: int = 4,
        num_edge_types: int = 4,
        # Predictor config
        heatmap_H: int = 128,
        heatmap_W: int = 160,
        d_mem: Optional[int] = None,
        unet_base_channels: int = 16,
        unet_depth: int = 4,
        # Misc
        use_profiler: bool = False,
    ):
        super().__init__()
        
        # Module 1
        self.mise = MISE(
            num_slots=num_slots,
            slot_dim=slot_dim,
            slot_iters=slot_iters,
            d_node=d_node,
            num_edge_types=num_edge_types,
            d_task=d_task,
        )
        
        # Module 2-1
        self.osmb = OSMB(
            num_slots=num_memory_slots,
            d_app=d_app,
            d_mot=d_mot,
            d_sem=d_sem,
            d_out=d_out,
            d_model=slot_dim,
            d_task=d_task,
        )
        
        # Module 2-2
        self.tg_causal = TGCausal(
            d_node=d_node,
            d_time=d_time,
            d_out=d_out,
            tgat_layers=tgat_layers,
            num_heads=num_heads,
            num_edge_types=num_edge_types,
        )
        
        # Module 2-3
        self.predictor = EventPredictor(
            H=heatmap_H, W=heatmap_W, d_mem=d_mem if d_mem is not None else d_out,
        )
        
        # 时序状态缓存
        self.time_step = 0
        self.last_target_center = None
        self.last_velocity = None
        self.last_v_eject = None
        self.occ_start_frame = -1
        
        # 性能分析
        self.profiler = Profiler(enabled=use_profiler)
    
    def reset_state(self, batch_size: int, device: torch.device):
        """重置时序状态 (新序列开始)"""
        self.time_step = 0
        self.last_target_center = None
        self.last_velocity = None
        self.last_v_eject = None
        self.occ_start_frame = -1
        
        self.osmb.reset_memory(batch_size, device)
        self.tg_causal.reset_state(batch_size, self.mise.slot_attention.num_slots, 
                                    d_out=self.tg_causal.tgat.layers[-1].d_out, device=device)
    
    def forward_step(
        self,
        image: torch.Tensor,          # [B, 1, H, W]
        tracking_cmd: Union[str, List[str]],  # str 或 [B]
        alpha_occ_ext: Optional[torch.Tensor] = None,
        target_center_gt: Optional[torch.Tensor] = None,
        v_target_gt: Optional[torch.Tensor] = None,
        v_eject_gt: Optional[torch.Tensor] = None,
        return_all: bool = False,
    ) -> Union[CASPEROutput, Tuple]:
        """单步前向 (单帧处理)
        
        Args:
            image:           [B, 1, H, W]
            tracking_cmd:    跟踪指令 (单字符串或长度为 B 的列表)
            alpha_occ_ext:   可选外部遮挡门控
            target_center_gt: [B, 2] (可选, 用于更新状态)
            v_target_gt:     [B, 2] (可选)
            v_eject_gt:      [B, 2] (可选)
            return_all:      是否返回完整中间结果
        Returns:
            CASPEROutput 或 (CASPEROutput, LossDict) (return_all=True 时)
        """
        B = image.shape[0]
        
        # 标准化指令
        if isinstance(tracking_cmd, str):
            tracking_cmd = [tracking_cmd] * B
        
        # ---- Module 1: MISE ----
        self.profiler.start('MISE')
        
        scene_graph, z_task, energy_map, temporal_map, slot_features, slot_masks, f_global = \
            self.mise(image, tracking_cmd, alpha_occ=alpha_occ_ext)
        
        self.profiler.stop()
        
        # ---- Module 2-1: OSMB ----
        self.profiler.start('OSMB')
        
        c_mem, alpha_occ, memory = self.osmb(
            slot_features, slot_masks, scene_graph.edge_adj, z_task
        )
        
        self.profiler.stop()
        
        # 更新状态 (更新 target_center 和 velocity)
        if target_center_gt is not None:
            self.last_target_center = target_center_gt
        if v_target_gt is not None:
            self.last_velocity = v_target_gt
        if v_eject_gt is not None:
            self.last_v_eject = v_eject_gt
        
        # 检测遮挡 (从 alpha_occ 推断)
        alpha_mean = alpha_occ.mean(dim=-1)  # [B]
        is_occluded = alpha_mean > 0.7
        
        # 更新遮挡计时
        t_since_occ = torch.zeros(B, device=image.device)
        if is_occluded.any():
            if self.occ_start_frame < 0:
                self.occ_start_frame = self.time_step
            t_since_occ = torch.full((B,), float(self.time_step - self.occ_start_frame),
                                      device=image.device)
        else:
            self.occ_start_frame = -1
        
        # ---- Module 2-2: TG-Causal ----
        self.profiler.start('TG-Causal')
        
        delta_t = torch.ones(B, device=image.device)  # 固定帧间隔
        p_occ, gmm_params, s_compat, h_states, edge_probs = \
            self.tg_causal(scene_graph, c_mem, delta_t, z_task)
        
        self.profiler.stop()
        
        # ---- Module 2-3: Event Predictor ----
        self.profiler.start('Predictor')
        
        if self.last_target_center is not None:
            target_center = self.last_target_center
            v_target = self.last_velocity if self.last_velocity is not None else torch.zeros(B, 2, device=image.device)
            v_eject = self.last_v_eject if self.last_v_eject is not None else torch.zeros(B, 2, device=image.device)
        else:
            target_center = torch.tensor([[0.5, 0.5]] * B, device=image.device)
            v_target = torch.zeros(B, 2, device=image.device)
            v_eject = torch.zeros(B, 2, device=image.device)
        
        # 提取干扰位置
        decoy_positions = scene_graph.node_features[:, 1:-1, :2]  # [B, K', 2]
        
        gmm_mu, gmm_sigma, gmm_weight = gmm_params
        
        P, D_physics, D_residual = self.predictor(
            target_center, v_target, v_eject, t_since_occ,
            c_mem, decoy_positions, p_occ,
            gmm_mu, gmm_sigma,
        )
        
        self.profiler.stop()
        
        self.time_step += 1
        
        # ---- 输出组装 ----
        output = CASPEROutput(
            scene_graphs=[scene_graph],
            task_vectors=[z_task],
            occlusion_probs=[p_occ],
            gmm_params=[gmm_params],
            semantic_compatibility=[s_compat],
            heatmaps=[P],
            occlusion_gates=[alpha_occ],
        )
        
        if return_all:
            return output, {
                'energy_map': energy_map,
                'temporal_map': temporal_map,
                'D_physics': D_physics,
                'D_residual': D_residual,
            }
        
        return output
    
    def forward_sequence(
        self,
        frames: torch.Tensor,           # [B, T, 1, H, W]
        tracking_cmds: List[List[str]], # [B, T]
        gt: Optional[dict] = None,       # 可选真值
    ) -> Tuple[CASPEROutput, Optional[LossDict]]:
        """序列前向
        
        逐帧调用 forward_step, 自动维持时序状态
        
        Returns:
            outputs: 所有帧的输出列表
        """
        B, T = frames.shape[:2]
        device = frames.device
        
        self.reset_state(B, device)
        
        outputs = []
        all_losses = {}
        
        for t in range(T):
            img_t = frames[:, t]  # [B, 1, H, W]
            cmds_t = [cmds[t] for cmds in tracking_cmds]  # [B]
            
            # 获取真值 (如果提供)
            gt_kwargs = {}
            if gt is not None:
                if 'target_center' in gt and gt['target_center'] is not None:
                    gt_kwargs['target_center_gt'] = gt['target_center'][:, t]
                if 'target_velocity' in gt and gt['target_velocity'] is not None:
                    gt_kwargs['v_target_gt'] = gt['target_velocity'][:, t]
                if 'v_eject' in gt and gt['v_eject'] is not None:
                    gt_kwargs['v_eject_gt'] = gt['v_eject'][:, t]
            
            output = self.forward_step(img_t, cmds_t, **gt_kwargs)
            outputs.append(output)
        
        # 组装为全输出
        output = CASPEROutput(
            scene_graphs=[o.scene_graphs[0] for o in outputs],
            task_vectors=[o.task_vectors[0] for o in outputs],
            occlusion_probs=[o.occlusion_probs[0] for o in outputs],
            gmm_params=[o.gmm_params[0] for o in outputs],
            semantic_compatibility=[o.semantic_compatibility[0] for o in outputs],
            heatmaps=[o.heatmaps[0] for o in outputs],
            occlusion_gates=[o.occlusion_gates[0] for o in outputs],
        )
        
        return output, None
    
    def profiler_report(self, logger=None) -> str:
        return self.profiler.log_report(logger)
