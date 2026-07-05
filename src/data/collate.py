"""批次 collate 函数 (处理变长序列和图结构)"""

import torch
from typing import List, Optional
from .formats import FrameData, SequenceData


def sequence_collate(batch: List[SequenceData]) -> SequenceData:
    """将一批序列数据整理为 batch 格式
    
    Args:
        batch: 每个元素是长度为 T 的 SequenceData
    Returns:
        合并后的 SequenceData, 每个张量 shape [B, T, ...]
    """
    B = len(batch)
    # 计算最大帧数：frames 为 [T,1,H,W] 或 [1,T,1,H,W]，timestamps 可能为 [T] 或 [1,T]
    def _frame_count(s):
        f = s.frames
        if f.dim() == 5 and f.shape[0] == 1:
            f = f.squeeze(0)
        return f.shape[0]
    T = max(_frame_count(s) for s in batch)
    
    # 找出最大的图像尺寸
    ref = batch[0]
    H, W = ref.frames.shape[-2:]
    
    frames_list = []
    timestamps_list = []
    cmd_list = []
    lengths = []
    
    for s in batch:
        f = s.frames
        # accept legacy [1,T,1,H,W] from older dataset builds
        if f.dim() == 5 and f.shape[0] == 1:
            f = f.squeeze(0)
        t = f.shape[0]
        lengths.append(t)
        
        if t < T:
            pad = torch.zeros(T - t, *f.shape[1:], dtype=f.dtype)
            f = torch.cat([f, pad], dim=0)
        frames_list.append(f)
        
        # 时间戳填充
        ts = s.timestamps
        # accept legacy [1,T] timestamps
        if ts.dim() == 2 and ts.shape[0] == 1:
            ts = ts.squeeze(0)
        if t < T:
            pad = torch.zeros(T - t, dtype=ts.dtype)
            ts = torch.cat([ts, pad], dim=0)
        timestamps_list.append(ts)
        
        # 跟踪指令填充
        cmds = s.tracking_cmds
        if t < T:
            cmds = cmds + ['简单跟踪'] * (T - t)
        cmd_list.append(cmds)
    
    result = SequenceData(
        frames=torch.stack(frames_list),          # [B, T, 1, H, W]
        timestamps=torch.stack(timestamps_list),   # [B, T]
        tracking_cmds=cmd_list,                    # [B, T]
        lengths=torch.tensor(lengths, dtype=torch.long),
    )
    
    # 真值字段 (如果存在)
    gt_fields = ['target_visible', 'target_bbox', 'target_velocity',
                 'decoy_counts', 'occlusion_active', 'occlusion_source',
                 'occlusion_ratio', 'energy_gt', 'temporal_gt', 'topology_gt']
    
    for field in gt_fields:
        vals = [getattr(s, field) for s in batch if getattr(s, field) is not None]
        if vals:
            # 对最后一个 batch 元素创建填充
            vals_padded = []
            for i, s in enumerate(batch):
                val = getattr(s, field)
                # 使用与帧张量一致的实际帧数，避免 timestamps 维度歧义
                f = s.frames
                if f.dim() == 5 and f.shape[0] == 1:
                    f = f.squeeze(0)
                t = f.shape[0]
                if val is not None:
                    if t < T:
                        # 创建填充
                        pad_shape = [T - t] + list(val.shape[1:])
                        pad = torch.zeros(pad_shape, dtype=val.dtype)
                        val = torch.cat([val, pad], dim=0)
                    vals_padded.append(val)
            
            if vals_padded:
                setattr(result, field, torch.stack(vals_padded))
    
    return result


def frame_collate(batch: List[FrameData]) -> SequenceData:
    """将单帧列表整理为 SequenceData (B=1, T=len(batch))"""
    T = len(batch)
    ref = batch[0]
    
    frames = torch.stack([f.image for f in batch])  # [T, 1, H, W]
    timestamps = torch.tensor([f.timestamp for f in batch])
    cmds = [f.tracking_cmd for f in batch]
    
    result = SequenceData(
        frames=frames.unsqueeze(0),               # [1, T, 1, H, W]
        timestamps=timestamps.unsqueeze(0),        # [1, T]
        tracking_cmds=[cmds],                       # [1, T]
        lengths=torch.tensor([T], dtype=torch.long),
    )
    
    return result
