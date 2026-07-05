"""PyTorch Dataset 定义"""

import os
import json
import torch
from torch.utils.data import Dataset
from typing import List, Optional, Tuple
from PIL import Image
import numpy as np

from .formats import FrameData, SequenceData, TargetState, DecoyState, OcclusionInfo, SemanticMaps
from .transforms import get_default_augmentation


def load_image(path: str, bit_depth: int = 16) -> torch.Tensor:
    """加载红外图像并归一化到 [0, 1]

    支持 8-bit 和 16-bit 单通道 PNG。根据文件实际精度自动载入，默认按高位深 (I;16) 处理。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img = Image.open(path)
    # 16-bit 单通道模式为 I;16 (uint16); 有些库存为 I;16B/I;16N
    if img.mode in ('I;16', 'I;16B', 'I;16N', 'I'):
        arr = np.array(img)
        # 确保是 uint16，归一化到 [0,1]
        if arr.dtype != np.uint16:
            arr = arr.astype(np.uint16)
        arr = arr.astype(np.float32) / 65535.0
    else:
        img = img.convert('L')
        arr = np.array(img, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(arr).unsqueeze(0)  # [1, H, W]
    return tensor


class IRSequenceDataset(Dataset):
    """红外图像序列数据集
    
    数据集格式:
        data_dir/
            metadata.jsonl          # 每行一个 JSON, 包含所有标注信息
            images/                  # 图像文件
    
    标注 JSON 格式 (每行):
    {
        "sequence_id": "scene_001",
        "frame_id": 1234,
        "image_path": "images/001234.png",
        "timestamp": 4.567,
        "target": {"visible": true, "bbox": [156.2, 89.5, 184.2, 121.5], "velocity": [12.3, -5.6]},
        "decoys": [
            {"id": 0, "bbox": [150, 95, 190, 135], "type": "hotspot_dot", "lifetime_stage": 1}
        ],
        "occlusion": {"active": false, "source_id": null, "ratio": 0.0},
        "semantic": {
            "energy_path": "semantic/001234_energy.png",
            "temporal_path": "semantic/001234_temporal.png"
        },
        "tracking_cmd": "简单跟踪"
    }
    """
    
    def __init__(
        self,
        data_dir: str,
        sequence_length: int = 32,
        stride: int = 8,
        augment: bool = False,
        load_semantics: bool = False,
    ):
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.stride = stride
        self.augment = augment
        self.load_semantics = load_semantics
        self.transform = get_default_augmentation(augment)
        
        # 加载元数据
        metadata_path = os.path.join(data_dir, 'metadata.jsonl')
        if os.path.exists(metadata_path):
            self._load_metadata(metadata_path)
        else:
            # 创建空数据集 (用于测试)
            self.sequences = {}
            self.samples = []
    
    def _load_metadata(self, path: str):
        """加载 JSONL 元数据并按 sequence_id 组织"""
        sequences = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                entry = json.loads(line.strip())
                seq_id = entry['sequence_id']
                if seq_id not in sequences:
                    sequences[seq_id] = []
                sequences[seq_id].append(entry)
        
        # 按 frame_id 排序
        for seq_id in sequences:
            sequences[seq_id].sort(key=lambda x: x['frame_id'])
        
        self.sequences = sequences
        
        # 构建滑动窗口样本索引
        self.samples = []
        for seq_id, frames in sequences.items():
            for start in range(0, len(frames) - self.sequence_length + 1, self.stride):
                self.samples.append((seq_id, start))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def _load_frame(self, entry: dict) -> FrameData:
        """加载单帧数据"""
        img_path = os.path.join(self.data_dir, entry['image_path'])
        image = load_image(img_path)
        
        if self.augment and torch.rand(1).item() > 0.5:
            image = self.transform(image)
        
        # 目标状态
        target_data = entry.get('target', {})
        target = TargetState(
            visible=target_data.get('visible', False),
            bbox=torch.tensor(target_data['bbox'], dtype=torch.float32) if target_data.get('bbox') else None,
            velocity=torch.tensor(target_data['velocity'], dtype=torch.float32) if target_data.get('velocity') else None,
        )
        
        # 干扰源
        decoys = []
        for d in entry.get('decoys', []):
            decoys.append(DecoyState(
                id=d['id'],
                bbox=torch.tensor(d['bbox'], dtype=torch.float32),
                decoy_type=d.get('type', ''),
                lifetime_stage=d.get('lifetime_stage', 0),
            ))
        
        # 遮挡信息
        occ_data = entry.get('occlusion', {})
        occlusion = OcclusionInfo(
            active=occ_data.get('active', False),
            source_id=occ_data.get('source_id'),
            occlusion_ratio=occ_data.get('ratio', 0.0),
        )
        
        # 语义图
        semantic_maps = None
        if self.load_semantics:
            sem_data = entry.get('semantic', {})
            if 'energy_path' in sem_data and 'temporal_path' in sem_data:
                energy_path = os.path.join(self.data_dir, sem_data['energy_path'])
                temporal_path = os.path.join(self.data_dir, sem_data['temporal_path'])
                energy = load_image(energy_path)
                temporal = load_image(temporal_path)
                topology = torch.tensor(sem_data.get('topology', []), dtype=torch.long) if 'topology' in sem_data else None
                semantic_maps = SemanticMaps(energy=energy, temporal=temporal, topology=topology)
        
        return FrameData(
            image=image,
            timestamp=entry.get('timestamp', 0.0),
            target=target,
            decoys=decoys,
            occlusion=occlusion,
            semantic_maps=semantic_maps,
            tracking_cmd=entry.get('tracking_cmd', '简单跟踪'),
            frame_id=entry['frame_id'],
        )
    
    def __getitem__(self, idx: int) -> SequenceData:
        """获取一个序列样本"""
        seq_id, start = self.samples[idx]
        frames = self.sequences[seq_id]
        end = min(start + self.sequence_length, len(frames))
        
        # 加载该窗口内的所有帧
        seq_frames = []
        for i in range(start, end):
            frame = self._load_frame(frames[i])
            seq_frames.append(frame)
        
        # 转为 SequenceData
        T = len(seq_frames)
        ref = seq_frames[0]
        
        # 帧堆叠
        frame_tensors = torch.stack([f.image for f in seq_frames])  # [T, 1, H, W]
        timestamps = torch.tensor([f.timestamp for f in seq_frames])
        cmds = [f.tracking_cmd for f in seq_frames]
        
        result = SequenceData(
            frames=frame_tensors,                # [T, 1, H, W]
            timestamps=timestamps,                # [T]
            tracking_cmds=cmds,                    # [T]
            lengths=torch.tensor([T], dtype=torch.long),
        )
        
        # 真值字段
        target_visible = torch.tensor([int(f.target.visible) for f in seq_frames], dtype=torch.bool)
        result.target_visible = target_visible.unsqueeze(0)  # [1, T]
        
        target_bbox_list = []
        for f in seq_frames:
            if f.target.bbox is not None:
                target_bbox_list.append(f.target.bbox)
            else:
                target_bbox_list.append(torch.zeros(4))
        result.target_bbox = torch.stack(target_bbox_list).unsqueeze(0)
        
        target_vel_list = []
        for f in seq_frames:
            if f.target.velocity is not None:
                target_vel_list.append(f.target.velocity)
            else:
                target_vel_list.append(torch.zeros(2))
        result.target_velocity = torch.stack(target_vel_list).unsqueeze(0)
        
        decoy_counts = torch.tensor([len(f.decoys) for f in seq_frames], dtype=torch.long)
        result.decoy_counts = decoy_counts.unsqueeze(0)
        
        occ_active = torch.tensor([int(f.occlusion.active) for f in seq_frames], dtype=torch.bool)
        result.occlusion_active = occ_active.unsqueeze(0)
        
        occ_source = torch.tensor([
            f.occlusion.source_id if f.occlusion.source_id is not None else -1
            for f in seq_frames
        ], dtype=torch.long)
        result.occlusion_source = occ_source.unsqueeze(0)
        
        occ_ratio = torch.tensor([f.occlusion.occlusion_ratio for f in seq_frames], dtype=torch.float32)
        result.occlusion_ratio = occ_ratio.unsqueeze(0)
        
        # 语义真值
        if self.load_semantics and seq_frames[0].semantic_maps is not None:
            energy_maps = torch.stack([f.semantic_maps.energy for f in seq_frames])
            temporal_maps = torch.stack([f.semantic_maps.temporal for f in seq_frames])
            result.energy_gt = energy_maps  # [T, 1, H, W]
            result.temporal_gt = temporal_maps  # [T, 1, H, W]

            # topology list: pad per-slot labels to [T, K_max]
            topology_tensors = [f.semantic_maps.topology for f in seq_frames]
            if any(t is not None for t in topology_tensors):
                K_max = max((t.shape[0] if t is not None else 0) for t in topology_tensors)
                if K_max > 0:
                    topo_list = []
                    for t in topology_tensors:
                        if t is None:
                            t = torch.zeros(K_max, dtype=torch.long)
                        elif t.shape[0] < K_max:
                            pad = torch.zeros(K_max - t.shape[0], dtype=torch.long)
                            t = torch.cat([t, pad], dim=0)
                        topo_list.append(t)
                    result.topology_gt = torch.stack(topo_list)  # [T, K_max]
        
        return result
    
    def get_sequence_stats(self) -> dict:
        """获取数据集统计信息"""
        occ_count = 0
        total_frames = 0
        for seq_id, frames in self.sequences.items():
            for f in frames:
                total_frames += 1
                if f.get('occlusion', {}).get('active', False):
                    occ_count += 1
        return {
            'sequences': len(self.sequences),
            'total_frames': total_frames,
            'occlusion_ratio': occ_count / max(total_frames, 1),
        }

