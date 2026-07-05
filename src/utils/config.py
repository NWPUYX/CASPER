"""YAML 配置加载工具"""

import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from omegaconf import OmegaConf


def load_config(path: str) -> Dict[str, Any]:
    """从 YAML 文件加载配置"""
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


def merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并两个配置字典（override 覆盖 base）"""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_config(result[k], v)
        else:
            result[k] = v
    return result


@dataclass
class MiseConfig:
    """MISE 模块配置"""
    backbone_name: str = "efficientnet_lite0"
    backbone_pretrained: bool = True
    num_slots: int = 8
    slot_dim: int = 128
    slot_iters: int = 3
    d_node: int = 64
    num_edge_types: int = 4
    d_task: int = 128


@dataclass
class OsmbConfig:
    """OSMB 模块配置"""
    num_slots: int = 64
    d_app: int = 128
    d_mot: int = 64
    d_sem: int = 128
    d_out: int = 128


@dataclass
class TgCausalConfig:
    """TG-Causal 模块配置"""
    d_node: int = 64
    d_time: int = 32
    d_out: int = 128
    tgat_layers: int = 2
    num_heads: int = 4
    num_edge_types: int = 4
    stgl_tau_init: float = 0.1


@dataclass
class PredictorConfig:
    """Event Predictor 模块配置"""
    H: int = 128
    W: int = 160
    d_mem: int = 128
    unet_base_channels: int = 16
    unet_depth: int = 4


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_epochs: int = 100
    warmup_steps: int = 1000
    log_interval: int = 50
    eval_interval: int = 500
    save_interval: int = 1000


@dataclass
class Phase1Config:
    """Phase 1 训练配置 (MISE 预训练)"""
    training: TrainingConfig = field(default_factory=TrainingConfig)
    mise: MiseConfig = field(default_factory=MiseConfig)
    lambda_ce: float = 1.0
    lambda_slot: float = 0.1


@dataclass
class Phase2Config:
    """Phase 2 训练配置 (OSMB + TG-Causal)"""
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig(batch_size=8, lr=1e-4, num_epochs=50))
    mise: MiseConfig = field(default_factory=MiseConfig)
    osmb: OsmbConfig = field(default_factory=OsmbConfig)
    tg_causal: TgCausalConfig = field(default_factory=TgCausalConfig)
    lambda_occ: float = 1.0
    lambda_gmm: float = 2.0
    lambda_comp: float = 0.5
    lambda_mem: float = 0.1


@dataclass
class Phase3Config:
    """Phase 3 训练配置 (端到端微调)"""
    training: TrainingConfig = field(default_factory=lambda: TrainingConfig(batch_size=16, lr=5e-5, num_epochs=30))
    mise: MiseConfig = field(default_factory=MiseConfig)
    osmb: OsmbConfig = field(default_factory=OsmbConfig)
    tg_causal: TgCausalConfig = field(default_factory=TgCausalConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    lambda_occ: float = 1.0
    lambda_gmm: float = 2.0
    lambda_comp: float = 0.5
    lambda_mem: float = 0.1
    lambda_rcl: float = 1.0
    lambda_phys: float = 0.1
