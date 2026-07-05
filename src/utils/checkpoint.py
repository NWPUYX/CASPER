"""模型检查点保存/加载"""

import os
import torch


def save_checkpoint(state: dict, save_dir: str, filename: str = 'checkpoint.pt'):
    """保存检查点"""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    torch.save(state, path)
    return path


def load_checkpoint(path: str, device: str = 'cpu') -> dict:
    """加载检查点"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"检查点不存在: {path}")
    return torch.load(path, map_location=device)


def load_pretrained_modules(model: torch.nn.Module, state_dict: dict,
                             module_prefixes: list, strict: bool = True):
    """加载预训练子模块权重
    
    Args:
        model: 目标模型
        state_dict: 预训练权重字典
        module_prefixes: 要加载的模块前缀列表, e.g. ['mise.backbone']
        strict: 是否严格匹配 key
    """
    model_state = model.state_dict()
    loaded_keys = []
    skipped_keys = []
    
    for k, v in state_dict.items():
        match = any(k.startswith(prefix) for prefix in module_prefixes)
        if match and k in model_state:
            if v.shape == model_state[k].shape:
                model_state[k] = v
                loaded_keys.append(k)
            else:
                skipped_keys.append(f"{k} (shape mismatch)")
        elif match:
            skipped_keys.append(f"{k} (not in model)")
    
    model.load_state_dict(model_state, strict=False)
    return loaded_keys, skipped_keys
