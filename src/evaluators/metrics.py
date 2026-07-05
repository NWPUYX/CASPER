"""评估指标计算"""

import torch
import torch.nn.functional as F
import numpy as np


def compute_mIoU(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    """计算语义分割 mIoU
    
    Args:
        pred: [B, H, W] 预测类别标签
        target: [B, H, W] 真值标签
        num_classes: 类别数
    """
    ious = []
    for c in range(num_classes):
        pred_c = (pred == c)
        target_c = (target == c)
        
        intersection = (pred_c & target_c).sum().float()
        union = (pred_c | target_c).sum().float()
        
        if union > 0:
            ious.append((intersection / union).item())
        else:
            ious.append(float('nan'))
    
    return np.nanmean(ious)


def compute_topk_accuracy(pred: torch.Tensor, target: torch.Tensor, k: int = 1) -> float:
    """计算 Top-k 准确率
    
    Args:
        pred: [B, K] 预测概率
        target: [B] 真值索引
    """
    _, topk_indices = pred.topk(k, dim=-1)
    correct = (topk_indices == target.unsqueeze(-1)).any(dim=-1)
    return correct.float().mean().item()


def compute_prediction_error(heatmap: torch.Tensor, target_center: torch.Tensor) -> float:
    """计算预测热力图的 L2 定位误差 (像素)
    
    Args:
        heatmap: [H, W] 预测热力图
        target_center: [2] 目标中心 (归一化到 [0,1])
    """
    H, W = heatmap.shape
    
    # 热力图 argmax
    flat = heatmap.reshape(-1)
    max_idx = flat.argmax().item()
    pred_y = max_idx // W
    pred_x = max_idx % W
    
    gt_y = int(target_center[0].item() * H)
    gt_x = int(target_center[1].item() * W)
    
    error = np.sqrt((pred_y - gt_y) ** 2 + (pred_x - gt_x) ** 2)
    return error


def compute_tracking_success_rate(
    predictions: list,          # 每帧 [H, W]
    gt_centers: list,           # 每帧 [2]
    threshold: float = 20.0,    # 成功跟踪阈值 (像素)
) -> dict:
    """计算跟踪成功率
    
    Returns:
        overall_rate: 整体跟踪成功率
        occlusion_rate: 遮挡期间的跟踪成功率
        visible_rate: 可见期间的跟踪成功率
    """
    T = len(predictions)
    successes = []
    occ_successes = []
    vis_successes = []
    
    for t in range(T):
        if gt_centers[t] is None:
            continue
        
        error = compute_prediction_error(predictions[t], gt_centers[t])
        success = error < threshold
        successes.append(success)
        
        # 根据 gt 分场景
        # 简化为无遮挡分类
        
    overall = np.mean(successes) if successes else 0.0
    return {
        'overall': overall,
        'occlusion': 0.0,  # 需 gt 遮挡标签
        'visible': 0.0,
    }


def compute_gmm_nll(
    mu: torch.Tensor,      # [n, 2]
    sigma: torch.Tensor,   # [n, 2]
    weight: torch.Tensor,  # [n]
    target: torch.Tensor,  # [2]
) -> float:
    """计算 GMM 负对数似然"""
    diff = target.unsqueeze(0) - mu  # [n, 2]
    prec = 1.0 / (sigma + 1e-8)
    exp_term = -0.5 * (diff ** 2 * prec).sum(dim=-1)  # [n]
    log_p = exp_term - torch.log(sigma).sum(dim=-1) + torch.log(weight + 1e-8)
    return -torch.logsumexp(log_p, dim=-1).item()
