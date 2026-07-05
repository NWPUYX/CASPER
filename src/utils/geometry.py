"""几何计算与匹配工具"""

import torch
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """计算两个边界框的 IoU
    
    Args:
        box1, box2: [x1, y1, x2, y2] 格式的边界框, shape [N, 4] 或 [4]
    Returns:
        IoU 值
    """
    if box1.dim() == 1:
        box1 = box1.unsqueeze(0)
    if box2.dim() == 1:
        box2 = box2.unsqueeze(0)
    
    xA = torch.max(box1[:, 0], box2[:, 0])
    yA = torch.max(box1[:, 1], box2[:, 1])
    xB = torch.min(box1[:, 2], box2[:, 2])
    yB = torch.min(box1[:, 3], box2[:, 3])
    
    inter = torch.clamp(xB - xA, min=0) * torch.clamp(yB - yA, min=0)
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    
    union = area1 + area2 - inter
    return inter / (union + 1e-8)


def hungarian_match(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor,
                    pred_classes: torch.Tensor, gt_classes: torch.Tensor,
                    iou_threshold: float = 0.3) -> torch.Tensor:
    """用匈牙利算法进行预测框与真值框的匹配
    
    Args:
        pred_boxes: [N_pred, 4], 预测边界框
        gt_boxes: [N_gt, 4], 真值边界框
        pred_classes: [N_pred], 预测类别
        gt_classes: [N_gt], 真值类别
        iou_threshold: 有效匹配的最小 IoU
    Returns:
        assignment: [N_pred], 每个预测匹配的真值索引(-1 表示无匹配)
    """
    iou_matrix = compute_iou(pred_boxes, gt_boxes)  # [N_pred, N_gt]
    
    # 类别不匹配的代价设为无穷大
    class_match = pred_classes.unsqueeze(1) == gt_classes.unsqueeze(0)  # [N_pred, N_gt]
    cost = -iou_matrix  # 最大化 IoU = 最小化负 IoU
    cost[~class_match] = 1e9
    
    # 匈牙利匹配
    pred_idx, gt_idx = linear_sum_assignment(cost.cpu().numpy())
    
    assignment = torch.full((pred_boxes.shape[0],), -1, dtype=torch.long)
    for p, g in zip(pred_idx, gt_idx):
        if iou_matrix[p, g] >= iou_threshold:
            assignment[p] = g
    return assignment


def bbox_to_center(bbox: torch.Tensor) -> torch.Tensor:
    """边界框转中心坐标 [x1,y1,x2,y2] -> [cx, cy]"""
    return torch.stack([(bbox[..., 0] + bbox[..., 2]) / 2,
                        (bbox[..., 1] + bbox[..., 3]) / 2], dim=-1)


def center_distance(c1: torch.Tensor, c2: torch.Tensor) -> torch.Tensor:
    """两个中心点之间的欧氏距离"""
    return torch.norm(c1 - c2, dim=-1)


def gaussian_heatmap(H: int, W: int, center: torch.Tensor,
                     sigma: float = 20.0) -> torch.Tensor:
    """生成二维高斯热力图
    
    Args:
        H, W: 输出尺寸
        center: [2] = [cy, cx], 高斯中心坐标 (归一化到 [0,1])
        sigma: 高斯标准差 (像素)
    Returns:
        heatmap: [H, W]
    """
    y = torch.arange(H, dtype=torch.float32)
    x = torch.arange(W, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    cy, cx = center[0] * H, center[1] * W
    heatmap = torch.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * sigma**2))
    return heatmap / (heatmap.sum() + 1e-8)


def angle_between(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """两个二维向量之间的夹角 (弧度)"""
    dot = (v1 * v2).sum(dim=-1)
    norm = torch.norm(v1, dim=-1) * torch.norm(v2, dim=-1) + 1e-8
    cos_angle = torch.clamp(dot / norm, -1.0, 1.0)
    return torch.acos(cos_angle)
