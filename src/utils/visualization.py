"""数据与预测结果可视化工具"""

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List
import io


def plot_heatmap(heatmap: torch.Tensor, save_path: Optional[str] = None,
                 title: str = 'Prediction Heatmap') -> np.ndarray:
    """绘制概率热力图
    
    Args:
        heatmap: [H, W]
        save_path: 可选, 保存路径
        title: 图标题
    Returns:
        numpy 数组 (可用于 tensorboard)
    """
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    im = ax.imshow(heatmap.cpu().numpy(), cmap='hot', interpolation='bilinear')
    ax.set_title(title)
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        return None
    else:
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close()
        return buf


def plot_scene_graph(edge_adj: torch.Tensor, node_labels: List[str],
                     save_path: Optional[str] = None) -> Optional[np.ndarray]:
    """绘制场景图谱
    
    Args:
        edge_adj: [K, K], 邻接矩阵
        node_labels: 节点标签列表
    """
    K = len(node_labels)
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    
    # 圆形布局
    angles = np.linspace(0, 2 * np.pi, K, endpoint=False)
    x = np.cos(angles)
    y = np.sin(angles)
    
    # 画边
    adj = edge_adj.cpu().numpy()
    for i in range(K):
        for j in range(K):
            if adj[i, j] > 0.1 and i != j:
                ax.plot([x[i], x[j]], [y[i], y[j]], 'gray', alpha=adj[i, j],
                       linewidth=adj[i, j] * 3)
    
    # 画节点
    ax.scatter(x, y, s=200, c='steelblue', zorder=5)
    for i, label in enumerate(node_labels):
        ax.annotate(label, (x[i], y[i]), xytext=(5, 5),
                   textcoords='offset points', fontsize=10)
    
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Scene Graph')
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        return None
    else:
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close()
        return buf


def plot_semantic_maps(energy_map: torch.Tensor, temp_map: torch.Tensor,
                       img: Optional[torch.Tensor] = None,
                       save_path: Optional[str] = None) -> Optional[np.ndarray]:
    """绘制三路语义图
    
    Args:
        energy_map: [H, W] (pixel labels)
        temp_map: [H, W] (pixel labels)
        img: 可选, 原始图像
    """
    num_plots = 4 if img is not None else 3
    fig, axes = plt.subplots(1, num_plots, figsize=(4 * num_plots, 4))
    
    if img is not None:
        axes[0].imshow(img.cpu().numpy(), cmap='gray')
        axes[0].set_title('IR Image')
        axes[0].axis('off')
        start = 1
    else:
        start = 0
    
    cmaps = ['viridis', 'plasma', 'coolwarm']
    titles = ['Energy Semantics', 'Temporal Semantics', 'Topology Semantics']
    
    for i, (m, title) in enumerate(zip(
        [energy_map, temp_map], titles[:2]
    )):
        ax = axes[start + i]
        im = ax.imshow(m.cpu().numpy(), cmap=cmaps[i], interpolation='nearest')
        ax.set_title(title)
        ax.axis('off')
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        return None
    else:
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close()
        return buf


def visualize_prediction(img: torch.Tensor, heatmap: torch.Tensor,
                         gt_center: Optional[torch.Tensor] = None,
                         save_path: Optional[str] = None) -> np.ndarray:
    """在原始图像上叠加预测热力图和真值"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    ax.imshow(img.cpu().numpy(), cmap='gray', alpha=0.7)
    ax.imshow(heatmap.cpu().numpy(), cmap='hot', alpha=0.5)
    
    if gt_center is not None:
        ax.scatter(gt_center[1].item(), gt_center[0].item(),
                  c='cyan', s=50, marker='x', linewidths=3, label='GT')
    
    ax.axis('off')
    ax.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        return None
    else:
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close()
        return buf


def plot_sequence_overview(frames: torch.Tensor, predictions: List[torch.Tensor],
                           gt_centers: Optional[List[torch.Tensor]] = None,
                           max_frames: int = 8) -> np.ndarray:
    """绘制序列预测概览"""
    T = min(len(predictions), max_frames)
    fig, axes = plt.subplots(2, T, figsize=(4 * T, 6))
    
    for t in range(T):
        # 原始图像
        axes[0, t].imshow(frames[t].cpu().numpy(), cmap='gray')
        axes[0, t].set_title(f'Frame {t}')
        axes[0, t].axis('off')
        
        # 预测热力图
        axes[1, t].imshow(predictions[t].cpu().numpy(), cmap='hot')
        if gt_centers is not None and t < len(gt_centers) and gt_centers[t] is not None:
            axes[1, t].scatter(gt_centers[t][1].item(), gt_centers[t][0].item(),
                             c='cyan', s=30, marker='x')
        axes[1, t].axis('off')
    
    plt.tight_layout()
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close()
    return buf
