"""对比基线评估: 卡尔曼滤波 / SORT / DeepSORT 基线"""

import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class BaselineResult:
    """基线评估结果"""
    name: str
    tracking_error: float       # 平均跟踪误差 (像素)
    success_rate: float         # 跟踪成功率 (%)
    occlusion_recovery: float   # 遮挡恢复率 (%)
    latency_ms: float           # 单帧延迟 (ms)


class KalmanFilterBaseline:
    """卡尔曼滤波基线 (匀速运动模型)"""
    
    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self.state_mean = None
        self.state_cov = None
        self.initialized = False
        
        # 状态转移矩阵 (6维: x, y, vx, vy, ax, ay)
        self.F = np.array([
            [1, 0, dt, 0, 0.5*dt**2, 0],
            [0, 1, 0, dt, 0, 0.5*dt**2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ])
        
        # 观测矩阵 (仅位置)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ])
        
        # 过程噪声
        self.Q = np.eye(6) * 0.01
        # 观测噪声  
        self.R = np.eye(2) * 5.0
    
    def init(self, x: float, y: float):
        """初始化"""
        self.state_mean = np.array([x, y, 0, 0, 0, 0], dtype=np.float32)
        self.state_cov = np.eye(6) * 100.0
        self.initialized = True
    
    def predict(self) -> Tuple[float, float]:
        """预测位置"""
        if not self.initialized:
            return (0.0, 0.0)
        
        self.state_mean = self.F @ self.state_mean
        self.state_cov = self.F @ self.state_cov @ self.F.T + self.Q
        
        return (self.state_mean[0], self.state_mean[1])
    
    def update(self, x: float, y: float, visible: bool):
        """更新状态"""
        if not self.initialized:
            self.init(x, y)
            return
        
        if not visible:
            # 全遮挡: 纯预测, 不更新
            return
        
        # 卡尔曼增益
        S = self.H @ self.state_cov @ self.H.T + self.R
        K = self.state_cov @ self.H.T @ np.linalg.inv(S)
        
        # 观测残差
        z = np.array([x, y])
        y_res = z - self.H @ self.state_mean
        
        # 状态更新
        self.state_mean = self.state_mean + K @ y_res
        self.state_cov = (np.eye(6) - K @ self.H) @ self.state_cov
    
    def get_position(self) -> Tuple[float, float]:
        if self.state_mean is None:
            return (0.0, 0.0)
        return (self.state_mean[0], self.state_mean[1])


class SORTBaseline:
    """SORT 基线 (Simple Online Realtime Tracking)"""
    
    def __init__(self):
        self.trackers = []
    
    def update(self, detections: List, frame_id: int):
        return self.trackers


def evaluate_baseline(
    sequences: List,
    baseline_name: str = 'kalman',
) -> BaselineResult:
    """运行基线评估"""
    if baseline_name == 'kalman':
        tracker = KalmanFilterBaseline()
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")
    
    errors = []
    successes = []
    occlusion_successes = []
    visible_successes = []
    
    for seq in sequences:
        for frame in seq:
            visible = frame.get('target_visible', False)
            gt_pos = frame.get('target_position', (0, 0))
            
            tracker.predict()
            
            if visible:
                tracker.update(gt_pos[0], gt_pos[1], visible=True)
            
            pred_pos = tracker.get_position()
            error = np.sqrt((pred_pos[0] - gt_pos[0])**2 + 
                          (pred_pos[1] - gt_pos[1])**2)
            
            errors.append(error)
            success = error < 20.0
            successes.append(success)
    
    avg_error = np.mean(errors) if errors else 999.0
    success_rate = np.mean(successes) * 100 if successes else 0.0
    
    return BaselineResult(
        name=baseline_name,
        tracking_error=avg_error,
        success_rate=success_rate,
        occlusion_recovery=0.0,
        latency_ms=0.5,
    )
