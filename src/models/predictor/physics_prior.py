"""物理先验项生成器: 可微分弹道物理模型

物理假设: 目标向诱饵投放反方向以最大过载规避
输出: 一个扇形的物理先验偏移场 D_physics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PhysicsPriorGenerator(nn.Module):
    """物理先验偏移场生成器
    
    生成一个基于运动学模型的扇形搜索区域:
        - 中心: 目标消失前位置 + 逃逸方向 × 最大位移
        - 角度宽度: ±30 度
        - 距离: 根据时间 × 最大过载估计
    
    可通过坐标参数配置热力图分辨率。
    """
    
    def __init__(self, H: int = 128, W: int = 160):
        super().__init__()
        # 坐标网格
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0, 1, H),
            torch.linspace(0, 1, W),
            indexing='ij',
        )
        self.register_buffer('grid_y', grid_y)  # [H, W]
        self.register_buffer('grid_x', grid_x)  # [H, W]
        
        self.H = H
        self.W = W
    
    def forward(
        self,
        target_last_center: torch.Tensor,  # [B, 2] = [cy, cx] 归一化到 [0,1]
        v_target_last: torch.Tensor,       # [B, 2] = [vy, vx] 速度 (像素/帧)
        v_eject: torch.Tensor,             # [B, 2] = [vy, vx] 诱饵弹射方向
        t_since_occ: torch.Tensor,         # [B] 距遮挡开始帧数
        max_g: float = 12.0,               # 最大过载 G
        dt: float = 0.02,                  # 帧间时长 (秒)
        pixels_per_meter: float = 0.5,     # 像素/米 比例
    ) -> torch.Tensor:
        """生成物理先验偏移场
        
        Returns:
            D_physics: [B, H, W] log-scale 偏移场
        """
        B = target_last_center.shape[0]
        device = target_last_center.device
        
        # 1. 目标逃逸方向 = -(诱饵投放方向)
        v_eject_norm = F.normalize(v_eject, dim=-1)  # [B, 2]
        escape_dir = -v_eject_norm  # [B, 2]
        
        # 2. 最大运动范围 (像素)
        max_accel = max_g * 9.8  # m/s^2
        displacement_m = 0.5 * max_accel * (t_since_occ * dt) ** 2  # [B] 米
        displacement_px = displacement_m * pixels_per_meter  # [B] 像素
        
        # 归一化到 [0,1] 坐标空间
        displacement_norm = displacement_px / max(self.H, self.W)  # [B]
        
        # 3. 扇形范围
        center_y = target_last_center[:, 0] + escape_dir[:, 0] * displacement_norm  # [B]
        center_x = target_last_center[:, 1] + escape_dir[:, 1] * displacement_norm  # [B]
        
        angle_width = math.pi / 6  # 30 度
        
        # 4. 逐样本计算偏移场
        D_physics_list = []
        
        for b in range(B):
            cy = center_y[b].clamp(0, 1)
            cx = center_x[b].clamp(0, 1)
            dir_y = escape_dir[b, 0]
            dir_x = escape_dir[b, 1]
            disp = displacement_norm[b].clamp(min=0.01)
            
            # 从中心出发的向量
            vec_y = self.grid_y - cy  # [H, W]
            vec_x = self.grid_x - cx
            
            # 距离
            dist = torch.sqrt(vec_y ** 2 + vec_x ** 2 + 1e-8)  # [H, W]
            
            # 与逃逸方向的夹角
            dot = vec_y * dir_y + vec_x * dir_x  # [H, W]
            cos_angle = dot / (dist + 1e-8)
            angle = torch.acos(cos_angle.clamp(-1.0, 1.0))  # [H, W]
            
            # 扇区掩码
            mask = (dist < disp) & (angle < angle_width)
            
            # 高斯先验
            sigma = disp / 3.0
            D_gaussian = -(dist ** 2) / (2 * sigma ** 2 + 1e-8)  # [H, W]
            
            D_physics_b = D_gaussian * mask.float()
            D_physics_list.append(D_physics_b)
        
        D_physics = torch.stack(D_physics_list)  # [B, H, W]
        return D_physics
