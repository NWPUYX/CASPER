"""仿真数据生成接口 (占位, 需对接项目已有仿真平台)

实际使用时, 调用项目组已有的"红外空空导弹数字化抗干扰仿真平台"API。
"""

import os
import json
import numpy as np
from typing import Optional
from dataclasses import dataclass, field
from PIL import Image


@dataclass
class SimulationConfig:
    """仿真配置"""
    num_scenes: int = 10
    frames_per_scene: int = 2000
    image_size: tuple = (512, 640)
    
    # 对抗策略参数
    decoy_density: str = 'high'  # low, medium, high
    target_maneuver: str = 'evasive'  # straight, weaving, evasive
    occlusion_type: str = 'full'  # partial, full, sequential
    
    output_dir: str = 'data/raw/simulation'


class SimulationPipeline:
    """仿真数据生成管线
    
    对接项目组已有的红外空空导弹数字化抗干扰仿真平台。
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
    
    def generate_scene(self, scene_id: int) -> str:
        """生成一个仿真场景
        
        实际使用时调用仿真平台 API。
        这里作为接口占位。
        """
        scene_dir = os.path.join(
            self.config.output_dir, f'scene_{scene_id:03d}'
        )
        os.makedirs(os.path.join(scene_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(scene_dir, 'semantic'), exist_ok=True)
        
        # 遍历帧
        for frame_id in range(self.config.frames_per_scene):
            # 仿真引擎生成帧 (此处为模拟)
            image = np.random.randn(512, 640).astype(np.float32)
            energy_gt = np.random.randint(0, 4, (128, 160), dtype=np.uint8)
            temporal_gt = np.random.randint(0, 5, (128, 160), dtype=np.uint8)
            
            # 保存图像
            img_path = f'images/{frame_id:06d}.png'
            Image.fromarray((image * 255).astype(np.uint8)).save(
                os.path.join(scene_dir, img_path)
            )
            
            # 保存语义图
            sem_path = f'semantic/{frame_id:06d}'
            Image.fromarray(energy_gt).save(
                os.path.join(scene_dir, f'{sem_path}_energy.png')
            )
            Image.fromarray(temporal_gt).save(
                os.path.join(scene_dir, f'{sem_path}_temporal.png')
            )
        
        return scene_dir
    
    def generate_all(self):
        """生成所有场景"""
        all_meta = []
        for i in range(self.config.num_scenes):
            scene_dir = self.generate_scene(i)
            all_meta.append(scene_dir)
        
        return all_meta


def run_simulation(config: Optional[SimulationConfig] = None):
    """运行仿真数据生成"""
    if config is None:
        config = SimulationConfig()
    
    pipeline = SimulationPipeline(config)
    return pipeline.generate_all()
