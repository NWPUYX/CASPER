"""数据增强 (红外图像特有)"""

import torch
import random
import numpy as np
from typing import List, Callable


class RandomBrightnessContrast:
    """随机亮度/对比度调整 (模拟红外传感器增益变化)"""
    
    def __init__(self, brightness_range: float = 0.3, contrast_range: float = 0.3, p: float = 0.5):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.p = p
    
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return image
        
        img = image.float()
        brightness = 1.0 + random.uniform(-self.brightness_range, self.brightness_range)
        contrast = 1.0 + random.uniform(-self.contrast_range, self.contrast_range)
        
        mean = img.mean()
        img = (img - mean) * contrast + mean * brightness
        return torch.clamp(img, 0, 1)


class RandomNoise:
    """随机高斯/泊松噪声 (模拟传感器噪声)"""
    
    def __init__(self, noise_std: float = 0.05, p: float = 0.3):
        self.noise_std = noise_std
        self.p = p
    
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return image
        
        noise = torch.randn_like(image) * self.noise_std
        return torch.clamp(image + noise, 0, 1)


class RandomBlur:
    """随机高斯模糊 (模拟离焦/运动模糊)"""
    
    def __init__(self, max_kernel: int = 5, p: float = 0.3):
        self.max_kernel = max_kernel
        self.p = p
    
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return image
        
        k = random.choice([3, 5]) if self.max_kernel >= 5 else 3
        # 使用简单的高斯滤波
        sigma = random.uniform(0.5, 1.5)
        kernel = self._gaussian_kernel(k, sigma)
        kernel = kernel.view(1, 1, k, k)
        
        pad = k // 2
        # image shape is [1, H, W]; conv2d expects [N, C, H, W]
        img = image.unsqueeze(0)  # [1, 1, H, W]
        blurred = torch.nn.functional.conv2d(img, kernel, padding=pad)
        return blurred.squeeze(0)
    
    @staticmethod
    def _gaussian_kernel(k: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(k, dtype=torch.float32) - k // 2
        kernel = torch.exp(-coords**2 / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        return kernel.unsqueeze(1) * kernel.unsqueeze(0)


class RandomCrop:
    """随机裁剪 (保持原图尺寸)"""
    
    def __init__(self, scale_range: tuple = (0.8, 1.0), p: float = 0.5):
        self.scale_range = scale_range
        self.p = p
    
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return image
        
        H, W = image.shape[-2:]
        scale = random.uniform(*self.scale_range)
        crop_h, crop_w = int(H * scale), int(W * scale)
        
        y = random.randint(0, H - crop_h)
        x = random.randint(0, W - crop_w)
        
        cropped = image[..., y:y+crop_h, x:x+crop_w]
        return torch.nn.functional.interpolate(
            cropped.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False
        ).squeeze(0)


class Compose:
    """组合多个数据增强"""
    
    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms
    
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            image = t(image)
        return image


def get_default_augmentation(augment: bool = True) -> Compose:
    """获取默认数据增强管线"""
    if not augment:
        return Compose([])
    
    return Compose([
        RandomBrightnessContrast(p=0.5),
        RandomNoise(p=0.3),
        RandomBlur(p=0.2),
        RandomCrop(p=0.3),
    ])
