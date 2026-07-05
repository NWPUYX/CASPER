"""日志记录工具"""

import os
import logging
from typing import Optional
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """控制台 + 文件日志"""
    
    def __init__(self, log_dir: str, name: str = 'casper'):
        os.makedirs(log_dir, exist_ok=True)
        
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        
        # 文件 handler
        fh = logging.FileHandler(os.path.join(log_dir, f'{name}.log'))
        fh.setLevel(logging.INFO)
        
        # 控制台 handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
    
    def info(self, msg: str):
        self.logger.info(msg)
    
    def warning(self, msg: str):
        self.logger.warning(msg)
    
    def error(self, msg: str):
        self.logger.error(msg)


class TensorboardLogger:
    """TensorBoard 日志封装"""
    
    def __init__(self, log_dir: str):
        self.writer = SummaryWriter(log_dir)
    
    def log_scalar(self, tag: str, value: float, step: int):
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, tag: str, value_dict: dict, step: int):
        self.writer.add_scalars(tag, value_dict, step)
    
    def log_image(self, tag: str, img_tensor, step: int):
        self.writer.add_image(tag, img_tensor, step)
    
    def log_histogram(self, tag: str, values, step: int):
        self.writer.add_histogram(tag, values, step)
    
    def close(self):
        self.writer.close()
