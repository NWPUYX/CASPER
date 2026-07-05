"""训练器基类"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
from collections import defaultdict

from src.utils.logger import Logger, TensorboardLogger
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.early_stopping import EarlyStopping


class BaseTrainer:
    """训练器基类, 提供日志、检查点、评估等通用功能"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: dict = None,
        device: str = 'cuda',
        experiment_dir: str = 'experiments',
        resume_path: Optional[str] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or {}
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 实验目录
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        self.exp_dir = os.path.join(experiment_dir, timestamp)
        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, 'checkpoints'), exist_ok=True)
        os.makedirs(os.path.join(self.exp_dir, 'logs'), exist_ok=True)
        
        # 日志
        self.logger = Logger(os.path.join(self.exp_dir, 'logs'))
        self.tb_logger = TensorboardLogger(os.path.join(self.exp_dir, 'logs/tensorboard'))
        
        # 优化器和调度器
        self.optimizer = None
        self.scheduler = None
        
        # 训练状态
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stopping: Optional[EarlyStopping] = None
        if self.config.get('early_stopping_patience'):
            self.early_stopping = EarlyStopping(
                patience=int(self.config['early_stopping_patience']),
                min_delta=float(self.config.get('early_stopping_min_delta', 1e-4)),
                mode='min',
                warmup_epochs=int(self.config.get('early_stopping_warmup_epochs', 0)),
            )
        
        # 断点续训
        if resume_path:
            self._load_resume(resume_path)
    
    def _load_resume(self, path: str):
        state = load_checkpoint(path, self.device)
        self.model.load_state_dict(state['model_state_dict'])
        if self.optimizer and 'optimizer_state_dict' in state:
            self.optimizer.load_state_dict(state['optimizer_state_dict'])
        if self.scheduler and 'scheduler_state_dict' in state:
            self.scheduler.load_state_dict(state['scheduler_state_dict'])
        self.global_step = state.get('global_step', 0)
        self.current_epoch = state.get('epoch', 0)
        self.best_val_loss = state.get('best_val_loss', float('inf'))
        if self.early_stopping is not None and 'early_stopping_state_dict' in state:
            self.early_stopping.load_state_dict(state['early_stopping_state_dict'])
        self.logger.info(f"Resumed from {path}, epoch={self.current_epoch}")
    
    def save_checkpoint(self, is_best: bool = False):
        state = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'early_stopping_state_dict': self.early_stopping.state_dict() if self.early_stopping else None,
        }
        
        ckpt_dir = os.path.join(self.exp_dir, 'checkpoints')
        
        # 定期保存
        if self.current_epoch % 5 == 0:
            path = os.path.join(ckpt_dir, f'epoch_{self.current_epoch}.pt')
            save_checkpoint(state, ckpt_dir, f'epoch_{self.current_epoch}.pt')
            self.logger.info(f"Checkpoint saved: {path}")
        
        # 最优模型
        if is_best:
            save_checkpoint(state, ckpt_dir, 'best.pt')
            self.logger.info(f"Best model saved (val_loss={self.best_val_loss:.4f})")
    
    def log_metrics(self, metrics: Dict[str, float], prefix: str = 'train'):
        """记录标量指标到 TensorBoard 和日志"""
        for name, value in metrics.items():
            tag = f'{prefix}/{name}'
            self.tb_logger.log_scalar(tag, value, self.global_step)
            if value > 10:
                self.logger.info(f'  {tag}: {value:.2f}')
            else:
                self.logger.info(f'  {tag}: {value:.6f}')
    
    def train_epoch(self) -> Dict[str, float]:
        """训练一个 epoch (子类覆盖)"""
        raise NotImplementedError
    
    def validate(self) -> Dict[str, float]:
        """验证 (子类覆盖)"""
        raise NotImplementedError
    
    def fit(self, num_epochs: int):
        """完整训练流程"""
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Experiment dir: {self.exp_dir}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Config: {self.config}")

        if self.early_stopping is not None:
            self.logger.info(
                f"Early stopping enabled: patience={self.early_stopping.patience}, "
                f"min_delta={self.early_stopping.min_delta}"
            )

        for epoch in range(self.current_epoch, self.current_epoch + num_epochs):
            self.current_epoch = epoch
            
            # 训练
            self.model.train()
            train_metrics = self.train_epoch()
            
            # 验证
            if self.val_loader is not None:
                self.model.eval()
                val_metrics = self.validate()
                self.log_metrics(val_metrics, prefix='val')
                
                # 检查最优模型
                val_loss = val_metrics.get('loss', float('inf'))
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                
                # 学习率调整
                if self.scheduler is not None:
                    self.scheduler.step(val_loss)
            else:
                is_best = False
                if self.scheduler is not None:
                    self.scheduler.step()
            
            # Check early stopping
            if self.early_stopping is not None:
                should_stop = self.early_stopping(val_loss, epoch)
                if should_stop:
                    self.logger.info(
                        f"Early stopping triggered after {self.early_stopping.counter} epochs "
                        f"without improvement. Best val_loss={self.early_stopping.best_score:.6f}"
                    )
                    break
            
            # 保存检查点
            if epoch % 5 == 0 or is_best:
                self.save_checkpoint(is_best=is_best)
            
            # 日志
            lr = self.optimizer.param_groups[0]['lr'] if self.optimizer else 0
            self.logger.info(
                f"Epoch {epoch}/{num_epochs-1} | "
                f"loss={train_metrics.get('loss', 0):.4f} | "
                f"lr={lr:.2e}"
            )
        
        reason = "Early stopping triggered" if (self.early_stopping and self.early_stopping.early_stop) else "Max epochs reached"
        self.logger.info(f"Training completed. Reason: {reason}")
        self.tb_logger.close()
