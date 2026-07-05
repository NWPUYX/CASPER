#!/usr/bin/env python3
"""Phase 1 训练入口: MISE 预训练"""

import os
import sys
import argparse
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.casper import CASPER
from src.data.dataloader import create_dataloaders
from src.trainers.phase1_mise_trainer import MISEPhase1Trainer


def main(args):
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 创建数据加载器
    train_loader, val_loader = create_dataloaders(
        train_path=config['data']['train_path'],
        val_path=config['data']['val_path'],
        batch_size=config['training']['batch_size'],
        sequence_length=config['data']['sequence_length'],
        stride=config['data']['stride'],
        augment=config['data']['augment'],
        load_semantics=config['data']['load_semantics'],
    )
    
    # 创建模型
    mise_cfg = config['model']['mise']
    model = CASPER(
        num_slots=mise_cfg.get('num_slots', 8),
        slot_dim=mise_cfg.get('slot_dim', 128),
        slot_iters=mise_cfg.get('slot_iters', 3),
        d_node=mise_cfg.get('d_node', 64),
        num_edge_types=mise_cfg.get('num_edge_types', 4),
        d_task=mise_cfg.get('d_task', 128),
        use_profiler=args.profile,
    )
    
    # 创建训练器
    trainer = MISEPhase1Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        device=args.device,
        experiment_dir=args.exp_dir,
        resume_path=args.resume,
    )
    
    # 开始训练
    trainer.fit(config['training']['num_epochs'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phase 1: MISE pre-training')
    parser.add_argument('--config', type=str, default='configs/phase1_mise.yaml',
                        help='Training config file')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--exp-dir', type=str, default='experiments/phase1',
                        help='Experiment directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--profile', action='store_true',
                        help='Enable profiler')
    args = parser.parse_args()
    main(args)
