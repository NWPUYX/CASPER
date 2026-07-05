#!/usr/bin/env python3
"""Phase 2 训练入口: OSMB + TG-Causal 联合训练"""

import os
import sys
import argparse
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from src.models.casper import CASPER
from src.data.dataloader import create_dataloaders
from src.trainers.phase2_causal_trainer import CausalPhase2Trainer
from src.utils.checkpoint import load_pretrained_modules


def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 数据
    train_loader, val_loader = create_dataloaders(
        train_path=config['data']['train_path'],
        val_path=config['data']['val_path'],
        batch_size=config['training']['batch_size'],
        sequence_length=config['data']['sequence_length'],
        stride=config['data']['stride'],
        augment=config['data']['augment'],
        load_semantics=config['data']['load_semantics'],
    )
    
    # 模型
    mise_cfg = config['model']['mise']
    osmb_cfg = config['model']['osmb']
    tg_cfg = config['model']['tg_causal']
    model = CASPER(
        num_slots=mise_cfg.get('num_slots', 8),
        slot_dim=mise_cfg.get('slot_dim', 128),
        slot_iters=mise_cfg.get('slot_iters', 3),
        d_node=mise_cfg.get('d_node', 64),
        num_edge_types=mise_cfg.get('num_edge_types', 4) or tg_cfg.get('num_edge_types', 4),
        d_task=mise_cfg.get('d_task', 128),
        num_memory_slots=osmb_cfg.get('num_slots', 64),
        d_app=osmb_cfg.get('d_app', 128),
        d_mot=osmb_cfg.get('d_mot', 64),
        d_sem=osmb_cfg.get('d_sem', 128),
        d_out=osmb_cfg.get('d_out', 128),
        d_time=tg_cfg.get('d_time', 32),
        tgat_layers=tg_cfg.get('tgat_layers', 2),
        num_heads=tg_cfg.get('num_heads', 4),
        use_profiler=args.profile,
    )
    
    # 加载 Phase 1 预训练权重
    if args.pretrained_mise:
        state = torch.load(args.pretrained_mise, map_location='cpu')
        loaded, skipped = load_pretrained_modules(
            model, state['model_state_dict'],
            module_prefixes=['mise.backbone', 'mise.semantic_heads'],
        )
        print(f"Loaded MISE pretrained: {len(loaded)} keys, skipped: {len(skipped)}")
    
    # 训练
    trainer = CausalPhase2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        device=args.device,
        experiment_dir=args.exp_dir,
        resume_path=args.resume,
    )
    trainer.fit(config['training']['num_epochs'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phase 2: OSMB + TG-Causal training')
    parser.add_argument('--config', default='configs/phase2_memory_causal.yaml')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--exp-dir', default='experiments/phase2')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--pretrained-mise', default=None,
                        help='Phase 1 checkpoint path')
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    # 自动定位 Phase 1 最新 best.pt
    if args.pretrained_mise is None:
        phase1_dir = 'experiments/phase1'
        candidates = []
        if os.path.exists(phase1_dir):
            for ts_dir in os.listdir(phase1_dir):
                best_path = os.path.join(phase1_dir, ts_dir, 'checkpoints', 'best.pt')
                if os.path.exists(best_path):
                    candidates.append((os.path.getmtime(best_path), best_path))
        if candidates:
            candidates.sort(reverse=True)
            args.pretrained_mise = candidates[0][1]
        else:
            raise FileNotFoundError(f'未找到 Phase 1 检查点: {phase1_dir}/*/checkpoints/best.pt')

    main(args)
