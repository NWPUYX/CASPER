#!/usr/bin/env python3
"""Phase 3 训练入口: 端到端联合微调"""

import os
import sys
import argparse
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from src.models.casper import CASPER
from src.data.dataloader import create_dataloaders
from src.trainers.phase3_end2end_trainer import End2EndPhase3Trainer
from src.utils.checkpoint import load_pretrained_modules


def resolve_checkpoint(ckpt_path):
    if os.path.exists(ckpt_path):
        return ckpt_path
    base_dir, _ = os.path.split(ckpt_path)
    phase_base = base_dir
    if os.path.basename(phase_base) == 'checkpoints':
        phase_base = os.path.dirname(phase_base)
    candidates = []
    if os.path.exists(phase_base):
        for ts_dir in os.listdir(phase_base):
            cand = os.path.join(phase_base, ts_dir, 'checkpoints', 'best.pt')
            if os.path.exists(cand):
                candidates.append((os.path.getmtime(cand), cand))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    best_path = os.path.join(base_dir, 'best.pt')
    if os.path.exists(best_path):
        return best_path
    raise FileNotFoundError(f'未找到预训练检查点: {ckpt_path}')


def main(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    train_loader, val_loader = create_dataloaders(
        train_path=config['data']['train_path'],
        val_path=config['data']['val_path'],
        batch_size=config['training']['batch_size'],
        sequence_length=config['data']['sequence_length'],
        stride=config['data']['stride'],
        augment=config['data']['augment'],
        load_semantics=config['data']['load_semantics'],
    )

    model = CASPER(
        num_slots=config['model']['mise'].get('num_slots', 8),
        slot_dim=config['model']['mise'].get('slot_dim', 128),
        slot_iters=config['model']['mise'].get('slot_iters', 3),
        d_node=config['model']['mise'].get('d_node', 64),
        num_edge_types=config['model']['mise'].get('num_edge_types', 4) or config['model']['tg_causal'].get('num_edge_types', 4),
        d_task=config['model']['mise'].get('d_task', 128),
        num_memory_slots=config['model']['osmb'].get('num_slots', 64),
        d_app=config['model']['osmb'].get('d_app', 128),
        d_mot=config['model']['osmb'].get('d_mot', 64),
        d_sem=config['model']['osmb'].get('d_sem', 128),
        d_out=config['model']['osmb'].get('d_out', 128),
        d_time=config['model']['tg_causal'].get('d_time', 32),
        tgat_layers=config['model']['tg_causal'].get('tgat_layers', 2),
        num_heads=config['model']['tg_causal'].get('num_heads', 4),
        heatmap_H=config['model']['predictor'].get('H', 128),
        heatmap_W=config['model']['predictor'].get('W', 160),
        d_mem=config['model']['predictor'].get('d_mem', 128),
        use_profiler=args.profile,
    )

    # 加载 Phase 1 + 2 预训练权重
    for phase_name, ckpt_key in [('mise', 'mise'), ('osmb', 'osmb'), ('tg_causal', 'tg_causal')]:
        ckpt_path = config['pretrained'].get(ckpt_key)
        if ckpt_path:
            ckpt_path = resolve_checkpoint(ckpt_path)
            state = torch.load(ckpt_path, map_location='cpu')
            loaded, skipped = load_pretrained_modules(
                model, state['model_state_dict'],
                module_prefixes=[f'{ckpt_key}'],
            )
            print(f"Loaded {phase_name}: {len(loaded)} keys, skipped {len(skipped)}")

    trainer = End2EndPhase3Trainer(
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
    parser = argparse.ArgumentParser(description='Phase 3: End-to-end fine-tuning')
    parser.add_argument('--config', default='configs/phase3_end2end.yaml')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--exp-dir', default='experiments/phase3')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    main(args)
