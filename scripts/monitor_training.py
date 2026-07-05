"""Monitor training logs and TensorBoard events, produce CSV/plots."""
import os
import re
import sys
import json
import time
import argparse
from datetime import datetime
from collections import defaultdict

try:
    from tensorboard.backend.event_processing import event_accumulator
    HAS_TB = True
except Exception:
    HAS_TB = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def parse_log_file(log_path):
    """Parse lines like [2026-07-05 11:40:20] INFO: Epoch 2/99 | loss=1.6110 | lr=3.00e-04"""
    records = []
    if not os.path.exists(log_path):
        return records
    epoch_re = re.compile(r'Epoch\s+(\d+)/(\d+)\s*\|\s*loss=([\d.eE+-]+)\s*\|\s*lr=([\d.eE+-]+)')
    metric_re = re.compile(r'\s+(train|val)/([\w_]+):\s+([\d.eE+-]+)')
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            m = epoch_re.search(line)
            if m:
                records.append({
                    'timestamp': line[1:20] if line.startswith('[') else None,
                    'epoch': int(m.group(1)),
                    'total_epochs': int(m.group(2)),
                    'loss': float(m.group(3)),
                    'lr': float(m.group(4)),
                })
    return records


def parse_tensorboard(tb_dir):
    """Read scalars from TensorBoard event files."""
    if not HAS_TB:
        return {}
    data = defaultdict(lambda: defaultdict(list))
    for root, dirs, files in os.walk(tb_dir):
        for f in files:
            if f.startswith('events.out.tfevents'):
                ea = event_accumulator.EventAccumulator(os.path.join(root, f))
                ea.Reload()
                tags = ea.Tags()['scalars']
                for tag in tags:
                    events = ea.Scalars(tag)
                    for e in events:
                        data[tag][e.step].append(e.value)
    return data


def export_csv(records, out_path):
    import csv
    keys = ['timestamp', 'epoch', 'total_epochs', 'loss', 'lr']
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in records:
            w.writerow(r)


def plot_curves(records, save_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        print('matplotlib not available, skip plotting')
        return
    epochs = [r['epoch'] for r in records]
    losses = [r['loss'] for r in records]
    lrs = [r['lr'] for r in records]
    if not epochs:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, losses, marker='o', label='loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Curve')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'loss_curve.png'), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-dir', required=True, help='Experiment directory to monitor')
    parser.add_argument('--out-dir', default=None, help='Output dir for CSV/plots')
    parser.add_argument('--watch', action='store_true', help='Keep polling log file')
    parser.add_argument('--interval', type=int, default=60, help='Polling interval seconds')
    args = parser.parse_args()

    log_path = os.path.join(args.exp_dir, 'logs', 'casper.log')
    tb_dir = os.path.join(args.exp_dir, 'logs', 'tensorboard')
    out_dir = args.out_dir or os.path.join(args.exp_dir, 'monitor')
    os.makedirs(out_dir, exist_ok=True)

    print(f'Monitoring: {args.exp_dir}')
    print(f'Log: {log_path}')
    print(f'TensorBoard: {tb_dir}')
    print(f'Output: {out_dir}')

    def refresh():
        records = parse_log_file(log_path)
        export_csv(records, os.path.join(out_dir, 'training.csv'))
        plot_curves(records, out_dir)
        tb_data = parse_tensorboard(tb_dir)
        if tb_data:
            with open(os.path.join(out_dir, 'tensorboard_scalars.json'), 'w') as f:
                # convert nested defaultdict to plain dict
                plain = {tag: {str(k): v for k, v in steps.items()} for tag, steps in tb_data.items()}
                json.dump(plain, f, indent=2)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] updated: {len(records)} epochs, {len(tb_data)} TB tags')
        return records

    if args.watch:
        while True:
            refresh()
            time.sleep(args.interval)
    else:
        refresh()


if __name__ == '__main__':
    main()
