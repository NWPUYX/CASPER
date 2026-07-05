#!/bin/bash
# 数据预处理脚本

set -e

DATA_DIR=${1:-"data/raw/simulation"}
OUTPUT_DIR=${2:-"data/processed"}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

echo "=== Data Preparation ==="
echo "Input: $DATA_DIR"
echo "Output: $OUTPUT_DIR"

# 1. 检查原始数据
if [ ! -d "$DATA_DIR" ]; then
    echo "Warning: Raw data directory $DATA_DIR not found."
    echo "Place your simulation data in this directory."
    echo "Expected format:"
    echo "  data/raw/simulation/"
    echo "  ├── scene_001/"
    echo "  │   ├── metadata.jsonl"
    echo "  │   └── images/"
    echo "  └── ..."
    exit 1
fi

# 2. 创建输出目录
mkdir -p $OUTPUT_DIR/train/images
mkdir -p $OUTPUT_DIR/train/semantic
mkdir -p $OUTPUT_DIR/val/images
mkdir -p $OUTPUT_DIR/val/semantic
mkdir -p $OUTPUT_DIR/test/images
mkdir -p $OUTPUT_DIR/test/semantic

# 3. 划分训练/验证/测试集 (80/10/10)
echo "Splitting data into train/val/test..."

# (此处调用 Python 脚本实现, 或使用已有仿真管线)
python3 -c "
import os, json, random, shutil

data_dir = '$DATA_DIR'
output_dir = '$OUTPUT_DIR'
random.seed(42)

sequences = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
random.shuffle(sequences)

n = len(sequences)
train_idx = int(n * 0.8)
val_idx = int(n * 0.9)

for split, indices in [('train', range(train_idx)), ('val', range(train_idx, val_idx)), ('test', range(val_idx, n))]:
    split_dir = os.path.join(output_dir, split)
    meta_file = os.path.join(split_dir, 'metadata.jsonl')
    
    with open(meta_file, 'w') as f_out:
        for i in indices:
            seq = sequences[i]
            seq_dir = os.path.join(data_dir, seq)
            meta_path = os.path.join(seq_dir, 'metadata.jsonl')
            
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f_in:
                    for line in f_in:
                        f_out.write(line)

print(f'Train: {train_idx} sequences')
print(f'Val: {val_idx - train_idx} sequences')
print(f'Test: {n - val_idx} sequences')
"

echo "Done. Output in $OUTPUT_DIR"

# 4. 显示统计
echo ""
echo "=== Dataset Statistics ==="
python3 -c "
import json

for split in ['train', 'val', 'test']:
    path = '$OUTPUT_DIR/' + split + '/metadata.jsonl'
    if os.path.exists(path):
        frames = 0
        occ_frames = 0
        with open(path) as f:
            for line in f:
                entry = json.loads(line.strip())
                frames += 1
                if entry.get('occlusion', {}).get('active', False):
                    occ_frames += 1
        print(f'{split}: {frames} frames, {occ_frames} occlusion ({occ_frames/frames*100:.1f}%)')
"
