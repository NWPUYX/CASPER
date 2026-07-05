"""准备 CASPER 训练数据

将 SimuDataset_dst (LabelMe JSON + 16-bit PNG) 转换为 CASPER 期望的
metadata.jsonl + images/ + semantic/ 目录结构，并划分 train/val/test。
同时从标注生成能量/时序/拓扑语义真值图。
"""

import os
import sys
import json
import argparse
import random
import shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare CASPER dataset from SimuDataset_dst')
    parser.add_argument('--src', type=str, default=r'D:\yx\SimuDataset_dst',
                        help='Source dataset directory with img/ and json/')
    parser.add_argument('--dst', type=str, default=r'D:\yx\codex-workspace\CASPER\data\processed',
                        help='Output processed data directory')
    parser.add_argument('--split-seed', type=int, default=42)
    return parser.parse_args()


def scene_from_id(fid: int) -> str:
    """从文件名解析场景前缀。文件名前几位表示场景，后 5 位表示帧号。"""
    s = str(fid)
    if len(s) > 5:
        return s[:-5]
    return '0'


def sub_scenes(frames):
    """按帧号间隙 >100 划分子序列（一个场景内可能包含多个独立片段）。"""
    frames = sorted(frames)
    if not frames:
        return []
    subs = [[frames[0]]]
    for f in frames[1:]:
        if f - subs[-1][-1] <= 100:
            subs[-1].append(f)
        else:
            subs.append([f])
    return subs


def parse_labelme(json_path: str):
    """解析 LabelMe JSON，返回标注字典。"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    target = {'visible': False, 'bbox': None, 'velocity': None, 'class_id': 1}
    decoys = []
    occlusion = {'active': False, 'source_id': None, 'ratio': 0.0, 'occlusion_type': 'full'}

    target_points = []
    decoy_points_by_id = defaultdict(list)
    bbox_pts = None

    for sh in data.get('shapes', []):
        label = sh.get('label')
        gid = sh.get('group_id')
        pts = sh.get('points', [])
        if not pts:
            continue
        if sh.get('shape_type') == 'rectangle' and label == 'bbox':
            bbox_pts = pts
        elif sh.get('shape_type') == 'point':
            if gid == 1:
                target_points.append(pts[0])
            elif gid == 2:
                try:
                    did = int(label)
                except ValueError:
                    did = -1
                decoy_points_by_id[did].append(pts[0])

    # 目标位置：group_id=1 点的中位数，或 bbox 中心
    if target_points:
        xs = [p[0] for p in target_points]
        ys = [p[1] for p in target_points]
        cx, cy = float(np.median(xs)), float(np.median(ys))
        target['visible'] = True
        if bbox_pts:
            xs_b = [p[0] for p in bbox_pts]
            ys_b = [p[1] for p in bbox_pts]
            x1, x2 = min(xs_b), max(xs_b)
            y1, y2 = min(ys_b), max(ys_b)
            target['bbox'] = [x1, y1, x2, y2]
            # 用 bbox 尺寸估算速度（未知时设为 0）
            target['velocity'] = [0.0, 0.0]
            # 遮挡判断：目标点与 bbox 面积的比值较小视为部分遮挡
            bbox_area = max((x2 - x1) * (y2 - y1), 1e-6)
            # 简单启发：只要有 group_id=1 点即认为可见；无 group_id=1 点但 bbox 存在则视为遮挡
            occlusion['active'] = False
        else:
            target['bbox'] = [cx - 5, cy - 5, cx + 5, cy + 5]
            target['velocity'] = [0.0, 0.0]
    elif bbox_pts:
        # 只有 bbox 无目标点 -> 视为遮挡中
        xs_b = [p[0] for p in bbox_pts]
        ys_b = [p[1] for p in bbox_pts]
        x1, x2 = min(xs_b), max(xs_b)
        y1, y2 = min(ys_b), max(ys_b)
        target['bbox'] = [x1, y1, x2, y2]
        target['visible'] = False
        occlusion['active'] = True
        occlusion['occlusion_type'] = 'full'

    # 干扰源：group_id=2 的点，按 label 分组
    for did, pts in decoy_points_by_id.items():
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        # 用点分布估计 bbox
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        decoys.append({
            'id': int(did),
            'bbox': [x1, y1, x2, y2],
            'center': [cx, cy],
            'type': 'point_cluster',
            'lifetime_stage': 1,
        })

    # 遮挡源：当目标不可见且有干扰源时，取最近的干扰源
    if not target['visible'] and decoys:
        occlusion['active'] = True
        occlusion['source_id'] = decoys[0]['id']
        occlusion['ratio'] = 0.85
        occlusion['occlusion_type'] = 'full'

    # 跟踪指令：默认“简单跟踪”，遮挡时标记“干扰态”
    tracking_cmd = '干扰态' if occlusion['active'] else '简单跟踪'

    return {
        'target': target,
        'decoys': decoys,
        'occlusion': occlusion,
        'tracking_cmd': tracking_cmd,
    }


def generate_semantic_maps(entry, image_array, img_h, img_w, out_dir, frame_id):
    """从标注生成能量/时序/拓扑语义真值图并保存。"""
    # 目标尺寸：H/4 x W/4 (64x64 for 256x256 input)
    h, w = img_h // 4, img_w // 4

    energy = np.zeros((h, w), dtype=np.uint8)
    temporal = np.zeros((h, w), dtype=np.uint8)

    # 缩放坐标到语义图尺寸
    def scale_point(pt):
        return int(pt[0] * w / img_w), int(pt[1] * h / img_h)

    # 1) 能量语义：0=背景，1=正常辐射目标，2=高亮干扰热点，3=过渡区域
    # 使用图像亮度辅助判断：对 16-bit 归一化后的图像计算局部均值
    img_small = np.array(Image.fromarray((image_array * 65535).astype(np.uint16)).resize((w, h), Image.BILINEAR))
    img_small = img_small.astype(np.float32) / 65535.0

    # 基于亮度阈值粗略分类（模拟真值）
    # 这里主要依赖标注位置；背景为 0
    # 目标区域设为 1
    if entry['target']['bbox'] is not None:
        x1, y1, x2, y2 = entry['target']['bbox']
        sx1, sy1 = scale_point((x1, y1))
        sx2, sy2 = scale_point((x2, y2))
        energy[sy1:sy2, sx1:sx2] = 1

    # 干扰源区域设为 2
    for d in entry['decoys']:
        x1, y1, x2, y2 = d['bbox']
        sx1, sy1 = scale_point((x1, y1))
        sx2, sy2 = scale_point((x2, y2))
        energy[sy1:sy2, sx1:sx2] = 2

    # 高亮区域（亮度 > 0.7 且未被标记）设为 3
    high_region = (img_small > 0.7) & (energy == 0)
    energy[high_region] = 3

    # 2) 时序语义：0=静态背景，1=爆燃（首次出现高亮），2=扩散，3=湮灭，4=持续目标
    # 由于单帧无法推断生命周期，采用简化规则：
    # 目标区域=4，干扰区域=2（扩散），高亮但无标注=1，其余=0
    if entry['target']['bbox'] is not None and entry['target']['visible']:
        x1, y1, x2, y2 = entry['target']['bbox']
        sx1, sy1 = scale_point((x1, y1))
        sx2, sy2 = scale_point((x2, y2))
        temporal[sy1:sy2, sx1:sx2] = 4
    for d in entry['decoys']:
        x1, y1, x2, y2 = d['bbox']
        sx1, sy1 = scale_point((x1, y1))
        sx2, sy2 = scale_point((x2, y2))
        temporal[sy1:sy2, sx1:sx2] = 2
    temporal[(img_small > 0.7) & (temporal == 0)] = 1

    # 3) 拓扑语义：每个 slot 的类别，基于目标/干扰/背景
    # 暂时只给目标节点一个标量；后续在 dataloader 中扩展
    topology = []
    if entry['target']['bbox'] is not None:
        topology.append(3 if entry['occlusion']['active'] else 1)  # 目标：分离/遮挡
    for d in entry['decoys']:
        topology.append(2)  # 干扰：包围/扩散
    # pad to 8 slots
    while len(topology) < 8:
        topology.append(0)
    topology = topology[:8]

    # 保存语义图
    energy_path = os.path.join(out_dir, 'semantic', f'{frame_id}_energy.png')
    temporal_path = os.path.join(out_dir, 'semantic', f'{frame_id}_temporal.png')
    Image.fromarray(energy).save(energy_path)
    Image.fromarray(temporal).save(temporal_path)

    return energy_path, temporal_path, topology


def main():
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)
    img_dir = src / 'img'
    json_dir = src / 'json'

    if not img_dir.exists() or not json_dir.exists():
        print(f'Error: {src} must contain img/ and json/')
        sys.exit(1)

    # 发现所有 json
    json_files = sorted(json_dir.glob('*.json'))
    print(f'Found {len(json_files)} annotation files')

    # 按场景/子序列分组
    scenes = defaultdict(list)
    for jp in json_files:
        fid = int(jp.stem)
        scenes[scene_from_id(fid)].append(fid)

    all_subs = []
    for scene_id, frames in scenes.items():
        all_subs.extend([[f'{scene_id}_{f:06d}' for f in sub] for sub in sub_scenes(frames)])
    # subs are list of string frame keys like "1_100178"
    print(f'Grouped into {len(all_subs)} sub-scenes')

    # 划分 80/10/10
    random.seed(args.split_seed)
    indices = list(range(len(all_subs)))
    random.shuffle(indices)
    n = len(indices)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    train_subs = [all_subs[i] for i in indices[:train_end]]
    val_subs = [all_subs[i] for i in indices[train_end:val_end]]
    test_subs = [all_subs[i] for i in indices[val_end:]]
    print(f'Train sub-scenes: {len(train_subs)}, val: {len(val_subs)}, test: {len(test_subs)}')

    def process_split(split_name, subs):
        split_dir = dst / split_name
        (split_dir / 'images').mkdir(parents=True, exist_ok=True)
        (split_dir / 'semantic').mkdir(parents=True, exist_ok=True)
        meta_path = split_dir / 'metadata.jsonl'

        occ_count = 0
        with open(meta_path, 'w', encoding='utf-8') as mf:
            for sub_idx, sub in enumerate(subs):
                seq_id = f'{split_name}_sub{sub_idx:04d}'
                for frame_key in sub:
                    scene_id, fid = frame_key.split('_')
                    fid = int(fid)
                    json_path = json_dir / f'{fid}.json'
                    src_img = img_dir / f'{fid}.png'
                    if not src_img.exists():
                        print(f'Warning: image missing {src_img}')
                        continue

                    # 解析标注
                    anno = parse_labelme(str(json_path))

                    # 复制图像到 images/
                    dst_img = split_dir / 'images' / f'{fid}.png'
                    if not dst_img.exists():
                        shutil.copy2(str(src_img), str(dst_img))

                    # 加载图像以生成语义图
                    img = Image.open(str(src_img))
                    arr = np.array(img)
                    if arr.dtype != np.uint16:
                        arr = arr.astype(np.uint16)
                    img_h, img_w = arr.shape
                    arr_norm = arr.astype(np.float32) / 65535.0

                    epath, tpath, topo = generate_semantic_maps(
                        anno, arr_norm, img_h, img_w, str(split_dir), fid)

                    # 时间戳：用帧号近似
                    timestamp = float(fid)

                    entry = {
                        'sequence_id': seq_id,
                        'frame_id': fid,
                        'image_path': f'images/{fid}.png',
                        'timestamp': timestamp,
                        'target': anno['target'],
                        'decoys': anno['decoys'],
                        'occlusion': anno['occlusion'],
                        'semantic': {
                            'energy_path': f'semantic/{fid}_energy.png',
                            'temporal_path': f'semantic/{fid}_temporal.png',
                            'topology': topo,
                        },
                        'tracking_cmd': anno['tracking_cmd'],
                    }
                    mf.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    if entry['occlusion']['active']:
                        occ_count += 1

        print(f'{split_name}: {sum(len(s) for s in subs)} frames, {occ_count} occlusions ({100*occ_count/max(sum(len(s) for s in subs),1):.1f}%)')

    process_split('train', train_subs)
    process_split('val', val_subs)
    process_split('test', test_subs)

    print(f'\nDataset prepared at {dst}')


if __name__ == '__main__':
    main()
