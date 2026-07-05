#!/usr/bin/env python3
"""CASPER 三阶段自动顺序启动器

启动后会:
1. 监视 Phase 1 训练进程, 实时导出曲线/CSV
2. Phase 1 完成后自动启动 Phase 2
3. Phase 2 完成后自动启动 Phase 3
4. 全程保存训练过程数据到各阶段 experiments/phase*/<timestamp>/monitor

用法:
    python scripts/launch_all_phases.py --phase1-dir experiments/phase1 --watch-interval 300
"""

import os
import sys
import time
import json
import subprocess
import argparse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def find_latest_best(phase_dir: str) -> str:
    """在 experiments/phaseX 下找到最新的 best.pt"""
    candidates = []
    if not os.path.exists(phase_dir):
        return None
    for ts_dir in os.listdir(phase_dir):
        best_path = os.path.join(phase_dir, ts_dir, 'checkpoints', 'best.pt')
        if os.path.exists(best_path):
            candidates.append((os.path.getmtime(best_path), best_path, ts_dir))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def is_process_running(pid: int) -> bool:
    """检查进程是否仍在运行"""
    try:
        os.kill(pid, 0)
    except (OSError, TypeError):
        return False
    return True


def start_monitor(exp_dir: str, watch: bool = True, interval: int = 300) -> subprocess.Popen:
    """启动 monitor_training.py 作为后台进程"""
    monitor_script = os.path.join(os.path.dirname(__file__), 'monitor_training.py')
    cmd = [
        sys.executable, monitor_script,
        '--exp-dir', exp_dir,
        '--interval', str(interval),
    ]
    if watch:
        cmd.append('--watch')
    # 使用新进程组, 避免继承父进程控制台
    return subprocess.Popen(
        cmd,
        stdout=open(os.path.join(exp_dir, 'monitor', 'monitor.log'), 'a', encoding='utf-8'),
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )


def run_phase2(phase1_best: str, config: str = 'configs/phase2_memory_causal.yaml') -> subprocess.Popen:
    """启动 Phase 2 训练"""
    cmd = [
        sys.executable, 'scripts/run_phase2.py',
        '--config', config,
        '--device', 'cuda',
        '--exp-dir', 'experiments/phase2',
        '--pretrained-mise', phase1_best,
    ]
    print(f'[{now()}] 启动 Phase 2: {" ".join(cmd)}')
    return subprocess.Popen(
        cmd,
        stdout=open('experiments/phase2_phase2_launch.log', 'a', encoding='utf-8'),
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        cwd=os.path.dirname(os.path.dirname(__file__)),
    )


def run_phase3(phase2_best: str, config: str = 'configs/phase3_end2end.yaml') -> subprocess.Popen:
    """启动 Phase 3 训练"""
    # 更新配置中的预训练路径为实际 best.pt
    import yaml
    cfg_path = config
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['pretrained']['mise'] = find_latest_best('experiments/phase1')
    cfg['pretrained']['osmb'] = phase2_best
    cfg['pretrained']['tg_causal'] = phase2_best
    runtime_cfg = os.path.join('experiments', 'phase3_runtime_config.yaml')
    os.makedirs('experiments', exist_ok=True)
    with open(runtime_cfg, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    cmd = [
        sys.executable, 'scripts/run_phase3.py',
        '--config', runtime_cfg,
        '--device', 'cuda',
        '--exp-dir', 'experiments/phase3',
    ]
    print(f'[{now()}] 启动 Phase 3: {" ".join(cmd)}')
    return subprocess.Popen(
        cmd,
        stdout=open('experiments/phase3_phase3_launch.log', 'a', encoding='utf-8'),
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        cwd=os.path.dirname(os.path.dirname(__file__)),
    )


def now() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def main(args):
    phase1_dir = args.phase1_dir
    phase1_monitor = None
    phase1_pid = args.phase1_pid

    # 找到当前 Phase 1 实验目录
    if not phase1_pid and phase1_dir:
        # 尝试从运行中的 Python 进程推断 PID
        pass

    # 启动 Phase 1 监控
    latest_phase1 = find_latest_best(phase1_dir)
    if latest_phase1:
        exp_dir = os.path.dirname(os.path.dirname(latest_phase1))
        print(f'[{now()}] Phase 1 实验目录: {exp_dir}')
        print(f'[{now()}] 启动 Phase 1 监控')
        phase1_monitor = start_monitor(exp_dir, watch=True, interval=args.watch_interval)
    else:
        print(f'[{now()}] 警告: 未找到 Phase 1 检查点, 仅启动等待循环')

    # 等待 Phase 1 完成
    print(f'[{now()}] 等待 Phase 1 完成...')
    while True:
        if phase1_pid and not is_process_running(phase1_pid):
            print(f'[{now()}] Phase 1 进程 {phase1_pid} 已结束')
            break
        # 如果没有 PID, 通过检查是否有新的 epoch 日志判断; 更简单: 等用户/进程结束通知
        # 这里使用保守策略: 当 Phase 1 进程不再运行时退出
        if not phase1_pid:
            # 尝试通过日志是否出现 "Training completed" 判断
            log_path = os.path.join(exp_dir, 'logs', 'casper.log') if latest_phase1 else None
            if log_path and os.path.exists(log_path):
                with open(log_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                if 'Training completed' in content:
                    print(f'[{now()}] Phase 1 日志显示训练完成')
                    break
        time.sleep(args.watch_interval)

    # 收尾 Phase 1 监控
    if phase1_monitor:
        phase1_monitor.terminate()
        try:
            phase1_monitor.wait(timeout=10)
        except subprocess.TimeoutExpired:
            phase1_monitor.kill()

    # 启动 Phase 2
    phase1_best = find_latest_best(phase1_dir)
    if not phase1_best:
        raise RuntimeError('Phase 1 完成后仍未找到 best.pt')
    print(f'[{now()}] Phase 1 best: {phase1_best}')
    phase2_proc = run_phase2(phase1_best)

    # 监控 Phase 2
    phase2_exp = None
    while phase2_proc.poll() is None:
        latest_phase2 = find_latest_best('experiments/phase2')
        if latest_phase2:
            phase2_exp = os.path.dirname(os.path.dirname(latest_phase2))
            if phase2_exp:
                break
        time.sleep(args.watch_interval)
    if phase2_exp and not os.path.exists(os.path.join(phase2_exp, 'monitor', 'monitor.log')):
        phase2_monitor = start_monitor(phase2_exp, watch=True, interval=args.watch_interval)
    else:
        phase2_monitor = None

    # 等待 Phase 2 完成
    print(f'[{now()}] 等待 Phase 2 完成...')
    phase2_proc.wait()
    if phase2_monitor:
        phase2_monitor.terminate()
        try:
            phase2_monitor.wait(timeout=10)
        except subprocess.TimeoutExpired:
            phase2_monitor.kill()

    # 启动 Phase 3
    phase2_best = find_latest_best('experiments/phase2')
    if not phase2_best:
        raise RuntimeError('Phase 2 完成后仍未找到 best.pt')
    print(f'[{now()}] Phase 2 best: {phase2_best}')
    phase3_proc = run_phase3(phase2_best)

    # 监控 Phase 3
    phase3_exp = None
    while phase3_proc.poll() is None:
        latest_phase3 = find_latest_best('experiments/phase3')
        if latest_phase3:
            phase3_exp = os.path.dirname(os.path.dirname(latest_phase3))
            if phase3_exp:
                break
        time.sleep(args.watch_interval)
    if phase3_exp:
        phase3_monitor = start_monitor(phase3_exp, watch=True, interval=args.watch_interval)
    else:
        phase3_monitor = None

    print(f'[{now()}] 等待 Phase 3 完成...')
    phase3_proc.wait()
    if phase3_monitor:
        phase3_monitor.terminate()
        try:
            phase3_monitor.wait(timeout=10)
        except subprocess.TimeoutExpired:
            phase3_monitor.kill()

    print(f'[{now()}] 三阶段训练全部完成')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CASPER 三阶段自动顺序启动器')
    parser.add_argument('--phase1-dir', default='experiments/phase1', help='Phase 1 实验根目录')
    parser.add_argument('--phase1-pid', type=int, default=None, help='Phase 1 进程 PID (如果已知)')
    parser.add_argument('--watch-interval', type=int, default=300, help='监控轮询间隔(秒)')
    args = parser.parse_args()
    main(args)
