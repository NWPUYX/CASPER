# CASPER: Causal Anti-interference Structured Perception and Event Reasoning

## 极端干扰态势下红外成像制导抗遮挡语义认知模型

### 概述

CASPER 是一套面向红外空空导弹极端干扰全遮挡场景的认知抗干扰模型。
将多模态语义认知引入红外抗干扰领域, 通过结构化语义表征、正交记忆池、
时序因果推理和物理先验引导预测, 实现全遮挡条件下的目标状态维持与预测。

### 核心创新

| 编号 | 创新点 | 模块 |
|------|--------|------|
| N1 | ISI-Binding Slot Attention (跨实体交叉注意力) | MISE |
| N2 | STGL (物理约束图状态转移层) | TG-Causal |
| N3 | PCRF (物理先验引导残差偏移场) | Predictor |
| N4 | 图谱感知维度级门控 | OSMB |

### 项目结构

```
CASPER/
├── configs/        # 实验配置文件 (YAML)
├── data/           # 数据目录
├── src/
│   ├── data/       # 数据加载与预处理
│   ├── models/     # 模型定义 (4个子模块 + 全链路)
│   ├── losses/     # 损失函数
│   ├── trainers/   # 三阶段训练器
│   └── utils/      # 通用工具
├── scripts/        # 运行入口
├── tests/          # 测试
└── experiments/    # 实验结果
```

### 三阶段训练

```bash
# Phase 1: MISE 语义编码器预训练
python scripts/run_phase1.py --config configs/phase1_mise.yaml

# Phase 2: OSMB + TG-Causal 联合训练  
python scripts/run_phase2.py --config configs/phase2_memory_causal.yaml --pretrained-mise experiments/phase1/checkpoints/best.pt

# Phase 3: 端到端微调
python scripts/run_phase3.py --config configs/phase3_end2end.yaml
```

### 依赖

- Python >= 3.8
- PyTorch >= 2.0.0
- torchvision, numpy, opencv-python, pyyaml, tqdm, tensorboard, scipy, matplotlib, einops

### 引用

```bibtex
@software{casper2026,
  title = {CASPER: Causal Anti-interference Structured Perception and Event Reasoning},
  author = {Yang, Xi},
  year = {2026},
}
```
