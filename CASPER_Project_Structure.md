# CASPER 代码工程文件结构规划

## 顶层结构

```
CASPER/
├── README.md                          # 项目说明、运行方式、引用信息
├── setup.py                           # 包安装配置 (pip install -e .)
├── requirements.txt                   # 依赖清单 (torch, torchvision, etc.)
├── Makefile                           # 常用命令: make data, make train_phase1, ...
│
├── configs/                           # 实验配置文件 (hydra/yaml)
│   ├── default.yaml                   # 全局默认配置
│   ├── data/                          # 数据配置
│   │   ├── simulation.yaml
│   │   └── real.yaml
│   ├── model/                         # 模型架构配置
│   │   ├── mise.yaml                  # MISE 结构参数
│   │   ├── osmb.yaml                  # OSMB 结构参数
│   │   ├── tg_causal.yaml             # TG-Causal 结构参数
│   │   └── predictor.yaml             # Event Predictor 结构参数
│   ├── phase1_mise.yaml               # Phase 1 训练配置
│   ├── phase2_memory_causal.yaml      # Phase 2 训练配置
│   └── phase3_end2end.yaml            # Phase 3 训练配置
│
├── data/                              # 数据目录 (运行时生成/挂载)
│   ├── raw/                           # 原始仿真/实测数据 (只读)
│   │   ├── simulation/                # 仿真数据
│   │   │   ├── scene_001/
│   │   │   ├── scene_002/
│   │   │   └── ...
│   │   └── real/                      # 实测数据 (如有)
│   │       └── flight_001/
│   ├── processed/                     # 预处理后的数据
│   │   ├── train/                     # 训练集 (jsonl索引 + png图像)
│   │   ├── val/                       # 验证集
│   │   └── test/                      # 测试集
│   └── metadata/                      # 数据集元信息
│       ├── class_mapping.json         # 语义类别映射表
│       └── stats.json                 # 数据统计 (均值、方差等)
│
├── src/                               # 核心源码
│   ├── __init__.py
│   │
│   ├── data/                          # 数据加载与预处理
│   │   ├── __init__.py
│   │   ├── dataset.py                 # PyTorch Dataset 定义
│   │   ├── dataloader.py              # DataLoader 工厂函数
│   │   ├── transforms.py              # 数据增强 (红外图像特有)
│   │   ├── collate.py                 # 批次 collate 函数 (变长图)
│   │   ├── simulation_pipeline.py     # 仿真数据生成接口
│   │   ├── visualization.py           # 数据可视化 (debug用)
│   │   └── formats.py                 # @dataclass 数据格式定义
│   │       ├── FrameData              # 单帧数据
│   │       ├── SequenceData           # 序列数据 (batch)
│   │       ├── SceneGraph             # 图结构
│   │       └── GroundTruth            # 真值标签
│   │
│   ├── models/                        # 模型定义 (四个模块 + 完整模型)
│   │   ├── __init__.py
│   │   ├── mise/                      # Module 1: 多粒度干扰语义编码器
│   │   │   ├── __init__.py
│   │   │   ├── backbone.py            # 共享视觉骨干 (EfficientNet-Lite0)
│   │   │   ├── semantic_heads.py      # 三路并行语义头
│   │   │   ├── slot_attention.py      # ISI-Binding Slot Attention  ★N1
│   │   │   ├── graph_constructor.py   # Graph Constructor
│   │   │   ├── tssm.py                # 跟踪状态任务向量调制器
│   │   │   └── mise.py                # MISE 串联模块 (组装以上)
│   │   │
│   │   ├── osmb/                      # Module 2-1: 正交场景记忆库
│   │   │   ├── __init__.py
│   │   │   ├── scene_memory.py        # 记忆数据结构
│   │   │   ├── occ_gate.py            # 图谱感知置信度门控  ★N4
│   │   │   ├── memory_rw.py           # 读写操作
│   │   │   └── osmb.py                # OSMB 串联模块
│   │   │
│   │   ├── tg_causal/                 # Module 2-2: 时序图因果推理器
│   │   │   ├── __init__.py
│   │   │   ├── tgat_backbone.py       # TGAT 时序图骨干
│   │   │   ├── stgl.py                # 物理约束转移层  ★N2
│   │   │   ├── occlusion_head.py      # 遮挡源预测头
│   │   │   ├── gmm_head.py            # GMM 态势转移预测头
│   │   │   ├── semantic_compat.py     # 语义相容性检查
│   │   │   └── tg_causal.py           # TG-Causal 串联模块
│   │   │
│   │   ├── predictor/                 # Module 2-3: 事件驱动出视预测器
│   │   │   ├── __init__.py
│   │   │   ├── physics_prior.py       # 物理先验项生成器
│   │   │   ├── pcrf_unet.py           # PCRF 残差偏移场 UNet  ★N3
│   │   │   ├── heatmap_fusion.py      # 条件热力图融合
│   │   │   └── predictor.py           # 预测器串联模块
│   │   │
│   │   └── casper.py                  # ★ 完整 CASPER 模型组装
│   │       (将四个子模块串成全链路,
│   │        处理帧间状态传递,
│   │        定义 forward 接口)
│   │
│   ├── losses/                        # 损失函数
│   │   ├── __init__.py
│   │   ├── semantic_loss.py           # L1: 三路语义 CE + slot 一致性
│   │   ├── causal_loss.py             # L2: 遮挡源 CE + GMM NLL + 对比
│   │   ├── memory_loss.py             # L2: 记忆污染约束
│   │   └── rcl_loss.py                # L3: Re-entry Consistency Loss
│   │
│   ├── trainers/                      # 训练流程
│   │   ├── __init__.py
│   │   ├── base_trainer.py            # 训练器基类 (logger, checkpoint, eval)
│   │   ├── phase1_mise_trainer.py     # Phase 1 训练
│   │   ├── phase2_causal_trainer.py   # Phase 2 训练
│   │   └── phase3_end2end_trainer.py  # Phase 3 训练
│   │
│   ├── evaluators/                    # 评估流程
│   │   ├── __init__.py
│   │   ├── metrics.py                 # mIoU, Acc, NLL, MSE 等指标计算
│   │   └── baseline_evaluator.py      # 对比基线评估
│   │
│   └── utils/                         # 通用工具
│       ├── __init__.py
│       ├── geometry.py                # 坐标变换、匈牙利匹配
│       ├── time_encoding.py           # 时间编码 (傅里叶特征)
│       ├── visualization.py           # 热力图、图谱、语义图可视化
│       ├── checkpoint.py              # 模型保存/加载
│       ├── logger.py                  # 日志记录 (tensorboard/wandb)
│       ├── profiler.py                # 性能分析工具
│       └── config.py                  # 配置加载 (yaml -> dict)
│
├── scripts/                           # 运行脚本
│   ├── prepare_data.sh                # 数据预处理脚本
│   ├── run_phase1.sh                  # Phase 1 训练入口
│   ├── run_phase2.sh                  # Phase 2 训练入口
│   ├── run_phase3.sh                  # Phase 3 训练入口
│   ├── run_eval.sh                    # 评估入口
│   └── run_ablation.sh               # 消融实验入口
│
├── experiments/                       # 实验记录 (自动生成)
│   ├── phase1/
│   │   ├── 001_baseline/
│   │   │   ├── config.yaml
│   │   │   ├── checkpoint_best.pt
│   │   │   ├── log.txt
│   │   │   └── metrics.json
│   │   └── ...
│   ├── phase2/
│   └── phase3/
│
└── tests/                             # 单元测试/集成测试
    ├── __init__.py
    ├── test_mise.py
    │   ├── test_backbone.py
    │   ├── test_semantic_heads.py
    │   ├── test_slot_attention.py
    │   └── test_graph_constructor.py
    ├── test_osmb.py
    │   ├── test_memory_rw.py
    │   └── test_occ_gate.py
    ├── test_tg_causal.py
    │   ├── test_stgl.py
    │   ├── test_occlusion_head.py
    │   └── test_gmm_head.py
    ├── test_predictor.py
    ├── test_losses.py
    ├── test_full_pipeline.py           # 全链路端到端测试
    └── test_data_pipeline.py           # 数据管线测试
```

## 模块依赖图 (文件级别)

```
                            ┌──────────────┐
                            │ configs/*.yaml│
                            └──────┬───────┘
                                   │ 读取配置
                                   ▼
                      ┌──────────────────────┐
                      │   src/utils/config.py │
                      └──────────────────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         │                         │                         │
         ▼                         ▼                         ▼
┌──────────────────┐   ┌──────────────────────┐   ┌──────────────────┐
│ src/data/         │   │ src/models/casper.py │   │ src/trainers/    │
│  dataset.py       │──▶│   (组装全部子模块)     │──▶│  phase*_trainer  │
│  transforms.py    │   │                      │   │  .py            │
│  collate.py       │   └──┬───┬───┬───┬───┬──┘   └───────┬──────────┘
└──────────────────┘      │   │   │   │   │              │
                          │   │   │   │   │              │
         ┌────────────────┘   │   │   │   └──────────────┐
         │                    │   │   │                   │
         ▼                    ▼   ▼   ▼                   ▼
┌────────────────┐   ┌──────────────────────┐   ┌──────────────┐
│ src/losses/    │   │ src/models/          │   │ src/utils/   │
│  *.py          │   │  mise/ osmb/ tg_causal/│  │  *.py        │
└────────────────┘   │  predictor/           │   └──────────────┘
                     └──────────────────────┘
```

## 关键接口定义

### 数据管线接口

```
FrameData → transforms → collate → SequenceData → MISE → ... → loss
```

- `FrameData`: 单帧标注, 包含图像路径、真值框、语义图、遮挡状态
- `SequenceData`: 批序列, 形状 `[B, T, ...]`, 自动 padding 和 mask

### 模型 forward 接口

```python
class CASPER(nn.Module):
    # 输入: 帧序列 + 跟踪指令 + 可选真值
    # 输出: 预测结果 + 损失 (训练时) 或 热力图 (推理时)
    
    def forward(
        self, 
        frames: Tensor[B,T,1,H,W],        # 红外图像序列
        tracking_cmds: List[str],          # 跟踪指令序列
        gt: Optional[SequenceData] = None, # 真值 (训练时)
        prev_memory: Optional[SceneMemory] = None,  # 上一帧记忆状态
        return_sequence: bool = False,     # 是否返回全序列输出
    ) -> Union[CASPEROutput, Tuple[CASPEROutput, LossDict]]:
        ...
```

### 三阶段训练入口

```
phase 1:  python scripts/run_phase1.py    --config configs/phase1_mise.yaml
phase 2:  python scripts/run_phase2.py    --config configs/phase2_memory_causal.yaml --resume run/phase1/xxx
phase 3:  python scripts/run_phase3.py    --config configs/phase3_end2end.yaml --resume run/phase2/xxx
```

## 后续代码实现的书写顺序

按依赖关系排序:

1. **utils/** — 通用工具 (geometry, time_encoding, config, visualization 等)
2. **data/formats.py** + **dataset.py** — 数据格式定义 (前置基础)
3. **models/mise/** — MISE 模块 (无其他模型依赖, 可独立测试)
4. **losses/semantic_loss.py** — Phase 1 损失
5. **models/osmb/** — OSMB 模块 (依赖 MISE 输出格式)
6. **models/tg_causal/** — TG-Causal 模块 (依赖 MISE + OSMB)
7. **models/predictor/** — Predictor 模块 (依赖 OSMB + TG-Causal)
8. **models/casper.py** — 全模型组装
9. **losses/causal_loss.py + rcl_loss.py** — Phase 2/3 损失
10. **trainers/** + **scripts/** — 训练脚本和入口

---

