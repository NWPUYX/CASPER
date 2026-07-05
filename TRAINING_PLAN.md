
# CASPER 模型训练实施计划

## 一、训练环境配置

### 1.1 目标
建立可运行 CASPER 代码的 Python + PyTorch + CUDA 环境，确保依赖安装完整、测试可收集、代码可导入。

### 1.2 动作清单
1. 安装 Python 3.10/3.11。
2. 安装 PyTorch 2.x（匹配本地 CUDA 版本）。
3. 安装项目依赖：
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
4. 安装开发与测试工具：
   ```bash
   pip install pytest pytest-cov tensorboard
   ```
5. 环境验证：
   ```bash
   python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
   python -c "import casper; from src.models.casper import CASPER; print('import ok')"
   python -m pytest tests/ -v --collect-only
   ```

### 1.3 验收标准
- `python` 与 `pytest` 命令可用。
- PyTorch 能识别 GPU（若使用 GPU 训练）。
- `pytest --collect-only` 无导入错误，测试用例全部被发现。

---

## 二、代码完善与静态验证

### 2.1 目标
修复当前代码中未实现、接口不一致或实现与设计文档不符的问题，使所有单元测试通过，模块间接口对齐。

### 2.2 动作清单
1. **运行完整测试，收集失败项**
   ```bash
   python -m pytest tests/ -v --tb=short
   ```
2. **按失败项定位修复**
   - `src/models/mise/mise.py`：核对 EfficientNet-Lite0 backbone、三路语义头、ISI-Binding Slot Attention、Graph Constructor。
   - `src/models/osmb/osmb.py`：核对 SceneMemory、GraphAwareOccGate、memory read/write。
   - `src/models/tg_causal/tg_causal.py`：核对 TGAT、STGL、遮挡源预测头、GMM 头、语义相容性。
   - `src/models/predictor/predictor.py`：核对 PhysicsPriorGenerator、PCRF-UNet、HeatmapFusion 的输入输出维度。
   - `src/data/formats.py`：核对 `CASPEROutput`、`LossDict` 等字段一致性。
   - `src/trainers/phase*_trainer.py`：核对优化器、scheduler、loss 组合、断点续训。
3. **对齐技术设计文档**
   - 确认 ISI-Binding 中跨 slot 交叉注意力可开关。
   - 确认 OSMB 中 alpha_occ 从标量扩展到 d 维向量。
   - 确认 STGL 中 Gumbel 温度调度策略实现。
   - 确认 PCRF 中物理先验与残差偏移场在 log-space 融合。
4. **代码风格检查**（可选）
   ```bash
   python -m pytest tests/ -v
   ```

### 2.3 验收标准
- `pytest tests/ -v` 全部通过。
- `python scripts/run_phase1.py --config configs/phase1_mise.yaml` 能完成至少一个 batch 前向与反向。
- 关键模块前向输出维度与设计文档一致。

---

## 三、训练数据准备

### 3.1 目标
构建可用于三阶段训练的仿真数据集，并完成 train/val/test 划分；同时准备少量真实数据用于 Phase 3 弱监督微调。

### 3.2 动作清单
1. **仿真数据生成**
   - 优先对接项目已有的"红外空空导弹数字化抗干扰仿真平台"API。
   - 若无法立即对接，实现一个最小可训练仿真生成器，覆盖：
     - 10 个场景 × 2000 帧，512×640 单通道红外图。
     - 目标：bbox、velocity、visible。
     - 干扰源：id、bbox、type、lifetime_stage。
     - 遮挡：active、source_id、ratio、type。
     - 语义真值：energy_map（4 类）、temporal_map（5 类）、topology_map。
     - tracking_cmd：四种指令之一。
   - 输出结构：
     ```
     data/raw/simulation/
       scene_001/
         metadata.jsonl
         images/
         semantic/
     ```

2. **数据划分与预处理**
   - 改写 `scripts/prepare_data.sh` 为 Windows 可用版本（PowerShell 或 Python 脚本）。
   - 按场景划分：train 80% / val 10% / test 10%。
   - 输出到 `data/processed/{train,val,test}`：
     ```
     data/processed/train/
       metadata.jsonl
       images/
       semantic/
     ```

3. **数据统计**
   - 统计各 split 帧数、遮挡帧比例、重出现帧数量、tracking_cmd 分布。
   - 验证 Phase1 语义真值可用，Phase2/3 遮挡事件足够。

4. **真实数据准备（Phase 3）**
   - 收集/整理真实红外序列，标注目标可见时 bbox。
   - 放置于 `data/raw/real/`，格式与仿真一致但可缺少 semantic 字段。
   - Phase 3 配置中 `real_path` 指向该目录。

### 3.3 验收标准
- `python scripts/prepare_data.py data/raw/simulation data/processed` 成功运行。
- `IRSequenceDataset` 能正常加载 train/val/test。
- Phase 1 至少 5 万帧带语义真值；Phase 2 至少 2 万条含遮挡事件序列；Phase 3 真实数据占比 10%。

---

## 四、三阶段模型训练

### 4.1 Phase 1：MISE 预训练

| 项目 | 配置 |
|------|------|
| 目标 | 训练 MISE backbone + 三路语义头 + ISI-Binding Slot Attention |
| 数据 | `data/processed/train` 语义真值加载 |
| 配置 | `configs/phase1_mise.yaml` |
| 优化器 | AdamW，lr=3e-4，weight_decay=1e-4 |
| Batch size | 32 |
| 序列长度 | 32 |
| Epochs | 50–100 |
| Loss | `lambda_ce * (L_energy + L_temporal + L_topo) + lambda_slot * L_slot_consistency` |
| 验证指标 | 语义图 mIoU ≥ 0.85，slot 身份一致性 ≥ 95% |

**启动命令：**
```bash
python scripts/run_phase1.py \
  --config configs/phase1_mise.yaml \
  --exp-dir experiments/phase1
```

**验收标准：**
- 训练不 crash，loss 下降。
- val mIoU 达到或接近 0.85。
- 保存 `experiments/phase1/checkpoints/best.pt`。

---

### 4.2 Phase 2：OSMB + TG-Causal 联合训练

| 项目 | 配置 |
|------|------|
| 目标 | 训练场景记忆读写、时序因果推理、遮挡源识别与重入预测 |
| 数据 | `data/processed/train`，序列长度 64 |
| 配置 | `configs/phase2_memory_causal.yaml` |
| 优化器 | AdamW，lr=1e-4，余弦退火 |
| Batch size | 8–16 |
| Epochs | 30–50 |
| 冻结 | Phase 1 MISE backbone 不更新 |
| Loss | `lambda_occ*L_occ + lambda_gmm*L_gmm + lambda_comp*L_comp + lambda_mem*L_mem` |
| STGL 温度 | epoch 1–5: 0.1；5–20: 线性升至 1.0；20+: 1.0 |
| 验证指标 | 遮挡源 top-1 准确率 ≥ 80%，重入预测误差 ≤ 15 像素 |

**启动命令：**
```bash
python scripts/run_phase2.py \
  --config configs/phase2_memory_causal.yaml \
  --exp-dir experiments/phase2 \
  --pretrained-mise experiments/phase1/checkpoints/best.pt
```

**验收标准：**
- 能加载 Phase 1 权重。
- val 遮挡源识别 top-1 ≥ 80%。
- 保存 `experiments/phase2/checkpoints/best.pt`。

---

### 4.3 Phase 3：端到端联合微调

| 项目 | 配置 |
|------|------|
| 目标 | 加载 Phase 1+2 权重，加入真实数据做弱监督微调 |
| 数据 | 仿真 90% + 真实 10% |
| 配置 | `configs/phase3_end2end.yaml` |
| 优化器 | AdamW，lr=5e-5（backbone 1e-5） |
| Batch size | 16 |
| 序列长度 | 64 |
| Epochs | 30 |
| 冻结 | backbone 低层（前 60% 层） |
| Loss | Phase 2 loss + `lambda_rcl*L_RCL + lambda_phys*L_physics` |
| 验证指标 | 遮挡源 top-3 准确率 ≥ 85%，重入位置误差 ≤ 25 像素 |

**启动命令：**
```bash
python scripts/run_phase3.py \
  --config configs/phase3_end2end.yaml \
  --exp-dir experiments/phase3
```

**验收标准：**
- 完整端到端前向、反向正常。
- val 端到端遮挡恢复率 ≥ 70%。
- 保存最终模型。

---

## 五、验证、消融与优化

### 5.1 目标
对三项核心创新点（ISI-Binding、STGL、PCRF）进行消融实验，确认贡献；对训练效率和推理速度进行优化。

### 5.2 动作清单
1. **测试覆盖**
   - 每修复一个模块后补充针对性单测。
   - 三阶段训练前后分别跑 `pytest tests/`。

2. **消融实验**
   - 去掉 ISI-Binding 交叉注意力，对比遮挡下 slot 身份保持能力。
   - 将 STGL 替换为普通 TGAT，对比重入预测误差。
   - 将 PCRF 替换为纯 UNet 偏移场，对比泛化场景表现。

3. **训练优化**
   - 开启混合精度训练 `torch.cuda.amp`。
   - 多 worker 数据加载 `num_workers=4`。
   - 启用 TensorBoard 实时监控 loss/metric。

4. **推理与部署**
   - 导出 ONNX / TorchScript（可选）。
   - 测量单帧推理延迟。
   - 编写 demo 脚本展示输入序列 → 输出热力的完整流程。

### 5.3 验收标准
- 消融实验报告输出到 `experiments/ablation/`。
- 单帧推理延迟可接受（目标 ≤ 50ms，依硬件调整）。
- 提供可运行的 demo 入口。

---

## 六、里程碑与排期

| 里程碑 | 内容 | 验收标准 |
|--------|------|----------|
| M0 环境就绪 | Python/PyTorch/依赖安装 | `pytest --collect-only` 通过 |
| M1 单测全绿 | 修复所有单元测试 | `pytest tests/ -v` 全部 pass |
| M2 数据可加载 | 仿真数据生成与划分 | dataset 能正常 `__getitem__` |
| M3 Phase1 可训练 | MISE 训练跑通 | val mIoU ≥ 0.85 |
| M4 Phase2 可训练 | OSMB+TG-Causal 联合训练 | 遮挡源 top-1 ≥ 80% |
| M5 Phase3 微调 | 端到端微调 | 重入误差 ≤ 25 像素 |
| M6 消融与优化 | 消融实验、推理优化 | 报告与 demo 就绪 |
