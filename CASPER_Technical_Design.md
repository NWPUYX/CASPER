# CASPER: Causal Anti-interference Structured Perception and Event Reasoning

## 极端干扰态势下红外成像制导抗遮挡语义认知模型 —— 技术方案设计文档

**版本**: v1.0  
**日期**: 2026-07-02  
**对应项目**: 6267021497_极端干扰态势时空语义表征的轻量化抗干扰因果推理方法研究  
**涵盖范围**: 研究内容(1)+(2)、研究方案 1.2.1 + 1.2.2

---

## 目录

1. [总体架构](#1-总体架构)
2. [Module 1: 多粒度干扰语义编码器 MISE](#2-module-1-多粒度干扰语义编码器-mise)
   - 2.1 共享视觉骨干网络
   - 2.2 三路并行语义头
   - 2.3 ISI-Binding Slot Attention ★创新
   - 2.4 Graph Constructor
   - 2.5 跟踪状态任务向量调制器 TSSM
3. [Module 2-1: 正交场景记忆库 OSMB](#3-module-2-1-正交场景记忆库-osmb)
   - 3.1 分层键值记忆结构
   - 3.2 图谱感知置信度门控 ★创新
   - 3.3 读取机制
4. [Module 2-2: 时序图因果推理器 TG-Causal](#4-module-2-2-时序图因果推理器-tg-causal)
   - 4.1 TGAT 时序图骨干网络
   - 4.2 STGL 物理约束图转移层 ★创新
   - 4.3 遮挡源预测头
   - 4.4 态势转移预测头
   - 4.5 语义相容性检查
5. [Module 2-3: 事件驱动出视预测器 Event Predictor](#5-module-2-3-事件驱动出视预测器-event-predictor)
   - 5.1 物理先验项生成器
   - 5.2 PCRF 物理先验引导残差偏移场 ★创新
   - 5.3 条件热力图融合
6. [损失函数汇总](#6-损失函数汇总)
7. [三阶段训练策略](#7-三阶段训练策略)
8. [数据格式要求](#8-数据格式要求)
9. [实现路线图](#9-实现路线图)

---

## 1. 总体架构

### 1.1 设计哲学

CASPER 的架构设计围绕三个核心矛盾展开，每个矛盾对应一项非平凡的网络层创新：

| 领域矛盾 | 通用模型缺陷 | CASPER 创新 |
|---------|------------|-------------|
| 目标全遮挡后 slot 失去绑定对象 | Slot Attention 不保证消失实体的身份持久性 | **ISI-Binding**：插值融合跨实体交叉注意力 |
| 目标-干扰语义关系遵循物理确定的转移路径 | TGAT 把边转移学成自由参数，可能预测物理不可能状态 | **STGL**：嵌入可微领域约束转移矩阵 |
| 预测目标出视位置需融合物理先验和数据驱动 | 纯物理规则太脆弱，纯黑箱外推不可控 | **PCRF**：物理先验引导的学习残差偏移场 |

### 1.2 数据流总图

```
输入: IR图像序列 {I_1, I_2, ..., I_T} ∈ ℝ^{T×H×W×1}
      上层跟踪指令: {"截获", "简单跟踪", "干扰态", "重捕获"} (离散枚举)

时间步 t 的处理流程:

  步骤1: I_t ──→ MISE ──→ G_t (动态场景图谱) + z_task (任务向量) + slot_features
                              │
  步骤2: G_t + z_task ──→ OSMB ──→ c_mem (记忆上下文) + 更新 M_{t-1} → M_t
                              │
  步骤3: G_t + z_task + c_mem ──→ TG-Causal ──→ p_occ(⋅) (遮挡概率) 
                                                        + GMM (遮挡解除预测)
                                                        + s_compat(⋅) (语义相容性)
                              │
  步骤4: c_mem + p_occ + GMM + I_t ──→ Event Predictor ──→ P(p|...) (出视概率热力图)
  
输出: 下一帧的预测目标位置热力图 + 遮挡源标识 + 语义状态序列
```

### 1.3 模块依赖关系

```
MISE ──无外部依赖── 可独立训练 (Phase 1)
  │
  ├──→ OSMB ──依赖 MISE 输出的 G_t, slot_features ── Phase 2 开始训练
  │
  ├──→ TG-Causal ──依赖 MISE 输出的 G_t + OSMB 输出的 c_mem ── Phase 2 开始训练
  │
  └──→ Event Predictor ──依赖 OSMB 的 c_mem + TG-Causal 的 p_occ/GMM ── Phase 2 后期加入
```

---

## 2. Module 1: 多粒度干扰语义编码器 MISE

```
输入形状: I_t ∈ ℝ^{H×W×1}  (单帧红外图像, H=512, W=640 典型值)
```

### 2.1 共享视觉骨干网络 (无创新点, 直接选用)

**选型**: EfficientNet-Lite0

**理由**: 
- 相比标准 EfficientNet，Lite 版本移除了 SE 模块以减少片上计算量
- 参数量 4.7M，FLOPs 约 1.1G，适合后期裁剪部署
- 输出特征图分辨率：最终层 stride=32，即 16×20@512 维

**接口规格**:

```python
class MISEBackbone(nn.Module):
    def forward(self, x: Tensor[B,1,H,W]) -> Tuple[
        Tensor[B,512,H//32,W//32],  # 高层特征 (用于语义头)
        Tensor[B,64,H//8,W//8],     # 低层特征 (用于 slot attention 的空间引导)
        Tensor[B,512],               # 全局描述符 f_global (GAP 池化)
    ]
```

### 2.2 三路并行语义头 (无创新点, 但输出定义为本项目专属)

三路语义头的输入共享高层特征 `F_high ∈ ℝ^{512×16×20}`，各自是一个小型 ASFP (Atrous Spatial Pyramid) 上采样模块，输出原图 1/4 分辨率的语义图。

**输出定义**:

**能量语义头** — 4 类像素级分类:
```
S_eng ∈ {0,1,2,3}^{128×160} 
  0: 背景 (冷像素)
  1: 正常辐射目标
  2: 高亮干扰热点 (饱和/半饱和像素)
  3: 过渡区域 (干扰扩散边缘)
```

**时序演化语义头** — 5 类像素级分类:
```
S_temp ∈ {0,1,2,3,4}^{128×160}
  0: 静态背景
  1: 爆燃 (首次出现的高亮区域，帧间亮度急剧增加)
  2: 扩散 (面积扩大，亮度缓慢下降)
  3: 湮灭 (亮度低于阈值，即将消失)
  4: 持续目标 (稳定辐射，非干扰)
```

**拓扑语义头** — 4 类 (目标级别的，不是像素级):
```
S_topo ∈ {0,1,2,3}^{K}  其中 K 是 slot 数量 (分配给每个slot)
  0: 无特殊关系 (伴飞)
  1: 分离 (速度方向差异 > 30°)
  2: 包络 (干扰区域目标区域包含关系)
  3: 交叠/遮挡 (目标与干扰区域 IoU > 0.3)
  注: 训练时用仿真真值直接监督
  注: 推理时 S_topo 同时作为后续 Graph Constructor 的边类型真值候选
```

**逐层实现细节**:

```python
class SemanticHead(nn.Module):
    """
    单路语义头: ASPP + 上采样
    三路共享结构, 独立参数
    """
    def __init__(self, in_channels=512, num_classes=4):
        self.aspp = ASPP(in_channels, [6,12,18])
        self.upsample = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Upsample(scale_factor=8, mode='bilinear'),  # 到原图1/4
            nn.Conv2d(128, num_classes, 1),
        )
    
    def forward(self, x):
        return self.upsample(self.aspp(x))  # [B, num_classes, H/4, W/4]
```

**损失函数 (Phase 1 使用)**:

```python
L_ce = (CrossEntropy(S_eng_pred, S_eng_gt) 
      + CrossEntropy(S_temp_pred, S_temp_gt) 
      + CrossEntropy(S_topo_pred, S_topo_gt)) / 3
```

**边界说明**:
- 三路语义头本身没有创新，但它们的输出是后续三个创新模块的输入依赖
- 能量 + 时序两路为像素级，拓扑为 slot 级，监督信号全靠仿真数据真值

### 2.3 ISI-Binding Slot Attention ★ 核心创新 1

#### 2.3.1 问题定义

通用 Slot Attention 在每帧独立迭代:

```python
# 标准 slot attention (每帧独立)
for _ in range(T_iter):
    attn = Softmax(slots @ pixels^T)      # [K, N]
    updates = attn @ pixels               # [K, d]
    slots = GRU(slots, updates)           # slot 更新
```

**全遮挡时的问题**: 目标 slot 在 `attn @ pixels` 中找不到输入匹配，attention map 发散 → slot 被其他物体抢夺或退化为空 → 目标身份丢失。

#### 2.3.2 创新设计

ISI-Binding 在每轮 slot 迭代中额外注入一个**跨实体交叉注意力分支**:

```python
def isi_binding_slot_update(slots, pixel_features, decoy_indices, alpha_occ):
    """
    slots:   [K, d]
    pixels:  [N, d]   (flattened spatial features)
    decoy_indices: [K']  (已知的干扰 slot 索引)
    alpha_occ: float   (遮挡置信度, 0-1)
    
    返回:  更新后的 slots [K, d]
    """
    # 1. 标准像素→slot 交叉注意力 (可见依赖)
    attn_pixel = Softmax(slots @ pixels^T / sqrt(d))      # [K, N]
    update_pixel = attn_pixel @ pixels                     # [K, d]
    
    # 2. 跨 slot 交叉注意力 (遮挡依赖)
    #    目标 slot 查询所有干扰 slot
    target_idx = 0  # 约定 slot 0 为目标
    q_target = slots[target_idx:target_idx+1]              # [1, d]
    k_decoy = slots[decoy_indices]                         # [K', d]
    v_decoy = slots[decoy_indices]                         # [K', d]
    attn_cross = Softmax(q_target @ k_decoy^T / sqrt(d))  # [1, K']
    update_cross = attn_cross @ v_decoy                    # [1, d]
    
    # 3. 通过 α_occ 插值融合两个更新
    update_target = (1 - alpha_occ) * update_pixel[target_idx] 
                  + alpha_occ * update_cross.squeeze(0)
    
    # 4. 非目标 slot 保持标准更新
    update_final = update_pixel.clone()
    update_final[target_idx] = update_target
    
    # 5. GRU 门控更新
    slots = GRUCell(update_final, slots)
    
    return slots, attn_pixel, attn_cross
```

#### 2.3.3 关键设计参数

| 参数 | 值 | 理由 |
|------|-----|------|
| K (slot 数量) | 8 | 6 个干扰 + 1 个目标 + 1 个背景，覆盖典型高密度脱靶场景 |
| T_iter (迭代轮数) | 3 | SAVi 标准配置，更多轮边际收益递减 |
| d (slot 隐层维度) | 128 | 平衡表达能力和轻量化需求 |
| α_occ 来源 | 从 slot mask 变化率推断 | 见 OSMB 模块 |

#### 2.3.4 训练时的 slot 对齐 (训练技巧)

```python
def align_slots_to_gt(slots, gt_boxes, gt_classes):
    """
    用匈牙利算法将预测 slots 与真值实体对齐
    用于计算 slot 级别的损失 (如拓扑语义一致性)
    """
    cost = compute_hungarian_cost(slots.attn_masks, gt_boxes, gt_classes)
    assignment = hungarian(cost)
    return assign_loss(slots, gt_targets, assignment)
```

### 2.4 Graph Constructor (无创新点, 但是关键连接器)

**功能**: 将 slot features 转化为结构化图谱 G_t = (V_t, E_t)

**实现**:

```python
class GraphConstructor(nn.Module):
    """
    输入: slot_features [K, d], 三路语义图 [B, C_e, H/4, W/4] x3
    输出: 
        node_features [K, d_node]     — 节点特征
        edge_adj [K, K]               — 邻接矩阵 (加权)
        edge_types [K, K, M]           — M 类边类型概率
    """
    def __init__(self, d=128, d_node=64, M=4):
        self.node_proj = nn.Linear(d, d_node)         # slot→节点特征
        self.edge_head = EdgePredictor(d_node)         # MLP 预测边存在概率
        self.type_head = TypePredictor(d_node * 2, M)  # 预测边类型
    
    def forward(self, slot_features, slot_masks):
        V = self.node_proj(slot_features)              # [K, d_node]
        
        # 构造全连接候选边
        E_logit = self.edge_head(V)                    # [K, K] 邻接logit
        E_adj = torch.sigmoid(E_logit)                 # [K, K] 邻接权值
        
        # 仅保留 top-K 个边
        mask = torch.topk(E_adj, k=3, dim=-1).values > 0.3
        E_adj = E_adj * mask.float()
        
        # 边类型 (仅对保留的边)
        edges = extract_edges(V, E_adj)                # [E, d_node*2]
        type_logits = self.type_head(edges)            # [E, M]
        
        return V, E_adj, type_logits
```

**@dataclass 输出定义**:

```python
@dataclass
class SceneGraph:
    node_features: Tensor     # [K, d_node]
    edge_adj: Tensor          # [K, K]  稀疏，top-3
    edge_types: Tensor        # [E, M]
    type_probs: Tensor        # [E, M]
    slot_masks: Tensor        # [K, H/4, W/4]
    topology_semantics: Tensor # [K]  — 每 slot 的拓扑类型
```

### 2.5 跟踪状态任务向量调制器 TSSM (原方案公式(2)，稍作改进)

```python
class TaskStateModulator(nn.Module):
    """
    输入: 
        tracking_cmd: str      — {"截获", "简单跟踪", "干扰态", "重捕获"}
        f_global: Tensor[512]  — 从 backbone 获取的全局描述符
    输出:
        z_task: Tensor[d]      — 连续可微的任务向量
    
    参数表:
        e_cmd: dict[str, Tensor[d]] — 4 个可学习的原型向量
        W_c: Linear[512, d]         — 上下文投影矩阵
        W_p: Linear[d, d]           — 状态变换矩阵
        LN: LayerNorm[d]
    """
    def __init__(self, d=128):
        # 4 个可学习的正交约束原型向量
        self.prototypes = nn.Parameter(torch.randn(4, d))
        self.cmd_map = {"截获":0, "简单跟踪":1, "干扰态":2, "重捕获":3}
        
        self.W_c = nn.Linear(512, d)
        self.W_p = nn.Linear(d, d)
        self.ln = nn.LayerNorm(d)
    
    def forward(self, cmd: str, f_global: Tensor) -> Tensor:
        e_cmd = F.normalize(self.prototypes[self.cmd_map[cmd]], dim=0)  # 约束原型在单位球面上
        gate = torch.sigmoid(self.ln(self.W_c(f_global)))               # σ(W_c·f_global)
        z_task = gate * torch.tanh(self.W_p(e_cmd)) + e_cmd              # 公式(2) 改进版
        return z_task  # [d]
```

**对原方案的改进**:
- 原型向量用 `F.normalize` 约束在单位球面上，防止幅值震荡
- 加 `tanh` 限制残差幅值，避免极端门控开关
- 加 `LayerNorm` 稳定门控值的尺度

---

## 3. Module 2-1: 正交场景记忆库 OSMB

### 3.1 分层键值记忆结构 (参考方案: DNC, NTM)

```python
@dataclass
class SceneMemory:
    """
    三条独立的记忆流:
    - M_app:  外观记忆  [N, d_app]  — 目标的视觉特征 (遮挡时冻结)
    - M_mot:  运动记忆  [N, d_mot]  — 目标的位置、速度序列 (可被Ppre更新)
    - M_sem:  语义记忆  [N, d_sem]  — 目标的结构化态势语义 (由推理模块更新)
    
    其中 N = 64 (记忆槽数)
    """
    M_app: Tensor = None    # [N, d_app]
    M_mot: Tensor = None    # [N, d_mot]  
    M_sem: Tensor = None    # [N, d_sem]
    age: Tensor = None      # [N] — 用于 LRU 替换策略
    write_ptr: int = 0      # 循环写指针 (全写时用)
```

**初始化**:

```python
def init_memory(N=64, d_app=128, d_mot=64, d_sem=128):
    return SceneMemory(
        M_app = torch.zeros(N, d_app),
        M_mot = torch.zeros(N, d_mot),
        M_sem = torch.zeros(N, d_sem),
        age = torch.zeros(N),
        write_ptr = 0
    )
```

### 3.2 图谱感知置信度门控 ★ 核心创新 4

**核心思想**: `α_occ` 从单标量扩展到维度级向量，且依赖图谱结构动态计算。

#### 3.2.1 α_occ 的计算

```python
class GraphAwareOccGate(nn.Module):
    """
    输入: 
        slot_masks: Tensor[K, H/4, W/4]  — 当前帧的 slot attention masks
        edge_adj: Tensor[K, K]            — 当前帧的邻接矩阵
        target_idx: int = 0               — 目标 slot 的约定索引
    输出:
        alpha_occ: Tensor[d]              — 维度级遮挡置信度 [0,1]^d
    
    计算逻辑:
        1. mask_stability = 1 - cos(sim(mask_t, mask_{t-1}))
           目标 slot mask 的帧间变化率 → 越大越可能是新遮挡
        
        2. context_entropy = -sum(p_type * log(p_type))
           目标-干扰边的类型不确定性 → 遮挡边激活时熵降
        
        3. target_node_degree = sum(edge_adj[target_idx, :])
           目标节点的连接度 → 被包围(度大)时遮挡概率高
        
        4. alpha_occ = σ(MLP([mask_stability, context_entropy, degree]))
           经一个 3→16→d 的小 MLP 映射到维度级
    """
    def __init__(self, d=128):
        self.fc = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, d),
        )
        # 维护上一帧的 mask cache
        self.register_buffer('prev_mask', None)
    
    def forward(self, slot_masks, edge_adj, edge_types):
        target_mask = slot_masks[0]  # 约定 slot 0=目标
        
        # mask 帧间变化率
        if self.prev_mask is not None:
            mask_stability = 1 - F.cosine_similarity(
                target_mask.flatten(), self.prev_mask.flatten(), dim=0
            )
        else:
            mask_stability = torch.tensor(0.0)
        
        # 目标-干扰边的激活强度
        target_edges = edge_adj[0, 1:]  # 排除自环
        degree = target_edges.sum()
        
        # 拓扑类型熵
        target_edge_types = edge_types[0, 1:] if edge_types is not None else 0
        
        # 融合
        feat = torch.tensor([mask_stability, degree, 0.0])  # 简化版
        alpha_occ = torch.sigmoid(self.fc(feat))            # [d]
        
        # 更新缓存
        self.prev_mask = target_mask.detach().clone()
        
        return alpha_occ  # [d] 每个维度独立门控值
```

**与通用门控 (GRU/LSTM) 的区别**:

| 维度 | GRU/LSTM 门控 | CASPER OSMB Gate |
|------|--------------|-------------------|
| 门控输入 | hidden state + input | slot mask 变化 + 图拓扑 + 边类型 |
| 门控粒度 | 隐状态统一门控 | 每维度独立门控 |
| 对遮挡的敏感性 | 间接，需训练 | 直接：mask 变化率+图边激活 |
| 遮挡模式泛化 | 需看过 | slot 级，遮挡时 mask 必然发散 |

#### 3.2.2 维度级门控写入 (公式(4) 改进版)

```python
def memory_write_step(
    memory: SceneMemory,
    x_app: Tensor, x_mot: Tensor, x_sem: Tensor,
    alpha_occ: Tensor, lambda_task: float,
    Ppre: nn.Module = None
):
    """
    维度级门控记忆写入
    
    alpha_occ: [d]          — 维度级遮挡置信度
    lambda_task: scalar      — 跟踪状态置信度 (外部给定)
    Ppre: nn.Module          — 自回归预测器 (全遮挡时填充运动记忆)
    
    对每个记忆流的每个维度 d:
      M_d[t] = (1 - α_d·λ) · M_d[t-1] + λ·(1-α_d) · x_d + α_d · Ppre(M_d[t-1])
    """
    for name, x in [("M_app", x_app), ("M_mot", x_mot), ("M_sem", x_sem)]:
        M_prev = getattr(memory, name)
        
        # 维度级门控 (对 M_mot 和 M_sem 可分别调整)
        alpha = alpha_occ  # 对 M_app 使用完整向量
        if name == "M_mot":
            alpha = alpha * 0.5  # 运动记忆允许更快更新 (部分保留)
        if name == "M_sem":
            alpha = alpha * 0.3  # 语义记忆保持最稳定 (来自推理模块)
        
        # 公式(4) 的向量化实现
        gate_write = (1 - alpha*lambda_task)
        gate_input = lambda_task * (1 - alpha)
        gate_predict = alpha  # Ppre 只在完全遮挡时激活
        
        # 写入最新帧
        M_new = gate_write * M_prev[0] + gate_input * x
        
        # 全遮挡时: Ppre 填充
        if alpha.mean() > 0.7 and Ppre is not None:
            M_pred = Ppre(M_prev)  # 自回归预测 (状态估计)
            M_new = gate_predict * M_pred + (1 - gate_predict) * M_new
        
        # 替换最旧的记忆槽 (FIFO + LRU)
        memory.write(write_ptr, M_new)
```

### 3.3 读取机制 (无创新点, 使用标准交叉注意力)

```python
def memory_read(memory: SceneMemory, query: Tensor) -> Tensor:
    """
    query: [d_query] — z_task + G_t 的图级池化特征
    返回:
        c_mem: [d_out] — 融合记忆上下文
    
    对三条记忆流分别做交叉注意力，然后拼接+投影
    """
    readout = []
    for M in [memory.M_app, memory.M_mot, memory.M_sem]:
        # query @ M^T → softmax → 加权求和
        attn = F.softmax(query @ M.T / sqrt(d_query), dim=-1)  # [N]
        context = attn @ M                                      # [d_each]
        readout.append(context)
    
    c_mem = MLP(torch.cat(readout))  # [d_out]
    return c_mem
```

---

## 4. Module 2-2: 时序图因果推理器 TG-Causal

### 4.1 TGAT 时序图骨干网络 (参考: TGAT, ICLR 2021)

```python
class TemporalGraphNetLayer(nn.Module):
    """
    TGAT 的单层实现
    
    节点更新:
      h_i(t) = MLP( concat( h_i(t-1), agg_{j∈N(i)}(h_j(t)), time_enc(Δt) ) )
    
    其中 time_enc(Δt) 使用傅里叶特征编码:
      [cos(ω_1·Δt), sin(ω_1·Δt), ..., cos(ω_d/2·Δt), sin(ω_d/2·Δt)]
    """
    def __init__(self, d_node=64, d_time=32, d_out=128):
        self.time_enc = TimeEncoder(d_time)     # 傅里叶编码
        self.attn = nn.MultiheadAttention(d_node, num_heads=4, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_node + d_time, d_out),
            nn.ReLU(),
            nn.Linear(d_out, d_out),
        )
    
    def forward(self, h_prev, V_t, edge_adj, delta_t):
        # h_prev:  [K, d_node] — 上一帧的节点隐状态
        # V_t:     [K, d_node] — 当前帧的节点特征 (来自 GraphConstructor)
        # edge_adj:[K, K]      — 当前帧的邻接矩阵
        
        # 1. 图注意力消息汇聚
        attn_mask = (edge_adj < 0.1) * -1e9  # 不存在的边做 mask
        h_agg, _ = self.attn(V_t, V_t, V_t, attn_mask=attn_mask)
        
        # 2. 时间编码
        t_enc = self.time_enc(delta_t)  # [d_time]
        t_enc = t_enc.unsqueeze(0).expand(h_prev.shape[0], -1)
        
        # 3. 融合
        h_new = self.ffn(torch.cat([h_prev, h_agg, t_enc], dim=-1))
        return h_new  # [K, d_out]
```

### 4.2 STGL: 物理约束图转移层 ★ 核心创新 2

#### 4.2.1 问题定义

红外对抗中，目标-干扰边的时空关系遵循物理确定的转移路径：

```
正常状态转移图 (M=4 种边类型):
  0: 伴飞 (目标与诱饵编队运动, 相对静止)
  1: 分离 (诱饵弹射加速, 与目标速度差异增大)
  2: 包络 (诱饵扩散区域覆盖目标)
  3: 遮挡 (目标不可见, 被诱饵完全遮蔽)

允许的转移 (T[from][to] = 1):
  T[0][0]=1 T[0][1]=1           ← 伴飞可保持或进入分离
  T[1][0]=1 T[1][1]=1 T[1][2]=1 ← 分离可回伴飞,继续分离,或进入包络
  T[2][1]=1 T[2][2]=1 T[2][3]=1 ← 包络可回流分离,保持,或进入遮挡
  T[3][2]=1 T[3][3]=1           ← 遮挡可降级为包络,或保持(解释见下)

不允许的转移 (T[from][to] = -∞):
  T[0][2] T[0][3]  ← 不能从伴飞直接跳到包络/遮挡
  T[1][3]          ← 不能从分离直接跳到遮挡
  T[2][0]          ← 不能从包络回到伴飞(物理不可逆)
  T[3][0] T[3][1]  ← 不能从遮挡直接回到伴飞/分离
```

**为什么不直接用 CRF**: CRF 需要全序列 Viterbi 解码，不适用于在线推理。STGL 将约束嵌入每层的前向传递中。

#### 4.2.2 创新设计

```python
class StateTransitionGraphLayer(nn.Module):
    """
    STGL: 带物理约束的图状态转移层
    
    输入: 
        edge_feat_prev: [E, 2*d_out] — 上一帧的边特征
        edge_type_prev: [E]          — 上一帧的边类型 {0,1,2,3}
        V_t:           [K, d_out]    — 当前帧节点特征 (TGAT 输出)
    输出:
        edge_type_logits: [E, M]     — 当前帧的边类型 logits (M=4)
        其中 M=0...3 的 Softmax 输出
    
    创新:
        在 Softmax 之前注入 T 矩阵:
        logits_filtered = logits + T[edge_type_prev, :]
        使 Softmax 永远不会为非法转移赋予非零概率。
    
    自适应松弛:
        训练中期引入 Gumbel 噪声:
        T_soft = T + temperature · Gumbel(0,1)
        允许模型在极少数情况下覆盖物理约束。
    """
    def __init__(self, d_edge=128, M=4):
        # 物理转移约束矩阵 (可注册为buffer, 不参与梯度)
        self.register_buffer('T_constraint', self._build_T_matrix())
        
        # Gumbel 温度参数 (可学习或退火)
        self.tau = nn.Parameter(torch.tensor(0.5))
        
        # 边特征提取
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_edge, 64),
            nn.ReLU(),
            nn.Linear(64, M),  # 4 类边类型 logits
        )
    
    def _build_T_matrix(self):
        """
        构建 M×M 转移约束矩阵
        T[i][j] = 0  → 允许
        T[i][j] = -1e9 → 不允许 (Softmax 后 ≈ 0)
        
        转移图:
            0(伴飞) ↔ 1(分离) ↔ 2(包络) ↔ 3(遮挡)
            (0→2 不允许, 0→3 不允许, etc.)
        """
        T = torch.full((4, 4), -1e9)  # 初始全部禁止
        allowed = [
            (0,0), (0,1),
            (1,0), (1,1), (1,2),
            (2,1), (2,2), (2,3),
            (3,2), (3,3),
        ]
        for i, j in allowed:
            T[i][j] = 0.0
        return T
    
    def forward(self, edge_feat, edge_type_prev, adaptive=True):
        # edge_feat:      [E, d_edge]
        # edge_type_prev: [E] — {0,1,2,3}
        
        # 1. 无约束的 logits
        logits = self.edge_mlp(edge_feat)  # [E, M]
        
        # 2. 注入物理约束
        T_constraint = self.T_constraint  # [M, M]
        
        if adaptive and self.training:
            # 自适应松弛: Gumbel 噪声
            gumbel = -torch.log(-torch.log(torch.rand_like(T_constraint) + 1e-8) + 1e-8)
            T_soft = T_constraint + self.tau.abs() * gumbel
        else:
            T_soft = T_constraint
        
        # 根据上一帧边类型索引约束矩阵行
        T_mask = T_soft[edge_type_prev]  # [E, M]
        logits_filtered = logits + T_mask
        
        # 3. 受限 Softmax
        edge_type_probs = F.softmax(logits_filtered, dim=-1)  # [E, M]
        
        return edge_type_probs  # 物理不可达的转移概率 ≈ 0
```

#### 4.2.3 与序列 CRF 的区别和优势

| 维度 | 线性 CRF | STGL (本设计) |
|------|---------|--------------|
| 计算粒度 | 序列级 (Viterbi 解码) | 帧级 (单步前向) |
| 在线推理 | 需要缓存序列 | 自然支持，逐帧处理 |
| 状态空间 | 固定 | 可随图结构动态变化 |
| 约束形式 | 转移概率矩阵 | 硬约束+自适应松弛 |

STGL 的设计初衷就是为了在线推理场景，不需要 CRF 的全序列解码。

### 4.3 遮挡源预测头

```python
class OcclusionSourcePredictor(nn.Module):
    """
    输出: p_occ[j] = P(干扰节点 j 是遮挡源 | 历史图谱语义, 记忆上下文)
    
    输入:
        h_target: [d_out]     — 目标节点的隐状态 (TGAT 输出)
        h_j:      [K, d_out]  — 所有节点的隐状态
        c_mem:    [d_out]     — 记忆上下文 (OSMB 输出)
        decoy_idx:[K']        — 干扰节点索引
    输出:
        p_occ:    [K']        — 每个干扰节点的遮挡概率 (softmax 归一化)
    """
    def __init__(self, d=128):
        # 目标-干扰配对特征编码
        self.feat_mlp = nn.Sequential(
            nn.Linear(2*d, d//2),
            nn.ReLU(),
            nn.Linear(d//2, 1),  # 单值 logit
        )
    
    def forward(self, h_target, h_all, c_mem, decoy_idx):
        h_target = h_target + 0.1 * c_mem  # 注入记忆上下文 (残差)
        
        logits = []
        for j in decoy_idx:
            h_j = h_all[j]
            pair_feat = torch.cat([h_target, h_j])  # [2*d]
            logit = self.feat_mlp(pair_feat).squeeze()
            logits.append(logit)
        
        p_occ = F.softmax(torch.stack(logits))  # [K']
        return p_occ
```

### 4.4 态势转移预测头

```python
class TransitionPredictor(nn.Module):
    """
    输出: 遮挡解除时目标与遮挡源的相对位移 GMM 参数
    
    输入:
        h_target: [d_out]
        h_occ_source: [d_out] — 遮挡源(概率最大的)的隐状态
        delta_t: scalar       — 距遮挡开始的帧数
    输出:
        GMM 参数:
            mu:    [n_components, 2]  — 均值 (像素偏移)
            sigma: [n_components, 2]  — 标准差
            weight:[n_components]     — 混合权重
    """
    def __init__(self, d=128, n_components=5):
        self.fc_mu = nn.Linear(d, n_components * 2)
        self.fc_sigma = nn.Linear(d, n_components * 2)
        self.fc_weight = nn.Linear(d, n_components)
    
    def forward(self, h_target, h_occ_source, delta_t):
        feat = torch.cat([h_target, h_occ_source, 
                         time_enc(delta_t)])
        mu = self.fc_mu(feat).reshape(-1, 2)        # [n, 2]
        sigma = F.softplus(self.fc_sigma(feat)).reshape(-1, 2) + 1e-4
        weight = F.softmax(self.fc_weight(feat), dim=-1)  # [n]
        return mu, sigma, weight
```

### 4.5 语义相容性检查 (无创新点, 简单的度量学习)

```python
class SemanticCompatibility(nn.Module):
    """
    比较遮挡源类别与被遮挡目标之间是否语义兼容
    通过对比学习: 
       正样本: (被困目标, 有效遮挡源)
       负样本: (被困目标, 非遮挡源)
    """
    def __init__(self, d=128):
        self.W = nn.Parameter(torch.randn(d, d))
    
    def forward(self, h_target, h_j):
        # 双线性相似度: h_target^T · W · h_j
        s = h_target @ self.W @ h_j.T   # [K']
        return s / s.norm(p=2, dim=-1, keepdim=True)  # 归一化到 [-1,1]
```

---

## 5. Module 2-3: 事件驱动出视预测器 Event Predictor

### 5.1 物理先验项生成器 (可微分物理模型)

```python
class PhysicsPriorGenerator(nn.Module):
    """
    生成物理先验偏移场 D_physics(p)
    
    物理模型:
        v_target_last: 目标消失前速度 (来自 OSMB 运动记忆)
        v_eject:       诱饵弹射向量 (来自运动估计)
        t_since_occ:   距遮挡开始帧数
        max_g:         目标最大可用过载 (先验, 9-12G)
    
    假设: 目标向诱饵投放反方向以最大过载规避
    得到: 一个扇形搜索区域 (先验分布)
    """
    def __init__(self, H=128, W=160):
        # 生成坐标网格
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0, 1, H),
            torch.linspace(0, 1, W),
            indexing='ij'
        )
        self.register_buffer('grid_y', grid_y)
        self.register_buffer('grid_x', grid_x)
    
    def forward(self, v_target_last, v_eject, t_since_occ, max_g=12.0):
        # 目标逃逸方向 = -(诱饵投放方向)
        escape_dir = -F.normalize(v_eject, dim=0)
        
        # 最大运动范围 (根据时间和过载)
        max_displacement = 0.5 * max_g * 9.8 * (t_since_occ * dt)**2  # 像素估计
        
        # 生成扇形先验
        center = v_target_last.xy_position + escape_dir * max_displacement
        angle_width = 30 * deg  # 扇区张开角
        
        # 扇区掩码 (物理可及范围)
        vec_from_center = torch.stack([self.grid_y - center.y, 
                                      self.grid_x - center.x], dim=-1)
        dist = vec_from_center.norm(dim=-1)
        angle = torch.acos((vec_from_center @ escape_dir) / (dist + 1e-8))
        
        mask = (dist < max_displacement) & (angle < angle_width)
        
        # 物理先验热力图 (高斯中心在扇区中心，幅值沿扇区衰减)
        D_physics = -dist**2 / (2 * (max_displacement/3)**2)  # 高斯
        D_physics = D_physics * mask.float()
        
        return D_physics  # [H, W], log-scale 偏移场
```

### 5.2 PCRF: 物理先验引导残差偏移场 ★ 核心创新 3

#### 5.2.1 设计思想

将目标出视位置预测分解为"物理先验项 + 学习残差项"：

```
P(p|...) ∝ N(p|μ_prior) · exp( D_physics(p) + D_residual(p) )

其中:
  D_physics:   由可微分物理模型生成 (5.1节)
               解释: 目标向诱饵反方向以最大过载逃逸
  
  D_residual:  由小型神经网络从数据中学习
               解释: 修正物理模型未建模因素（大气、非标准机动等）
               
  两个偏移场在 log 空间相加: log(P(p)) ∝ log(N_base) + D_physics + D_residual
```

#### 5.2.2 与纯黑箱 UNet 的关键区别

| 场景 | 纯 UNet 偏移场 | PCRF |
|------|--------------|------|
| 训练集中常见场景 | ✅ 表现良好 | ✅ 更好（残差专注微调） |
| 训练集外罕见场景 | ❌ 外推不可控 | ✅ 退化为物理先验，依旧合理 |
| 小样本训练 (迁移探测时) | ❌ 容易过拟合 | ✅ 物理项提供归纳偏置 |
| 可解释性 | ❌ 黑箱 | ✅ 两项可分解分析 |

#### 5.2.3 PyTorch 实现

```python
class PhysicsConditionedResidualField(nn.Module):
    """
    PCRF: 物理先验引导的残差偏移场生成器
    
    输入:
        D_physics:    [H, W]           — 物理先验偏移场 (来自 PhysicsPriorGenerator)
        c_mem:        [d_out]          — 记忆上下文
        decoy_states: [K', 2+2]       — 干扰节点位置+速度 (可观测)
        delta_t:      scalar           — 遮挡持续帧数
        z_task:       [d]              — 当前任务向量
    
    输出:
        D_residual:   [H, W]           — 残差偏移场
    
    架构: 轻量 UNet (4层下采样+4层上采样，通道数 16→32→64→32→16)
    """
    def __init__(self, H=128, W=160, d_mem=128):
        # 条件信息编码
        self.cond_encoder = nn.Sequential(
            nn.Linear(d_mem + 2*K' + 1 + d, 64),  # c_mem + decoy_states + dt + z_task
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        
        # 轻量 UNet
        self.unet = UNet(
            in_channels=1,           # D_physics 单通道
            cond_channels=32,        # 条件向量作为 FiLM 调制
            base_channels=16,
            depth=4,
            out_channels=1,          # D_residual 单通道
        )
    
    def forward(self, D_physics, c_mem, decoy_states, delta_t, z_task):
        B = 1
        
        # 1. 编码条件向量
        cond = torch.cat([c_mem, decoy_states.flatten(), 
                         torch.tensor([delta_t]), z_task])
        cond_feat = self.cond_encoder(cond)  # [32]
        
        # 2. FiLM 调制 UNet 的每个下采样块的归一化层
        gamma, beta = torch.chunk(cond_feat, 2)  # 每半映射到 16 维
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [16,1,1]
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        
        # 3. UNet 推理 (FiLM 调制注入)
        D_physics = D_physics.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        D_residual = self.unet(D_physics, gamma, beta)    # [1,1,H,W]
        
        # 4. 可选的残差幅值约束
        D_residual = torch.tanh(D_residual) * self.eps  # 防止残差主导物理项
        
        return D_residual.squeeze()  # [H,W]
```

### 5.3 条件热力图融合 (无创新点, 最终组合)

```python
def compute_heatmap(
    mu_prior: Tensor,      # [2] — 目标最后位置+惯性外推
    D_physics: Tensor,     # [H,W]
    D_residual: Tensor,    # [H,W]
    GMM_mu, GMM_sigma     # TG-Causal 输出
):
    """
    生成最终出视概率热力图 P(p|...)
    
    步骤:
        1. 基础高斯: N(p|mu_prior + GMM_mu, sigma_prior + GMM_sigma)
        2. 在 log 空间加偏移场: logP = log(N_base) + D_physics + D_residual
        3. 归一化: 全图 softmax
    """
    # 1. 基础高斯
    grid_y, grid_x = ...  # [H,W]
    mu = mu_prior + GMM_mu.mean(dim=0)  # 融合 GMM 期望
    
    # 这里是简化: 生成各向同性高斯
    sigma = (GMM_sigma.mean(dim=0) + 50.0) * scale  # 基础 σ=50 像素
    N_base = torch.exp(-((grid_y - mu[0])**2 + (grid_x - mu[1])**2) / (2*sigma**2))
    
    # 2. 融合偏移场
    log_P = torch.log(N_base + 1e-8) + D_physics + D_residual
    
    # 3. 归一化
    P = F.softmax(log_P.view(-1), dim=0).view(H, W)
    
    return P  # [H,W] 归一化热力图
```

---

## 6. 损失函数汇总

### 6.1 Phase 1 损失

```
L_1 = λ_ce · (L_energy + L_temp + L_topo) + λ_slot · L_slot_consistency

L_energy   = CrossEntropy(S_eng_pred, S_eng_gt)
L_temp     = CrossEntropy(S_temp_pred, S_temp_gt)
L_topo     = CrossEntropy(S_topo_pred, S_topo_gt)
L_slot_consistency = 帧间 slot 对应关系的匈牙利损失
```

**典型值**: λ_ce = 1.0, λ_slot = 0.1

### 6.2 Phase 2 损失

```
L_2 = λ_occ · L_occ + λ_gmm · L_gmm + λ_comp · L_comp + λ_mem · L_mem

L_occ = CrossEntropy(p_occ_pred, p_occ_gt)          — 遮挡源分类
L_gmm = GMM_NLL(target_reentry_pos | mu, sigma, weight) — 遮挡解除预测 NLL
L_comp = ContrastiveLoss(s_compat, pos_mask, neg_mask)  — 语义相容性
L_mem = ||M_app[t] - detach(M_app[t-1])||^2 (遮挡时) — 记忆污染约束
```

**典型值**: λ_occ = 1.0, λ_gmm = 2.0, λ_comp = 0.5, λ_mem = 0.1

### 6.3 Phase 3 损失

```
L_3 = L_2 + λ_rcl · L_RCL + λ_phys · L_physics

L_RCL = ||p_reentry_pred - p_reentry_observed||^2   — 重出现位置一致性
L_physics = ||D_physics - (p_reentry_obs - mu_prior)||^2 — 物理项一致性
```

**典型值**: λ_rcl = 1.0, λ_phys = 0.1

---

## 7. 三阶段训练策略

### 7.1 Phase 1: MISE 预训练

| 项目 | 内容 |
|------|------|
| 目标 | 训练 MISE 骨干+三路语义头+slot attention |
| 数据 | 仿真红外序列 ≥ 10 万帧，含语义图真值 |
| 优化器 | AdamW, lr=3e-4, weight_decay=1e-4 |
| Batch size | 32 (单帧, 独立采样) |
| 训练轮次 | 50-100 epoch |
| 验证指标 | 语义图 mIoU ≥ 0.85, slot 身份一致性 ≥ 95% |
| 预计硬件 | 单卡 RTX 5090 (32GB) |
| 预计时长 | 约 3-5 天 |
| 检查点 | 冻结 backbone 参数, 锁定语义头权重 |

### 7.2 Phase 2: OSMB + TG-Causal 联合训练

| 项目 | 内容 |
|------|------|
| 目标 | 训练记忆池读写+因果推理+预测 |
| 数据 | 仿真序列 ≥ 2 万条，含遮挡事件标签 |
| 优化器 | AdamW, lr=1e-4, 余弦退火 |
| Batch size | 8-16 (序列长度 32-64 帧) |
| 训练轮次 | 30-50 epoch |
| 冻结 | Phase 1 backbone (不更新) |
| 验证指标 | 遮挡源 top-1 准确率 ≥ 80%, 出视预测误差 ≤ 15 像素 |
| 预计时长 | 约 5-7 天 |
| 关键技巧 | 课程学习: 从部分遮挡样例开始, 逐渐引入全遮挡 |

**STGL 的 Gumbel 松弛策略**:
- Epoch 1-5: `temperature = 0.1` (几乎硬约束)
- Epoch 5-20: `temperature` 线性增加到 1.0 (松弛开始)
- Epoch 20+: `temperature = 1.0` (允许少量非常规转移)

### 7.3 Phase 3: 端到端联合微调

| 项目 | 内容 |
|------|------|
| 目标 | 加载 Ph1+2 权重, 加入实测数据做弱监督微调 |
| 数据 | 仿真 90% + 实测 10% |
| 优化器 | AdamW, lr=5e-5 (backbone 1e-5) |
| Batch size | 16 (序列长度 64 帧) |
| 冻结 | backbone 低层 (前 60% 层不变) |
| 验证指标 | 遮挡源 top-3 准确率 ≥ 85%, 出视预测误差 ≤ 25 像素 |
| 预计时长 | 约 2-3 天 |

**Re-entry Consistency Loss (RCL)**:

```
L_RCL = ||p_reentry_pred - p_reentry_observed||^2

不要求遮挡期间的跟踪真值
只要求"目标重新出现时的位置" (可自动化标注)
```

---

## 8. 数据格式要求

### 8.1 仿真数据格式 (JSONL, 逐帧记录)

```json
{
  "frame_id": 1234,
  "image_path": "/data/scene01/003456.png",
  "timestamp": 4.567,
  
  "ground_truth": {
    "target": {
      "visible": true,
      "bbox": [156.2, 89.5, 28.0, 32.0],
      "velocity": [12.3, -5.6],
      "class_id": 1
    },
    "decoys": [
      {"id": 0, "bbox": [150.0, 95.0, 40.0, 40.0], "type": "hotspot_dot", "lifetime_stage": 1},
      {"id": 1, "bbox": [200.0, 80.0, 60.0, 55.0], "type": "surface_ir", "lifetime_stage": 2}
    ],
    "occlusion": {
      "active": true,
      "source_id": 0,
      "occlusion_ratio": 0.85,
      "occlusion_type": "full"
    },
    "semantic_maps": {
      "energy_path": "/data/scene01/003456_energy.png",
      "temporal_path": "/data/scene01/003456_temporal.png",
      "topology_path": "/data/scene01/003456_topology.json"
    }
  }
}
```

**数据总量估计**:
- 仿真序列: 10 个场景 × 2000 帧/场景 = 20,000 帧 (Phase 1 需要 5 个这样的集)
- 含遮挡帧比例: ≥ 40%
- 数据总量: ~10 万帧, 约 50 GB (PNG 压缩)

### 8.2 实测数据格式

与仿真相同, 但:
- `"occlusion"` 字段只标注 `active` 和 `occlusion_ratio` (不需要 source_id 真值)
- `"semantic_maps"` 不可用 (留空)
- `"target.bbox"` 只在目标可见时标注

实测数据用于 Phase 3 的弱监督微调, 不在 Phase 1-2 中直接使用。

---

## 9. 实现路线图

### 9.1 开发阶段

| 阶段 | 周期 | 产生物 | 标志性指标 |
|------|------|--------|-----------|
| P0: 数据管线 | 2 周 | 仿真数据生成管线、标注脚本、数据加载器 | 能批量生成含语义真值的序列 |
| P1: Module 1 | 3 周 | MISE 完整实现 (backbone+语义头+ISI Binding+Graph Constructor) | 语义 mIoU ≥ 0.85 |
| P2: Module 2 | 3 周 | OSMB + TG-Causal + Event Predictor | 遮挡源识别 top-1 ≥ 0.80 |
| P3: 集成 | 2 周 | 全链路联调、Phase 3 微调 | 端到端遮挡恢复率 ≥ 70% |
| P4: 消融 | 2 周 | 各创新点消融实验、基线对比 | 验证每项创新的贡献 |
| P5: 论文 | 2 周 | 实验完成, 论文初稿 | — |

### 9.2 文件结构规划

```
CASPER/
├── README.md
├── configs/
│   ├── phase1_mise.yaml
│   ├── phase2_memory_causal.yaml
│   └── phase3_end2end.yaml
├── data/
│   ├── simulation_pipeline.py     — 仿真数据生成 (调用项目已有平台)
│   ├── dataset.py                  — DataLoader + 数据增强
│   └── formats.py                  — 数据格式定义
├── models/
│   ├── mise.py                     — MISE 完整模块
│   │   ├── MISEBackbone
│   │   ├── SemanticHead
│   │   ├── ISIBindingSlotAttention
│   │   ├── GraphConstructor
│   │   └── TaskStateModulator
│   ├── osmb.py                     — 场景记忆库
│   │   ├── SceneMemory
│   │   ├── GraphAwareOccGate
│   │   └── memory_read
│   ├── tg_causal.py                — 时序因果推理器
│   │   ├── TemporalGraphNetLayer
│   │   ├── StateTransitionGraphLayer
│   │   ├── OcclusionSourcePredictor
│   │   └── TransitionPredictor
│   └── predictor.py                — 出视预测器
│       ├── PhysicsPriorGenerator
│       ├── PhysicsConditionedResidualField
│       └── compute_heatmap
├── losses/
│   ├── semantic_loss.py
│   ├── causal_loss.py
│   └── rcl_loss.py
├── trainers/
│   ├── phase1_trainer.py
│   ├── phase2_trainer.py
│   └── phase3_trainer.py
├── utils/
│   ├── geometry.py                 — 坐标变换, 匈牙利匹配
│   ├── visualization.py            — 热力图可视化, 图谱可视化
│   └── metrics.py                  — mIoU, top-k acc, NLL 计算
└── tests/
    ├── test_mise.py
    ├── test_osmb.py
    ├── test_tg_causal.py
    └── test_predictor.py
```

---

## 附录：创新点逐项标注

为便于审稿和论文撰写, 将本设计中的创新内容按"创新等级"标注:

### 一级创新 (★ 核心架构创新, 未见文献中同类设计)

| 编号 | 名称 | 对应模块 | 核心主张 |
|------|------|---------|---------|
| N1 | ISI-Binding Slot Attention | MISE (2.3节) | 跨实体交叉注意力维持遮挡 slot 身份, 非标准 slot attn |
| N2 | STGL: State-Transition Graph Layer | TG-Causal (4.2节) | 嵌入可微物理约束矩阵的时序图层, 非 TGAT 直接应用 |
| N3 | PCRF: Physics-Conditioned Residual Field | Predictor (5.2节) | 物理先验+学习残差的可微混合偏移场, 非纯 UNet |

### 二级创新 (★ 网络架构层面创新, 现有技术的非平凡扩展)

| 编号 | 名称 | 对应模块 | 核心主张 |
|------|------|---------|---------|
| N4 | 图谱感知维度级门控 | OSMB (3.2节) | α_occ 从标量到向量的扩展, 且从图结构动态推断 |

### 三级创新 (工程级别创新, 针对本场景的首次组合或改进)

| 编号 | 名称 | 对应模块 | 核心主张 |
|------|------|---------|---------|
| N5 | 三路并行语义头 | MISE (2.2节) | 能量-时序-拓扑三个维度的首次联合监督 |
| N6 | 遮挡源预测头 | TG-Causal (4.3节) | 将全遮挡问题重构为链路预测任务 |
| N7 | 物理先验扇区模型 | Predictor (5.1节) | 可微弹道约束物理模型 |
| N8 | 三阶段渐进训练策略 | 第7节 | 仿真预训→因果微调→实测弱监督 |

---

*本方案文档对应项目申请书中"研究内容(1)+(2)"及"研究方案 1.2.1 + 1.2.2"部分。*  
*模型稀疏重构 (研究内容 3) 和仿真验证 (研究内容 4) 待后续补充。*
