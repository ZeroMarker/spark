# Spark 探索性 Toy Lab 实验设计：自适应深度、重整化记忆与双曲残差流

本文承接 [潜在新理论与下一代技术探索](next-gen-theories-and-tech.md) 与 [Spark 系统架构设计](architecture.md)，将其中 **Tier 1（单卡 / Colab 立即可证伪）** 的三个新方向收敛为严格对齐 Spark 四轴插件边界的 **最小可证伪实验（Toy Labs）**。

> 与 [Looped / MLA / MoE 正式实验计划](looped-mla-moe.md) 的区别：正式实验面向 100M 级真实语料 BPB 评测；本文的 Toy Lab 面向**微型合成推理任务（100K–500K 参数，单卡 T4 分钟级闭环）**，先快速证伪核心机制假设，确认有效后再升格进入 100M 正式矩阵。

---

## 总览：三个探索性 Toy Lab 对照表

| Toy Lab | 涉及实验轴 | 核心问题 | 合成基准任务 | 当前状态 |
|---|---|---|---|---|
| [Toy Lab A](#toy-lab-a) | `recurrence × residual` | 跨迭代 AttnRes + 动态停机能否按难度分化计算步数并加速组合推理？ | 1-hop Easy + 3-hop 指针追踪 Hard | **已实现 + T4 实测完成** |
| [Toy Lab B](#toy-lab-b) | `mixer` | 局部细粒度 + 重整化多尺度粗粒化记忆能否在极低缓存下超越局部窗口注意力？ | 远距宏观主题汇总 + 局部精确键值对回溯 | **实验设计就绪（待实现）** |
| [Toy Lab C](#toy-lab-c) | `residual` | 双曲/混合曲率残差流能否在极低维度（`d_model=32/64`）下显著提升树状层级推理？ | 随机二叉树 LCA / AST 路径追踪 | **实验设计就绪（待实现）** |

---

<a id="toy-lab-a"></a>
## 1. Toy Lab A｜动态停机 + 跨迭代 AttnRes（已完成并实测）

### 研究假设
1. 在参数量近乎不变的前提下，共享核心循环执行（`AdaptiveLoopedStack`）叠加跨迭代深度注意力（`BlockAttnRes`），应显著加速多跳组合推理的收敛并降低最终 Loss。
2. 结合 PonderNet KL 分布正则与线性期望步数惩罚（`halt_step_cost_weight`），模型应对 1-hop 简单查询自动早停、对 3-hop 困难查询分配更多循环步数。

### 已落地实现
- **Residual 插件**：[attnres.py](../spark/modules/residual/attnres.py)（注册 `block_attnres`，含可学习 `current_bias` 防止浅层非循环堆叠被均匀平均稀释）。
- **Recurrence 插件**：[adaptive_looped.py](../spark/modules/recurrence/adaptive_looped.py)（注册 `adaptive_looped`，支持跨迭代 AttnRes、PonderNet KL、线性期望步数惩罚与推理期硬早停），以及 [unrolled.py](../spark/modules/recurrence/unrolled.py) 的块级 `BlockAttnRes` 支持。
- **验证与运行入口**：[test_adaptive_attnres.py](../tests/test_adaptive_attnres.py)（全量 16/16 单测通过，含 KV Cache 精确等价与 `torch.compile(fullgraph=True)` 零 graph break）、[toy_adaptive_attnres.py](../scripts/toy_adaptive_attnres.py)、[colab_toy_adaptive_attnres.ipynb](../notebooks/colab_toy_adaptive_attnres.ipynb)。

### Colab Tesla T4 实测结果（1500 steps, batch 128, `d_model=128`, ~445K 非词表参数）

原始记录见 [results_ablation.json](../results/colab_t4/results_ablation.json)、[results_ablation_v2.json](../results/colab_t4/results_ablation_v2.json) 与 [results_sweep.json](../results/colab_t4/results_sweep.json)。

| Variant | v1 (`bias=0, cost=0`) HardAcc / Loss / Steps(E/H) | v2 (`bias=2.0, cost=0.01`) HardAcc / Loss / Steps(E/H) | 关键发现 |
|---|---|---|---|
| `unrolled + standard` | `97.3%` / `0.046` / n/a | `97.3%` / `0.05` / n/a | 稳定基线 |
| `unrolled + block_attnres` | `75.0%` / `0.361` / n/a | **`98.8%` / `0.01` / n/a** | `current_bias=2.0` 彻底消除浅层稀释，反超基线 |
| `adaptive_looped + standard` | `99.0%` / `0.044` / `1.26 / 1.73` | **`98.8%` / `0.03` / `1.11 / 1.49`** | 稳定正向分化，Easy 几乎 1 步停机 |
| `adaptive_looped + block_attnres` | **`99.2%` / `0.015`** / `2.09 / 1.25` | `64.3%` / `0.47` / `1.04 / 1.38` | v1 收敛最快但过相变后出现深度专家反转；v2 恢复正向分化但过早受步数惩罚压制 |

### 后续微调假设（待跑）
- 给 `halt_step_cost_weight` 加入线性 Warmup（例如前 600 步为 `0`，后 900 步线性升至 `0.01`）：先让 `adaptive_looped + block_attnres` 充分完成 3-hop 组合相变，再压缩 Easy token 的多余步数，检验能否同时兼得 `99%+` 准确率与显著的正向步数差。

---

<a id="toy-lab-b"></a>
## 2. Toy Lab B｜重整化群多尺度粗粒化记忆（`mixer` 轴）

### 核心问题
当序列长度远超局部滑动窗口时，如何在**不保留全量 $O(N)$ 细粒度 KV Cache** 的前提下，同时保留“长程宏观结构感知”与“必要时的精确局部细节检索”？

### 架构设计（`RGMemoryAttention`）
在 `MIXER_REGISTRY` 中新增插件 `rg_memory`，每层将历史 KV 组织为两级（或多级）重整化尺度：

```text
历史 Token 序列 [0 ... t]
  ├── 细粒度局部窗口（最近 W 个 token）：原始完整 K/V
  └── 远期粗粒化树（0 ... t-W）：
        Level 1（块大小 B=4）：通过可微门控加权池化 (RMSNorm + Router) 折叠为 1 个粗粒化 KV 节点
        Level 2（块大小 B^2=16）：继续由 Level 1 节点递归重整化为更宏观 KV 节点
  └── 反向展开（可选 Top-k Unfolding）：
        若查询对某粗粒化节点的注意力权重超过阈值/Top-k，则展开其子块细粒度 K/V 参与精算
```

- **与 NSA / MoBA 的核心差异**：NSA/MoBA 的压缩分支是单层平铺平均池化，而 `rg_memory` 采用**多尺度金字塔重整化 + 门控语义加权折叠**，不同距离的历史自动落入不同粗粒化尺度（近密远疏，总缓存复杂度 $O(W + \log_B N)$）。

### 合成基准与对照矩阵
- **任务设计（Multi-Scale Recall + Summary）**：
  - 长度 `L = 256` 的序列分为 16 个语义块（每块 16 tokens），每块内埋入 1 个“块级奇偶/主类别标签”以及随机分布的精确 `(key, value)` 对；
  - 序列末尾包含两类查询：
    1. **宏观聚合查询**：统计前 16 个块的全局主类别众数（需要跨全序列低频语义，检验粗粒化节点有效性）；
    2. **远距针孔查询**：精确检索第 1–3 块中的某个 `(key, value)`（检验 Top-k 反向展开是否保留高频细节）。
- **对照组（对齐单层计算量与参数量）**：
  1. `gqa`（全注意力上界，缓存 $O(N)$）
  2. `gqa_sliding_window`（纯局部窗口 $W=32$ 下界）
  3. `rg_memory`（无反向展开，纯多尺度重整化，缓存 $O(W + \log_B N)$）
  4. `rg_memory_unfold`（多尺度重整化 + Top-2 块反向展开）

### 实现与验证清单
1. 先用静态 causal mask 实现可微多尺度重整化训练路径，保证 `torch.compile(fullgraph=True)` 零 graph break；
2. 增量推理路径中维护环形细粒度缓冲 + 块满触发折叠的粗粒化缓存，通过 `test_kv_cache_equiv` 风格测试（允许因块边界量化产生的明确文档化差异，或在块对齐前缀下验证逐位等价）；
3. **证伪标准**：在缓存压缩至全注意力的 $\le 35\%$ 时，`rg_memory_unfold` 必须在宏观查询和远距针孔查询上同时显著优于 `gqa_sliding_window`（准确率差 $\ge +25\%$），且逼近全注意力上界。

---

<a id="toy-lab-c"></a>
## 3. Toy Lab C｜双曲 / 混合曲率残差流（`residual` 轴）

### 核心问题
欧氏残差流 $x_{l+1} = x_l + f(x_l)$ 在低维度下嵌入指数增长的树状层级结构（代码 AST、逻辑推理树、知识本体）时存在严重失真。将残差流映射到**负曲率双曲空间（Poincaré Ball）或欧氏+双曲混合曲率流形**，能否在极低 `d_model`（如 `32` / `64`）下以更少参数完成深度树状推理？

### 架构设计（`HyperbolicResidual`）
在 `RESIDUAL_REGISTRY` 中新增插件 `hyperbolic_mix`（与 `UnrolledStack` 和 `AdaptiveLoopedStack` 完全正交）：

- **双通道混合曲率拆分**（避免纯双曲带来的数值爆炸与优化困难）：
  - 将隐藏向量 $x \in \mathbb{R}^{d}$ 沿通道切分为欧氏分量 $x_E \in \mathbb{R}^{d/2}$ 与双曲分量 $x_H \in \mathbb{R}^{d/2}$；
  - 欧氏分支走标准残差：$x_E' = x_E + \Delta_E$；
  - 双曲分支以可学习负曲率 $-c$（$c = \text{softplus}(\gamma) > 0$，初始化为较小值如 `0.1` 使初期平滑接近欧氏空间）在 Poincaré Ball $\mathbb{B}_c^{d/2}$ 上执行 **Möbius 加法 / 切空间指数-对数映射（Exp/Log Map）**：
    $$u = \text{clip}_{\|u\| < 1/\sqrt{c} - \epsilon}\!\left(\exp_0^c(x_H)\right), \quad v = \text{clip}\!\left(\exp_0^c(\Delta_H)\right)$$
    $$x_H' = \log_0^c\!\left(u \oplus_c v\right)$$
  - 所有双曲映射内部强制 `float32` 计算（参考 [norm.py](../spark/core/norm.py) 的 FP32 精度约束），输出再转回原 dtype。

### 合成基准与对照矩阵
- **任务设计（Deep Tree LCA & Path Tracing）**：
  - 每个样本编码一棵随机生成的深度 $D=5$ 或 $6$ 的二叉树（31–63 个节点，边表序列输入）；
  - 末尾给定一对查询节点 `(u, v)`，要求预测它们的**最近公共祖先（LCA）**及**路径深度差**。
- **对照组（维度扫描）**：
  - 在 `d_model ∈ {24, 32, 48, 64}` 上对比：
    1. `standard`（纯欧氏残差流）
    2. `block_attnres`（欧氏深度注意力残差）
    3. `hyperbolic_mix`（欧氏 + Poincaré Ball 混合曲率残差）

### 数值风险与容易误判的地方
1. **边界梯度爆炸**：当 $\|u\| \to 1/\sqrt{c}$ 时，双曲距离与梯度趋于无穷。必须实施严格的范数平滑裁剪（`max_norm = (1 - 1e-3) / sqrt(c)`）并在单测中验证 BF16 下梯度全程有限。
2. **伪收益陷阱**：双曲分支引入了额外非线性（`tanh` / `atanh`）。为避免把“额外非线性带来的容量增益”误判为“双曲几何增益”，必须增加一个对照：`euclidean_tanh`（同结构但固定 $c \to 0$ 的纯欧氏 `tanh` 门控残差）。
3. **证伪标准**：只有在极低维度（`d_model = 24 / 32`）下，`hyperbolic_mix` 同时显著超越 `standard` 和 `euclidean_tanh`（LCA 准确率提升 $\ge +10\%$ 或同等准确率所需 `d_model` 降低 $\ge 25\%$），且随着树深度增加优势扩大，才算验证双曲几何的有效性。

---

## 4. 统一实验记录规范

每个 Toy Lab 完成后，均需满足以下退出条件方可归档：
1. 在 `tests/` 中新增对应单测，通过全部 Lab Invariants（梯度有限、KV Cache 精确等价、`torch.compile(fullgraph=True)` 零 graph break）；
2. 提供可复现的一键脚本（`scripts/toy_*.py`）与 Colab GPU 运行记录（导出 JSON 存至 `results/colab_t4/`）；
3. 在本文对应章节补齐实测表格，明确记录**哪些假设被证实、哪些被证伪**，避免只报喜不报忧。
