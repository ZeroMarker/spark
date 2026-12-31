# Spark 探索性 Toy Lab 实验设计：自适应深度、重整化记忆与双曲残差流

本文承接 [潜在新理论与下一代技术探索](next-gen-theories-and-tech.md) 与 [Spark 系统架构设计](architecture.md)，将其中 **Tier 1（单卡 / Colab 立即可证伪）** 的三个新方向收敛为严格对齐 Spark 四轴插件边界的 **最小可证伪实验（Toy Labs）**。

> 与 [Looped / MLA / MoE 正式实验计划](looped-mla-moe.md) 的区别：正式实验面向 100M 级真实语料 BPB 评测；本文的 Toy Lab 面向**微型合成推理任务（100K–500K 参数，单卡 T4 分钟级闭环）**，先快速证伪核心机制假设，确认有效后再升格进入 100M 正式矩阵。

---

## 总览：三个探索性 Toy Lab 对照表

| Toy Lab | 涉及实验轴 | 核心问题 | 合成基准任务 | 当前状态 |
|---|---|---|---|---|
| [Toy Lab A](#toy-lab-a) | `recurrence × residual` | 跨迭代 AttnRes + 动态停机能否按难度分化计算步数并加速组合推理？ | 1-hop Easy + 3-hop 指针追踪 Hard | **已实现 + T4 实测完成** |
| [Toy Lab B](#toy-lab-b) | `mixer` | 局部细粒度 + 重整化多尺度粗粒化记忆能否在极低缓存下超越局部窗口注意力？ | 远距宏观主题汇总 + 局部精确键值对回溯 | **已完成 Kaggle T4 对照，未达标** |
| [Toy Lab C](#toy-lab-c) | `residual` | 双曲/混合曲率残差流能否在极低维度（`d_model=32/64`）下显著提升树状层级推理？ | 随机二叉树 LCA / AST 路径追踪 | **已完成 Kaggle T4 对照，未达标** |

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

<a id="toy-lab-a-plus"></a>
### Toy Lab A+｜步数惩罚线性 Warmup

实验只调整期望步数惩罚，保持 KL 权重为 0.01、几何先验参数为 0.5、AttnRes 初始偏置为 2。第 1–600 步权重为零，第 601–1500 步按 `0.01 × (step − 600) / 900` 递增，此后保持 0.01。两个调度参数都默认为 0，省略时沿用固定惩罚。

以下命令用单点扫描只训练 `adaptive_looped + block_attnres`。在同一设备上去掉两个调度参数并另存结果即可运行固定惩罚对照。Colab 第 4a 节直接复用第 3 节的对照组。

```bash
python -m scripts.toy_adaptive_attnres \
  --mode sweep --ponder-weights 0.01 --prior-ps 0.5 \
  --steps 1500 --batch-size 128 --d-model 128 --d-ff 256 \
  --step-cost-delay 600 --step-cost-warmup 900 \
  --output-json results_a_plus.json
```

以最后一步同一批 512 条样本为准，检查 Easy 和 Hard 准确率是否均达到 99%，且期望步数差（Hard − Easy）是否大于零。这里的步数是停机分布的期望值，实际运行时未启用硬早停。

#### Kaggle Tesla T4 实测（PyTorch 2.11.0+cu130，seed 42）

| 训练步数与原始记录 | Easy 准确率 | Hard 准确率 | Easy 期望步数 | Hard 期望步数 | Hard − Easy | 同时达标 |
|---|---:|---:|---:|---:|---:|---|
| [1500](../results/kaggle_t4/toy_a_plus.json) | 100.00% | 93.36% | 1.309 | 1.434 | +0.125 | 否 |
| [2500](../results/kaggle_t4/toy_a_plus_2500.json) | 100.00% | 100.00% | 1.260 | 1.513 | +0.253 | 是 |

两次训练均从头开始。延长训练时将命令改为 `--steps 2500`，最后 1000 步保持惩罚权重 0.01。每 50 步评估一次，首次同时达标出现在第 1950 步，最后 4 次评估均达标。本次使用同一个随机种子，不能据此判断跨种子稳定性或实际推理加速幅度。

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

### 实现与复现

[注意力实现](../spark/modules/mixer/rg_memory.py)复用 GQA 的投影、QK-Norm 和 RoPE。默认 `rg_window_size=32`、`rg_block_size=4`。窗口外不足 4 个 token 时暂留原始 KV，凑齐后通过 RMSNorm 和线性路由器生成 softmax 权重，递归池化 K/V。每个高层保留至多 3 个节点。缓存另存绝对长度以维持 RoPE 位置。

展开版用跨头平均后的 Q、K 点积选出最多两个可见父节点，用各自的 4 个直接子节点替换它们。深层节点的子节点仍是摘要，无法恢复任意原始 token。训练使用稠密因果掩码，解码使用有界 FIFO 张量，每次复制保留的尾部，尚未优化为原地环形写入。当前只支持每行一条序列，遇到外部掩码会报错。缓存比例按最后一个位置后的常驻 KV 槽位计算，包含所有备用子节点，不代表训练峰值内存或延迟。

[回归测试](../tests/test_rg_memory.py)覆盖逐 token 与不规则分块解码、跨块因果性、Top-2 替换、实际张量存储、路由器梯度及 `torch.compile(fullgraph=True, backend="eager")`。短序列共享参数时与 GQA 输出一致。

[基准脚本](../scripts/toy_rg_memory.py)使用 16 个块，每块首位为四分类标签，随机位置放置唯一键及紧随的四分类值。第 257 位预测全局众数（平票随机选取），第 258 位根据键检索最早三个块之一的值。四组均用两层、宽度 32、两个查询头、一个 KV 头、AdamW、学习率 0.003、batch 8 和 seed 42，按相同顺序生成样本。每轮评估 512 条新序列。RG 的路由器多出 64 个参数，稠密掩码实现的实际计算量也更高。

```bash
python -m scripts.toy_rg_memory --output-json toy_rg.json
python -m scripts.toy_rg_memory --four-choice --steps 1000 --output-json toy_rg_choice.json
```

[T4 首轮 300 步](../results/kaggle_t4/toy_rg.json)在整个词表上预测，四组的宏观和检索准确率均为 24.41% 和 23.83%。第二轮改用各查询的四个合法答案计算交叉熵与准确率，并增加训练步数。两个条件同时改变，因此只比较同一轮内的模型。

### Kaggle Tesla T4 四选一对照（[1000 步原始记录](../results/kaggle_t4/toy_rg_choice.json)）

| 模型 | 参数量 | 每层 KV 槽位 | 缓存占比 | 宏观准确率 | 远距检索准确率 |
|---|---:|---:|---:|---:|---:|
| `gqa` | 19680 | 258 | 100.00% | 66.41% | 28.71% |
| `gqa_sliding_window` | 19680 | 32 | 12.40% | 24.41% | 26.95% |
| `rg_memory` | 19744 | 39 | 15.12% | 24.41% | 25.59% |
| `rg_memory_unfold` | 19744 | 59 | 22.87% | 24.41% | 23.63% |

**未达到联合目标。** Top-2 的 59 个槽位包括 34 个原始 KV、5 个粗粒节点及 20 个备用子节点。缓存占比符合要求。相比滑动窗口，宏观准确率持平，远距检索下降 3.32 个百分点。全注意力的宏观准确率达到 66.41%，远距检索仍接近随机水平。后续应先让全注意力可靠学会检索，再评估展开策略。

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

### 实现与实验设置

[双曲残差实现](../spark/modules/residual/hyperbolic.py)在单位球坐标中计算。第二支先乘 $\sqrt c$，做指数映射与 Möbius 加法，再经对数映射并除以 $\sqrt c$。球内半径限制为 0.999。每个注意力和 FFN 残差各自学习一个曲率参数，初值为 $-0.1$。欧氏对照仅对后半通道的增量做逐元素 tanh。[单测](../tests/test_hyperbolic.py)覆盖 BF16 边界、近零曲率、从边表独立重建标签、两种堆叠的梯度、逐 token 缓存等价与整图编译。

[实验脚本](../scripts/toy_tree_lca.py)交替训练 5 层和 6 层满二叉树，根节点计作第 1 层。树形固定，每条样本独立打乱节点编号与有向边顺序。随机选择两个不同节点，末尾两个标记分别预测最近公共祖先编号和节点深度差的绝对值。两个任务分别在合法答案中计算交叉熵，损失等权相加。

每组使用两层 Transformer、4 个查询头、2 个 KV 头、FFN 宽度为模型宽度的两倍、AdamW 学习率 0.003、batch 8、seed 42，训练 300 步。每种树深各评估 512 条新样本。各模型在同一设备上使用相同数据。原始记录含各任务准确率、联合准确率、参数量和最终曲率。

```bash
python -m scripts.toy_tree_lca --output-json toy_tree_lca.json
```

另提供 [Colab 复现实验入口](../notebooks/colab_toy_tree_lca.ipynb)。运行前须确保 Colab 工作目录已有包含本次改动的 Spark 源码。

### LCA 准确率实测

原始数据见 [Kaggle Tesla T4](../results/kaggle_t4/toy_tree_lca.json)。根节点基线从边表中找出唯一没有父节点的节点，对所有查询都预测该节点。

| 设备 | 宽度 | 树层数 | 标准残差 | Block AttnRes | 欧氏 tanh | 混合曲率 | 根节点基线 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T4 | 24 | 5 | 4.30% | 2.54% | 4.30% | 4.10% | 53.32% |
| T4 | 24 | 6 | 2.15% | 2.15% | 1.37% | 2.15% | 52.54% |
| T4 | 32 | 5 | 2.54% | 4.10% | 4.30% | 4.10% | 53.32% |
| T4 | 32 | 6 | 1.95% | 2.15% | 2.15% | 2.34% | 52.54% |
| T4 | 48 | 5 | 4.10% | 4.10% | 4.30% | 2.54% | 53.32% |
| T4 | 48 | 6 | 2.34% | 2.15% | 1.37% | 1.95% | 52.54% |
| T4 | 64 | 5 | 4.10% | 4.10% | 4.10% | 2.54% | 53.32% |
| T4 | 64 | 6 | 2.34% | 2.15% | 2.15% | 2.15% | 52.54% |

**本轮未验证双曲优势。** T4 在宽度 32、6 层树上，混合曲率答对 12/512，标准残差与欧氏 tanh 分别答对 10/512 和 11/512。与较强对照只差 1 题。T4 所有配置的深度差准确率相同，5 层为 34.18%，6 层为 33.98%。

四种模型的 LCA 准确率均接近均匀随机猜测（5 层 3.23%，6 层 1.59%），远低于根节点基线。未观察到低维同时提高 10 个百分点的结果，在接近随机水平时也无法据此推断等效宽度减少。仅用单种子、300 步和固定树形，尚不能判定双曲几何对充分训练的模型是否有效。建议先验证模型能从边表找出根节点，再测非根 LCA。

---

后续研究见[单卡 GPU 研究扩展](gpu-research-roadmap.md)，涵盖 A++、B+、C+ 和八项新实验。

## 4. 统一实验记录规范

A+、B、C 的五份报告来自[同一批 Kaggle 私有 GPU 任务](https://www.kaggle.com/code/markchen77/spark-gpu-labs-20261230)，实测设备为 Tesla T4，CUDA 13.0。

所有实验必须使用 CUDA GPU。优先 Kaggle 私有 GPU 任务，失败时使用 Colab T4。无可用 GPU 时停止，禁止回退到 CPU。新实验必须遵循[项目规范](../AGENTS.md)。

1. 训练和评估入口调用 `require_gpu()`，使用返回的设备创建数据并加载模型。提供对应回归测试，覆盖梯度有限性、KV 缓存等价性与整图编译。
2. 提供可复现的命令。用 `gpu_metadata()` 记录实际设备、GPU 型号、PyTorch 与 CUDA 版本，附上关键参数、种子、样本数和评估指标。仅将 GPU 原始 JSON 存入对应的 `results/kaggle_t4/` 或 `results/colab_t4/` 等平台目录。
3. 核对实测数据后更新表格和待办，注明假设是否达标。历史 CPU 记录不参与实验对照和结论。
