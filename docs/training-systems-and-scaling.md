# 训练系统、显存账本、Scaling Laws 与分布式并行

> 补齐从“写通模型前向”到“把单卡 MFU 拉满、科学设计消融实验、平滑扩展到多卡集群”的系统级方法论。

---

## 一、精确显存账本（单卡 24GB 规划核心）

训练一个参数量为 $\Phi$ 的模型（`bf16` 混合精度 + `fp32` 优化器主权重），静态显存与动态显存拆解如下：

### 1. 静态显存（模型 + 梯度 + 优化器状态）
| 组件 | 标准 AdamW（每参数字节数） | 说明 |
| :--- | :---: | :--- |
| **模型权重（bf16）** | `2 B` | 前向/反向计算使用 |
| **梯度（bf16 / fp32）** | `2 B` 或 `4 B` | 梯度累积建议 fp32 累加防精度损失 |
| **优化器主权重（fp32 master）** | `4 B` | 保持小步长更新不丢失精度 |
| **一阶/二阶动量（m, v, fp32）** | `8 B` | AdamW 每个参数存 `m` 和 `v` 各 4B |
| **静态总计** | **`16–18 B / 参数`** | **150M 模型 ≈ 2.4–2.7 GiB**；**300M 模型 ≈ 4.8–5.4 GiB** |

> **Muon 额外红利**：Muon 仅需维护一阶动量（无二阶方差 `v`），隐藏层 2D 权重的优化器状态显存直接比 AdamW 少 4 B/参数。

### 2. 动态显存（激活值 + Logits，单卡 OOM 真凶）
1. **Transformer 层激活值**：与 `batch_size × seq_len × n_layers × d_model` 成正比。
   - **解法**：**Selective Activation Checkpointing**（仅对 FFN / Attention 块做重算，以 ~25% 额外计算换取 60%–70% 激活显存下降）。
2. **输出 Logits 张量**：`(B, T, V)` 转 `fp32` 计算交叉熵，在 `B=8, T=2048, V=50k` 时单此一项就吃掉 **~6.4 GiB**。
   - **解法**：**Fused Linear Cross-Entropy（Liger-Kernel / Chunked CE）**，彻底消除巨型 logits 物化。

---

## 二、MFU 精确计算与性能 Profiling

### 1. MFU（Model FLOPs Utilization）公式
$$\text{MFU} = \frac{\text{实际每秒有效模型计算量 (Achieved FLOPs/s)}}{\text{GPU 对应精度的理论峰值算力 (Peak TFLOPS)}}$$
- **单步训练 FLOPs 估算**（含前向 + 反向，不含激活重算）：
  $$\text{FLOPs}_{\text{step}} \approx 6 \cdot N_{\text{non-emb}} \cdot B \cdot T + 12 \cdot L \cdot H \cdot d_h \cdot B \cdot T^2$$
  - 第一项 $6ND$ 为所有线性层矩阵乘（前向 $2N$ + 反向 $4N$）；
  - 第二项为 Attention 矩阵乘（短序列占比小，长序列 $T \ge 4096$ 时不可忽略）。
- **单卡参考基线**：Colab L4（`bf16` 峰值 ~121 TFLOPS）稳态 MFU 达到 **40%–50%+** 即属优秀；A100/H100 标杆通常在 **45%–60%**。

### 2. Roofline 模型与瓶颈定位实战
使用 **PyTorch Profiler**（导出 Chrome Trace 在 `ui.perfetto.dev` 查看）或 **NVIDIA Nsight Systems (`nsys`)**，按以下顺序排查掉速元凶：
1. **GPU 利用率出现空白气泡（Gaps）** → CPU 瓶颈（Dataloader 太慢、Python 同步 `.item()`、每步频繁 `torch.cuda.synchronize()`）。
2. **`torch.compile` 未生效或频繁重编译** → 用 `TORCH_LOGS="graph_breaks,recompiles"` 排查 Graph Break 与动态 shape 抖动。
3. **小 kernel 密集碎片化** → 未融合的逐元素操作（Norm/RoPE/激活）卡在 HBM 带宽墙上，需确认 Inductor 已将其融合成大 Triton kernel。
4. **GEMM 吞吐远低于峰值** → 检查隐藏维度、`d_ff`、词表大小是否对齐 `128/256` 倍数，以及 `bf16` 是否被意外回退到 `fp32`。

---

## 三、Scaling Laws 与科学实验方法论

### 1. Chinchilla 最优 vs 现代推理最优（Over-training）
- **Chinchilla Scaling Law (2022)**：给定固定训练算力预算 $C$，最优配比约为 **$D \approx 20 \times N$**（如 150M 模型配 ~3B tokens）。
- **现代推理最优范式（Llama 3 / SmolLM / Qwen）**：Chinchilla 只优化**训练成本**，不考虑部署后数百万次推理的长期成本。因此现代小模型普遍 **Over-training 5×–50×**（例如 135M–360M 模型训 600B–4T tokens），用一次性训练算力换取极小的推理体积与越级智能。

### 2. μP（Maximal Update Parametrization）
- **痛点**：在 20M 小模型上搜出的最优学习率 `lr`，直接用到 300M/1B 模型上往往发散或次优，重搜大模型超参极烧钱。
- **原理**：按网络宽度 $d$ 对输入层、隐藏层、输出层的初始化方差与每层学习率施加严格缩放规则（隐藏层矩阵 `lr ∝ 1/d`，输出层权重缩放 `1/d`），使各层激活变化量 $\Delta h$ 跨宽度保持 $O(1)$ 不变，实现 **“小模型调参，大模型零成本直接复用”**。

### 3. 严谨的消融实验规范（面向 `spark` 方案 B）
- **控制变量原则**：对比 Dense vs MoE 或 GQA vs MLA 时，必须固定 **相同激活 FLOPs（或相同壁钟时间）+ 相同数据流顺序 + 相同随机种子 + 相同词表（或统一用 BPB 评测）**。

---

## 四、NCCL 集合通信与五大分布式并行维度

当单卡走向多卡（4×/8× GPU 乃至千卡集群），核心挑战变为**显存切分与通信隐藏（Overlap）**：

### 1. 四大核心集合通信原语（NCCL）
| 通信原语 | 语义 | 典型应用 |
| :--- | :--- | :--- |
| **AllReduce** | 所有卡求平均/求和并同步给每张卡（= ReduceScatter + AllGather） | DDP 梯度同步、TP 前反向汇总 |
| **AllGather** | 每张卡收集其他卡的分片拼成完整张量 | FSDP/ZeRO-3 前向拉取完整权重 |
| **ReduceScatter** | 求和后按片分摊给各卡（每卡只留 1/N） | FSDP/ZeRO-2/3 反向切分梯度 |
| **All-to-All** | 每张卡向其他每张卡发送不同切片 | **MoE 专家并行（EP）**、Ulysses 长序列并行 |

### 2. 五大分布式并行维度拆解

```mermaid
flowchart TD
    P["分布式 5D 并行体系"] --> DP["1. 数据并行 DP / FSDP2\n切分 Batch + 逐参数切分权重/梯度/优化器\n通信: AllGather + ReduceScatter"]
    P --> TP["2. 张量并行 TP (Megatron)\n行/列切分单层矩阵 (仅限机内 NVLink)\n通信: 每层 2 次 AllReduce"]
    P --> PP["3. 流水线并行 PP\n按层切分到多机 (1F1B / DualPipe)\n通信: 跨机 P2P 激活传递"]
    P --> CP["4. 上下文并行 CP\n切分超长序列 (Ring Attention / Ulysses)\n解决 128K-1M 激活显存墙"]
    P --> EP["5. 专家并行 EP\n不同卡放不同 MoE 专家\n通信: All-to-All 路由分发 (DeepEP)"]
```

- **单机 2–8 卡务实建议**：首选 **PyTorch 原生 FSDP2（`fully_shard`）**，无需引入复杂的 3D 并行配置；只有单层权重放不进单卡时才开启机内 TP，序列超长（≥32k）时开启 CP，大模型 MoE 时开启 EP。
