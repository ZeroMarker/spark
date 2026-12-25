# Spark 新模型侧重方向整理

> **定位**：告别历史包袱，基于 `~/attention` 已验证的从零实现与单卡训练经验，确定 `spark` 仓库的核心主线与技术边界。

---

## 1. 承前启后：从 `attention` 到 `spark`

在已封存的 `ZeroMarker/attention` 中，你已经完整跑通了：
- 从 2017 原论文 Encoder–Decoder 演进到现代 Decoder-only（Pre-RMSNorm、RoPE、SwiGLU、GQA、Flash SDPA、Weight Tying、KV Cache）；
- 从零 Byte-level BPE Tokenizer + `tiktoken` 离线 memmap 分片；
- 单卡 Colab L4 上验证至 **114.1M 参数、39.0% 稳态 MFU** 的完整预训练循环（`bf16` AMP、`torch.compile`、decoupled AdamW、cosine LR、resume、`metrics.jsonl`）。

**重做 `spark` 的核心价值**不是把旧代码再抄一遍，而是：
1. **彻底卸掉历史包袱**：不再兼容 2017 Encoder–Decoder / post-norm / sinusoidal PE，不再用 `EncoderLayer` 兼任 Decoder。
2. **聚焦一条明确主线**：让代码结构、数据管线、评测体系都为同一个目标服务，避免“什么都支持、什么都浅尝辄止”。

---

## 2. 五大侧重方向全景对比

| 方向 | 代表标杆 | 核心关注点 | 单卡 L4 / 24GB 友好度 | 工程复杂度 | 适合的目标 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **一、现代 Dense Decoder-only 标杆** | Qwen3 / Llama 3 / Gemma 3 / SmolLM2 | 架构干净、训练配方极致、完整 Pretrain→SFT→DPO→Eval 闭环 | ⭐⭐⭐⭐⭐ | ⭐⭐ | 训出真正“能用”的自研小模型（100M–500M） |
| **二、稀疏 MoE 架构** | DeepSeek-V3 / Qwen3-MoE / OLMoE | 路由算法、负载均衡、细粒度专家、激活参数效率 | ⭐⭐⭐⭐ | ⭐⭐⭐ | 深入理解现代大模型降本增效核心机制 |
| **三、前沿注意力与长上下文** | DeepSeek MLA / Gemma SWA / Mamba-2 混合 | KV Cache 压缩、线性/混合注意力、长文本外推 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | 专注推理显存优化与架构创新实验 |
| **四、原生多模态 / VLM** | Qwen2.5-VL / PaliGemma / SmolVLM | 视觉编码器对齐、多模态数据打包、图文/视频理解 | ⭐⭐⭐ | ⭐⭐⭐⭐ | 面向实际多模态应用（图文/视频/GUI） |
| **五、训练与系统工程框架** | TorchTitan / Nanotron / modded-nanogpt | 分布式并行、极速吞吐、算子融合、可复现实验平台 | ⭐⭐（需多卡验证） | ⭐⭐⭐⭐⭐ | 偏 Infra / 预训练系统工程与极致性能调优 |

---

## 3. 各方向深度拆解

### 方向一：极致干净的现代 Dense Decoder-only 标杆（推荐作为底座）

**核心理念**：把 2025–2026 最新的 Dense LLM 最佳实践做成一份极简、可读、可直接训出好效果的参考实现。

- **关键升级点（对比旧 `attention`）**：
  - **QK-Norm**（Qwen3 / Gemma 2 标配）：防止大 LR / 深层训练时 attention logits 爆炸。
  - **Document Packing + Block-Diagonal Mask（FlexAttention / Flash varlen）**：彻底解决跨文档污染，不再依赖低效 padding。
  - **现代优化器与调度**：支持 **AdamW** 与 **Muon**（或 WSD: Warmup-Stable-Decay 调度，方便随时断点继续拉长训练）。
  - **完整后训练与评测闭环**：Pretrain → Mid-training（长上下文 YaRN + 高质量数据退火）→ SFT（ChatML，仅算 assistant loss）→ DPO → 接入 `lm-eval` 跑 HellaSwag / ARC / GSM8K。
  - **生态互通**：支持导出为标准 HuggingFace 格式（可直接喂给 vLLM / llama.cpp）。
- **算力门槛**：极友好。100M–300M 模型在单卡 L4 / 4090 上即可做完整 Chinchilla 级别（2B–6B tokens）训练与消融。
- **MVP 里程碑**：`Spark-150M` 在 FineWeb-Edu 上稳定收敛 + Document Packing 无跨文档泄漏 + 导出 HF/GGUF 可本地对话。

---

### 方向二：稀疏 MoE（Mixture of Experts）

**核心理念**：用相同或更低的 FLOPs 换取更大的知识容量，深入现代万亿级模型最核心的架构范式。

- **关键技术栈**：
  - **Fine-grained Experts + Shared Expert**（DeepSeekMoE 范式，如 1 shared + 16~32 routed，top-2/top-4）。
  - **Aux-Loss-Free Load Balancing**（动态 bias 调节路由均衡，替代容易干扰主 loss 的辅助损失）。
  - **Router Z-loss & 路由可观测性**：监控专家利用率、token drop rate、负载均衡熵。
  - **高效 Dispatch**：先用纯 PyTorch `scatter/gather` / `grouped_mm` 实现清晰版，再按需优化。
- **算力门槛**：单卡完全可做小规模验证（如总参 300M / 激活 80M），但**多卡 Expert Parallelism（EP）**需要多卡环境才能验证通信瓶颈。
- **风险与坑点**：小数据量下 MoE 容易过拟合或路由坍塌；纯 PyTorch 循环专家会很慢，需要向量化/grouped GEMM 才能拉高 MFU。
- **MVP 里程碑**：同等激活 FLOPs（如 80M Dense vs 300M-A80M MoE）在相同 token 预算下跑出清晰可见的 Val PPL 优势。

---

### 方向三：前沿注意力与长上下文（MLA / 混合注意力）

**核心理念**：直击标准 GQA 在长上下文和推理时的 KV Cache 瓶颈，做架构层面的深度探索。

- **三条可选子路线**：
  1. **DeepSeek MLA（Multi-Head Latent Attention）**：低秩联合压缩 KV（$c_t^{KV}$）+ Decoupled RoPE + 推理期矩阵吸收（Weight Absorption），把 KV Cache 压到 GQA 的 1/5–1/10。
  2. **Hybrid SWA + Full Attention**（如 Gemma 3 / 3:1 或 5:1 局部滑动窗口 + 全局注意力 + NoPE/RoPE 混合）。
  3. **Hybrid Linear Attention + Attention**（如 Gated DeltaNet / Mamba-2 与标准 Attention 交替层）。
- **算力门槛**：单卡 L4 非常友好，因为核心验证点是 **同参量下的 PPL 曲线 + 长上下文（4k→32k）显存/吞吐基准**。
- **风险与坑点**：MLA 的矩阵吸收与数值等价性（训练态 vs 推理吸收态）非常考验细节；自定义线性注意力若无 Triton kernel，训练速度会明显落后于 FlashAttention。
- **MVP 里程碑**：实现 `Spark-MLA`，严格单测验证“训练路径 = 缓存路径 = 权重吸收推理路径”数值一致，并给出 KV Cache 显存与 PPL 对比报告。

---

### 方向四：原生多模态 / VLM（`Spark-VL`）

**核心理念**：跳过纯文本红海，把文本底座与视觉/视频输入打通，走向真实感知与交互。

- **关键技术栈**：
  - **模块化 VLM（务实）**：冻结/微调现成 ViT（如 SigLIP2）+ MLP/Pixel-Shuffle Projector + Spark LLM，支持动态分辨率（AnyRes / NaViT 风格）与 2D/M-RoPE。
  - **原生早融合（前沿）**：直接把图像 patch / 离散 VQ-tokens 与文本 token 统一进同一条自回归序列。
- **算力门槛**：偏高。多模态对齐需要百万级图文对 + 两到三阶段训练（Align → Pretrain → Visual SFT），单卡 L4 更适合做 **轻量级小模型（300M–1B）或复用开源 LLM 底座做对齐实验**，不太适合从零同时预训练语言+视觉。
- **风险与坑点**：数据工程占比 > 70%（图文配对、分辨率切块、多图/视频帧采样、数据清洗），容易偏离“重新实现模型本身”的初衷。

---

### 方向五：偏训练与系统工程框架（Mini TorchTitan / Speedrun）

**核心理念**：不追求发明新层，而追求把 **MFU、显存利用率、扩展性、训练速度** 压榨到极致（参考 `modded-nanogpt` / `torchtitan`）。

- **关键技术栈**：
  - `torch.compile` 深度适配（零 graph break）、FlexAttention、FP8（Hopper/Ada）、Liger-Kernel / Triton 融合算子（Fused CrossEntropy、Fused RMSNorm/RoPE）。
  - 分布式：DDP → FSDP2（`fully_shard`）→ Tensor Parallel / Context Parallel。
  - 工程化：Hydra/YAML 配置管理、确定性流式 Dataloader、异步 Checkpoint、自动化吞吐与显存 Profiler。
- **算力门槛**：单卡可以做 `modded-nanogpt` 式的极速单卡优化（把 L4 MFU 从 39% 推向 50%+），但分布式并行必须有多卡环境才能真实落测。

---

## 4. 务实组合路线建议

考虑到你在 `attention` 上已经打下了扎实基础，同时主要算力以单卡/云端按需 GPU 为主，推荐采用 **“干净底座 + 单一鲜明特色”** 的策略，避免贪大求全：

```mermaid
flowchart LR
    A["Spark Core\n极简现代 Dense 底座\n(QK-Norm + Packing + WSD/Muon)"] --> B{"选择一个主攻特色"}
    B --> C["路线 A: 完整小模型闭环\nPretrain -> SFT -> DPO -> HF/vLLM"]
    B --> D["路线 B: 架构前沿实验场\n插拔式 MLA / MoE / Hybrid 严格同算力对比"]
    B --> E["路线 C: 极致单卡性能\nFlexAttention + Triton融合 + 极限 MFU"]
```

### 三套可直接落地的方案

1. **方案 A（最稳、最完整）：`Spark` = 现代 Dense 小模型全链路（Pretrain → Post-train → Deploy）**
   - 架构干净（RoPE + RMSNorm + QK-Norm + SwiGLU + GQA + Document Packing），不引入复杂变体。
   - 把精力花在 `attention` 没走完的 Phase 2–4：**数据配比、WSD/Muon 训练、SFT + DPO、标准 Benchmark 评测、导出 HF/GGUF 本地推理**。
   - **收益**：真正拥有一个自己从零训出来、能聊天、有评测分数的 `Spark-150M / 300M`。

2. **方案 B（技术深度最高）：`Spark` = 现代架构实验室（Dense + 深度革新 + MLA + MoE 统一基准）**
   - 用同一套极简、零冗余的训练与数据管线，把 **深度连接**（标准残差 vs **Block AttnRes** / **Looped Core**）、**Attention**（GQA / MLA / SWA / NSA / Gated DeltaNet-2）和 **MLP**（SwiGLU / DeepSeekMoE）做成清晰可插拔模块。
   - 固定 100M–200M 激活参数、固定数据集和 token 预算，产出硬核的 **同算力架构对比实验报告**。
   - **收益**：对 2025–2026 主流大模型核心技术（Block AttnRes、Looped 隐空间推理、MLA、Aux-loss-free MoE、QK-Norm）形成源码级掌控。

3. **方案 C（工程/性能导向）：`Spark` = 极速单卡/多卡训练引擎（类 `modded-nanogpt`）**
   - 以“达到目标 Val Loss（如 FineWeb-Edu 3.28）所需的最少壁钟时间 / 最少算力成本”为唯一北极星指标。
   - 深入 FlexAttention、Muon、Triton 融合算子、`torch.compile` 调优与 FSDP2。

---

## 5. 拍板前的 4 个问题

决定 `spark` 的第一行代码怎么写之前，只需要确认以下 4 点：

1. **算力条件**：后续主要在 **单卡（Colab L4 / 消费级单卡）** 上跑，还是会租用 **多卡（4×/8× GPU）**？
2. **核心动机**：更想 **训出一个真正能对话/有跑分的自研小模型（方案 A）**，还是更想 **亲手拆解并验证 MLA / MoE 等前沿架构（方案 B）**，或是 **卷极致 MFU 与训练系统（方案 C）**？
3. **生态兼容**：是否希望模型权重能直接转换并运行在 **HuggingFace Transformers / vLLM / llama.cpp** 上？
4. **首期节奏**：第一个里程碑打算投入多少算力/时间（例如 1–2 周内完成最小闭环）？
