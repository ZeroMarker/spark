# Spark 技术路线与核心选型分析

> 承接 [方向整理与路线对比](directions.md)、[现代 LLM 关键技术拆解](key-technologies.md) 与 [2025–2026 前沿新技术追踪](frontier-2025-2026.md)，本文把宏观路线拆解为 **骨干与深度连接、注意力、FFN/MoE、数据与分词、优化器与配方、算子与并行、后训练与评测、量化与推理兼容** 8 个维度的具体技术选型与权衡，作为 `spark` 正式立项和写第一行代码前的最新决策手册（2026 版）。

---

## 一、模型骨干、归一化与深度连接选型

| 维度 | 可选方案 | 优点 | 缺点 / 成本 | 推荐度与适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **归一化类型** | **RMSNorm**（fp32 计算） | 无均值计算、更快、现代 LLM 绝对主流 | — | **默认必选** |
| **归一化位置** | **Pre-Norm** | 深层梯度极稳定，无需复杂 warmup | 深层存在 PreNorm Dilution（浅层信号被稀释） | **默认首选**（Llama 3 / Qwen3 / DeepSeek） |
| | **Pre+Post Norm**（Gemma 2/3） | 抑制残差流幅值增长，大 LR 更稳 | 每层多 2 次 norm 开销 | 深度 > 32 层或激进 LR 时考虑 |
| **深度残差连接（2026 新）** | **标准固定残差**（`x + f(x)`） | 零额外开销、100% 兼容 HF/vLLM/GGUF | 深层幅值增长与早期表示稀释 | **方案 A（强生态兼容）默认** |
| | **Block AttnRes**（Kimi, 2026.03） | Block 内标准残差、Block 间用 Softmax Attention 动态聚合前序层；**<4% 开销换 ~1.25× 等效算力** | 需自定义 HF 包装类（不直接兼容原生 Llama 权重） | **方案 B 强烈推荐即插即用实验** |
| **深度参数组织（2026 新）** | **独立层堆叠** | 标准范式、吞吐与 KV 管理最简单 | 加深必须线性增加参数量 | **默认首选** |
| | **Looped Transformer**（Ouro 范式） | 共享核心块循环 $T$ 次，用算力换参数实现**隐空间深度推理** | 循环 $T$ 次增加单步延迟与激活/KV 显存 | **方案 B 极小参数（50M–150M）越级推理实验首选** |
| **Attention 稳定性** | **QK-Norm**（先 QK-Norm 再 RoPE） | 显著抑制 attention logits 尖峰，大 LR / Muon / 长训极稳 | 极小额外算力，与 MLA 需特殊适配 | **Dense 路线强烈推荐**（Qwen3 / Gemma 3 标配） |
| | **Logit Soft-Capping / Z-Loss** | 防止 softmax 溢出与 loss spike | Soft-capping 与部分 Flash kernel 不兼容 | Z-Loss 实现极简（1 行代码），可作为可选开关 |
| **词表权重共享** | **Weight Tying**（`emb == lm_head`） | `< 500M` 模型可省 15%–35% 参数与显存 | 大模型（> 1B）略微限制表示上限 | **< 500M 默认开启**；≥ 1B 可关闭 |
| **训练目标** | **Next-Token Prediction (NTP)** | 简单成熟、零额外头开销 | 单步预测，无自带投机草稿头 | **默认必选** |
| | **NTP + MTP（Multi-Token Prediction）** | 增强主干表征，并在推理期免费提供高质量投机解码草稿头 | 训练多 1–2 个轻量预测头开销 | **方案 A/B 进阶可选**（DeepSeek-V3 范式） |
| **参数初始化** | **残差缩放正态初始化**（`0.02 / √(2L)`） | 简单可靠，已被 `attention` 验证 | 跨尺寸迁移超参需重新调 LR | **默认首选** |
| | **μP（Maximal Update Parametrization）** | 20M 小模型调好的 LR 可零成本直接迁移到 300M+ | 需严格区分输入/隐藏/输出层的 init 与 LR 缩放 | 做多尺寸 scaling law 实验时推荐 |

---

## 二、注意力机制与位置编码选型

### 2.1 注意力架构对比

| 架构 | KV Cache 占用 | 实现复杂度 | 推理/长文本特点 | 适合路线 |
| :--- | :--- | :---: | :--- | :--- |
| **GQA**（Grouped-Query Attention） | 中（`1/4 ~ 1/8` of MHA） | 低 | 生态最成熟，PyTorch SDPA / vLLM / llama.cpp 原生全支持 | **方案 A（Dense 标杆）默认首选** |
| **MLA**（Multi-Head Latent Attention） | 极低（`1/5 ~ 1/10` of GQA） | 中高 | 低秩压缩 KV + Decoupled RoPE；需实现训练态与推理吸收态等价 | **方案 B（架构实验）核心亮点** |
| **Hybrid SWA + Full**（如 3:1 / 5:1 局部+全局） | 低（仅全局层随长度线性增长） | 低中 | 极简的长上下文省显存方案，配合 FlexAttention 很好写 | 方案 A 长上下文进阶 / 方案 B |
| **原生稀疏注意力（NSA / MoBA）**（2025–2026 新） | 低（块压缩 + Top-K 动态路由） | 中高 | 端到端硬件对齐稀疏，避免推理期事后裁 KV 的分布失配；可用 FlexAttention 做原型 | **方案 B 长上下文前沿实验** |
| **Hybrid Linear Attention（Gated DeltaNet-2 / Kimi Linear）** | 极低（$O(1)$ 常数矩阵态） | 高 | 解耦擦除/写入门控，长文检索（RULER）已追平 Full Attention；需 Triton/FLA 内核提速 | 深度架构探索（方案 B 后期） |

### 2.2 位置编码对比

- **RoPE（标准标配）**：
  - 建议将 `rope_theta` 提高至 `100_000` 或 `500_000`（而非早期 `10_000`），为后续长上下文外推预留空间。
  - **精度细节**：`cos/sin` 缓存与旋转计算务必保持 `fp32`（你在 `attention` 中已验证并修复过这一点）。
- **YaRN / NTK-Aware Scaling**：用于 Mid-training 阶段将 2k/4k 上下文扩展到 16k/32k，改动极小。
- **NoPE 混合（iRoPE / SmolLM3 思路）**：部分全局层去掉 RoPE，能提升超长上下文长度泛化能力，可作为实验开关。
- **M-RoPE / 2D-RoPE**：仅在明确要做 VLM 多模态时引入。

### 2.3 Attention 计算后端选型

| 后端 | 优势 | 局限 | 建议 |
| :--- | :--- | :--- | :--- |
| **`F.scaled_dot_product_attention` (SDPA)** | 零外部依赖、支持 `is_causal` 与原生 `enable_gqa` | 传自定义 boolean mask（如 Document Packing）时会退化，无法走 Flash 快速路径 | 基础路径 / 单元测试参考实现 |
| **`torch.nn.attention.flex_attention`** | PyTorch 2.5+ 内置，**原生支持 Document Packing、SWA、Soft-capping 且编译为高效 Triton kernel** | 强依赖 `torch.compile`，首轮编译较慢，需 CUDA GPU | **强烈推荐作为 `spark` 主力训练后端** |
| **`flash-attn` (`flash_attn_varlen_func`)** | 工业界最快、`cu_seqlens` 原生变长打包 | 编译安装麻烦、对 PyTorch/CUDA 版本敏感 | 多卡/追求极限 MFU 时作为可选加速后端 |

---

## 三、FFN 与稀疏化（Dense vs MoE）选型

### 3.1 Dense FFN 变体

- **SwiGLU**（`W_down(SiLU(W_gate(x)) * W_up(x))`）：现代 LLM 通用标配，中间维度通常取 `≈ 8/3 * d_model` 并对齐到 `128` 或 `256` 的倍数（Tensor Core 友好）。
- **ReLU²（Squared ReLU）**：2 个线性层而非 3 个，参数与带宽更省；在 `modded-nanogpt` 等极速训练基准中表现很强，适合 **方案 C（极速训练）** 做对比实验。

### 3.2 MoE（Mixture of Experts）选型要点

如果选择引入 MoE（方案 B）：
1. **结构范式**：优先采用 **DeepSeekMoE（细粒度专家 + Shared Expert）**，如 `1 shared + 16 routed (top-2)`，比传统 Mixtral（8 选 2）专业化程度更高。
2. **负载均衡**：优先采用 **Aux-Loss-Free Balancing**（维护每个专家的动态 bias `b_i`，按每步负载微调，不污染主交叉熵梯度），并保留极小权重 `z-loss` 防止 router logits 爆炸。
3. **小规模避坑**：
   - 不要用 Python `for expert in experts:` 循环串行算，MFU 会惨不忍睹；至少使用 **排序 + `torch._grouped_mm`（PyTorch 2.4+）或 batched einsum**。
   - **最小有效规模**：总参数建议 ≥ `200M–300M`（激活 `60M–100M`），训练 token ≥ `2B+`，否则稀疏容量还没发挥就结束了。

---

## 四、Tokenizer 与数据管线选型

### 4.1 Tokenizer 选型

| 方案 | 词表大小 | 优点 | 缺点 | 推荐场景 |
| :--- | :---: | :--- | :--- | :--- |
| **复用开源现代词表**（Qwen2.5/3、Llama 3、`tiktoken o200k`） | 128k–200k | 中英代码压缩率极高、免去词表训练、生态无缝衔接 | 对 `< 300M` 小模型而言，Embedding 占比过大（150k × 768 ≈ 115M 参数！） | 仅推荐 ≥ 500M 模型，或做 HF 生态对齐 |
| **复用轻量开源词表**（GPT-2 `50257` / SmolLM `49152` / Mistral `32768`） | 32k–50k | Embedding 体积合理（49k × 768 ≈ 37M，配合 Weight Tying 很轻）、零开发成本 | 中文压缩率一般（除非选专门的双语 32k–64k 词表） | **100M–300M 英文/代码首选** |
| **自训 BPE（`tokenizers` / `sentencepiece`）** | 32k–64k | 可按自己的中英代码配比定制最高压缩率 | 需要维护词表文件与评测换算（需用 BPB 对比） | **要做中英双语小模型时首选** |

> **关键建议**：如果 `spark` 计划在 100M–300M 级别跑出强效果，**词表大小控制在 `32,768` 或 `49,152`（或 `65,536`）** 是最佳甜点区，并确保为 `64/128` 的倍数以利 Tensor Core 加速。

### 4.2 数据管线与序列打包

- **告别纯拼接（Naive Concat）**：旧方案把不同文档直接拼进一个 `seq_len` 窗口，末尾文档会错误 attend 到前一篇无关文档。
- **采用 Document Packing**：
  - 文档间插入 `<|endoftext|>`；
  - 构造 `doc_id` / `position_ids`（每篇新文档 position 从 0 重置）；
  - 配合 **FlexAttention** 或 **Flash `varlen`** 实现块对角因果掩码（Block-Diagonal Causal Mask），**零 padding 浪费 + 零跨文档泄漏**。
- **存储格式**：
  - 单机/Colab L4：**预处理为 `uint16`（词表 < 65536）或 `uint32/int32` 的 `.bin` memmap 分片**，吞吐极高、零 CPU 瓶颈、完全可复现。
  - 若扩展到百 GB 以上数据集：考虑 `StreamingDataset (MDS)` 或 `Parquet + 预取缓冲`。
- **推荐高质量开源语料**：
  - 英文通用/教育：**FineWeb-Edu**、**DCLM-Baseline**、**SmolLM-Corpus（Cosmopedia v2 + FineWeb-Edu + Python-Edu）**
  - 代码：**The Stack v2 / StarCoderData**
  - 中文：**CCI3-HQ / FineWeb-2 (zh) / MAP-CC**
  - 退火（Decay 阶段）：加入高质量合成数据（数学、指令、教科书风格）。

---

## 五、优化器、学习率调度与训练配方

### 5.1 优化器选型

| 优化器 | 特点 | 适用性 |
| :--- | :--- | :--- |
| **AdamW（decoupled）** | 工业界黄金标准；`betas=(0.9, 0.95)`, `eps=1e-8`, `wd=0.1`（仅对 2D+ 矩阵参数施加重衰减，跳过 norm/bias/emb） | **所有路线的基线必选** |
| **Muon（MomentUm Orthogonalized by Newton-Schulz）** | 对隐藏层 2D 权重用 Newton-Schulz 近似正交化更新（Embedding / LM Head / Norm 仍用 AdamW）；在 100M–1B 规模上收敛速度与最终 PPL 均显著优于纯 AdamW | **方案 A / C 强烈推荐加入对比，实现仅 ~40 行代码** |
| **8-bit AdamW (`bitsandbytes`)** | 优化器状态显存减半 | 仅在显存受限时使用 |

### 5.2 学习率调度选型

- **WSD（Warmup – Stable – Decay）** > 传统 Cosine Decay：
  - **为什么强烈推荐 WSD**：传统 Cosine 必须一开始就定死 `max_steps`，一旦想多训一倍 token 曲线就被破坏；而 **WSD** 保持恒定峰值 LR，你可以随时从 Stable 阶段的任意 checkpoint 分叉出来做 10%–20% 步数的线性/平方根退火（同时切入高质量数据 + 长上下文），非常适合个人按算力预算分阶段推进！

---

## 六、精度、算子加速与并行选型

| 层级 | 选型建议 | 收益 |
| :--- | :--- | :--- |
| **训练精度** | **`bf16` 混合精度**（L4 / 4090 / A100 / H100 原生支持）；Norm、RoPE、CrossEntropy Loss、Optimizer states 保持 `fp32` | 稳定无溢出，无需 `GradScaler` |
| **编译加速** | **`torch.compile(model)`**（确保模型代码无 dynamic shape graph break） | 典型提升 20%–40% MFU |
| **显存大杀器** | **Fused Linear Cross-Entropy**（如 `liger-kernel` 或手写 chunked CE） | 避免物化 `(B, T, V)` 巨型 fp32 logits 张量——词表 50k 时单此一项可省 **3–6 GiB 显存**，让 L4 24GB 轻松跑更大 batch / 更长上下文 |
| **激活重算** | Selective Activation Checkpointing（按层重算 FFN/Attention） | 显存换更大模型（300M–1B 单卡可训） |
| **多卡并行** | 单机 2–8 卡直接上 **PyTorch 原生 FSDP2（`fully_shard`）**，不再使用旧版 `FSDP1` 或复杂 DeepSpeed 配置 | API 极简、与 `torch.compile` 兼容最好 |

- **算子优化四级性价比阶梯**（详见 [kernel-languages.md](kernel-languages.md)）：
  1. **第一级（默认）**：原生 PyTorch 2.x + `torch.compile`（确保 `TORCH_LOGS=graph_breaks` 为零）+ `FlexAttention`；
  2. **第二级（显存大杀器）**：接入 **Liger-Kernel**（`LigerFusedLinearCrossEntropyLoss`），省 3–6 GiB 显存；
  3. **第三级（按需定制）**：仅在自定义 MLA / DeltaNet / MoE 出现吞吐瓶颈时，用 **Triton / TileLang** 写百行级融合算子；
  4. **第四级（硬件极限）**：面向 Hopper/Blackwell 集群压榨最后 10% 算力时，参考 **CUTLASS-CuTe / DeepGEMM / CUDA cuTile**。
- **低精度与极简权重前瞻**：单卡 L4/4090 默认 **`bf16`**；若拥有 Blackwell 或做极简端侧实验，可扩展 **FP8 块级量化**、**NVFP4** 或 **BitNet b1.58** 原生三值训练对照。
- **显存账本与 Profiling**：按 `16–18 B/param`（Muon 省 `4 B/param`）核算静态显存，用 **PyTorch Profiler + Perfetto** 排查 CPU 气泡与带宽墙（详见 [training-systems-and-scaling.md](training-systems-and-scaling.md)）。

---

## 七、后训练、评测与推理生态选型

### 7.1 评测体系（跨词表公平对比）

- **预训练过程指标**：同时记录 **Val Loss / PPL** 和 **BPB（Bits Per Byte）**。BPB 与词表大小无关，能公平对比不同 Tokenizer 甚至对比开源模型。
- **下游能力基准**：接入标准 **`lm-evaluation-harness`**，优先跑适合小模型的指标：
  - 早期（100M–300M 敏感）：`HellaSwag`、`PIQA`、`ARC-Easy`、`WinoGrande`、`LAMBADA`
  - 进阶（300M+ / 后训练）：`ARC-Challenge`、`MMLU`、`GSM8K`、`HumanEval`

### 7.2 后训练（Post-Training）

- **SFT**：标准 ChatML 格式（`<|im_start|>...<|im_end|>`），**严格只对 assistant 回复 token 计算 loss**；小模型建议用高纯度精简指令集（如 SmolTalk / UltraChat / OpenHermes 子集）。
- **对齐**：
  - 通用对话：**DPO** 或 **SimPO**（无需 Reference Model，显存减半，单卡极友好）。
  - 数学/代码推理进阶：**GRPO** 或 **DAPO**（2025 升级版：Decoupled Clip 防熵坍塌 + Dynamic Sampling 过滤全对/全错样本 + Token-level Loss），无 Critic 网络，单卡/小集群更稳。

### 7.3 权重、量化与推理生态兼容

- **保存格式**：统一使用 **`safetensors`** + `config.json`（告别不安全的 `pickle` `.pt`）。
- **端侧量化与服务对接**（详见 [inference-engines.md](inference-engines.md) 与 [quantization-and-decoding.md](quantization-and-decoding.md)）：
  1. **强兼容路线（推荐方案 A）**：结构与命名映射对齐 `LlamaForCausalLM` / `Qwen3ForCausalLM`（HF 半切 RoPE），写 50 行导出脚本转成标准 HF 目录 → 零成本接入 **vLLM (V1)**、**SGLang (RadixAttention)**、**llama.cpp（一键量化为 `Q8_0` / `Q4_K_M` GGUF）** 与 `lm-eval`。
  2. **自定义前沿架构路线（方案 B，如 Block AttnRes / Looped / MLA / MoE）**：提供 `trust_remote_code` 的 HF `PreTrainedModel` 包装类，同样可直接对接 `lm-eval` 与 Transformers 推理。

---

## 八、三大路线推荐选型速查表（2026 更新版）

对应 [directions.md](directions.md) 的三套落地路线，直接给出更新后的推荐技术栈组合：

| 选型项 | 方案 A：现代 Dense 全链路小模型 | 方案 B：前沿架构对比实验室（2026 升级） | 方案 C：极速训练引擎 |
| :--- | :--- | :--- | :--- |
| **骨干与深度连接** | Pre-RMSNorm + QK-Norm + Weight Tying | 同左，可插拔 **Block AttnRes** 与 **Looped Core** | 极简 Pre-RMSNorm + QK-Norm + ReLU²/SwiGLU |
| **Attention** | **GQA** + RoPE (`θ=100k`) + FlexAttention | **GQA vs MLA vs SWA / NSA / DeltaNet-2** 同算力对照 | **FlexAttention**（Block Mask + SWA） |
| **FFN & 目标** | SwiGLU（可选 **MTP** 头） | **SwiGLU vs DeepSeekMoE**（Aux-loss-free） | SwiGLU / ReLU²（按吞吐对比） |
| **词表与数据** | `49,152`（SmolLM）或自训 `32k/64k` 双语 BPE + 单数字正则 | 固定单一词表（`49,152` / `50,257`）保证公平 | `50,257`（对标 FineWeb 社区基准） |
| **数据管线** | `uint16 memmap` + **Document Packing** + 退火合成课程 | 同左，严格固定数据顺序、seed 与激活 FLOPs | 异步预取 + Document Packing |
| **优化器 & 调度** | **AdamW / Muon** + **WSD** | **AdamW**（控制变量）+ WSD + 可选 **μP** | **Muon + AdamW** + WSD / 梯形调度 |
| **加速与显存** | `bf16` + `torch.compile` + **Liger Fused CE** | `bf16` + `torch.compile` + grouped GEMM / BitNet 1.58 对照 | `bf16`/FP8 + `torch.compile` + Triton/TileLang 融合 + FSDP2 |
| **后训练与部署** | SFT + SimPO/DPO（进阶 **DAPO**）+ **导出 HF/vLLM/SGLang/GGUF** | 聚焦 **PPL / BPB / 显存 / 吞吐** 同算力消融报告 | 聚焦 **固定目标 Loss 下的壁钟时间与 MFU** |

---

## 下一步建议

确定上面 **方案 A / B / C**（或其中几项自定义组合）后，下一步在 `~/spark` 中输出：
1. `docs/architecture.md`：定稿 `SparkConfig`、张量契约、目录结构与模块边界；
2. 搭建最小可运行骨架（`spark/` + `tests/` + `pyproject.toml`）。
