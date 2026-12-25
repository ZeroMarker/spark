# Spark 系统架构与工程设计方案

> 本文承接 [方向整理与路线对比](directions.md) 与 [技术路线与核心选型分析](tech-stack-and-choices.md)，将技术选型落定为可直接编码的 **`SparkConfig`、目录结构、张量与精度契约、24GB 单卡显存账本、插件化扩展边界与分阶段里程碑**。

---

## 一、总体架构理念：Phase 1 极致干净底座 + Phase 2 零侵入前沿插拔

为兼顾**“尽快训出真正可用的 `Spark-150M` 闭环”**与**“单卡验证 2025–2026 前沿架构”**，采用分阶段演进设计：

```mermaid
flowchart LR
    P1["Phase 1: Spark Core (Dense 底座)\nPre-RMSNorm + QK-Norm + RoPE + GQA + SwiGLU\nFlexAttn Packing + WSD/Muon + Fused CE"] --> P2["Phase 2: 完整小模型闭环 (方案 A)\nPretrain (FineWeb-Edu) -> Mid-training\n-> ChatML SFT -> SimPO -> HF / vLLM / GGUF"]
    P1 --> P3["Phase 3: 前沿架构实验室 (方案 B)\n同数据/同算力插拔对照:\nBlock AttnRes / Looped Core / MLA / DeepSeekMoE"]
```

### 四条工程红线（Hard Invariants）
1. **零历史包袱**：仅支持现代 Decoder-only，不保留 Encoder-Decoder、Post-Norm、Sinusoidal PE 或旧式 `.pt` pickle 权重。
2. **零 Graph Break**：模型 `forward` 严禁 `.item()`、数据依赖 Python 控制流与动态 shape 抖动，确保 `torch.compile(model)` 整图编译。
3. **严格精度契约**：所有矩阵乘走 `bf16`；**RMSNorm 归约、RoPE `cos/sin` 旋转、Cross-Entropy 归约、优化器状态**严格保持 `fp32`。
4. **严格防泄漏**：预训练全部走 **Document Packing + Block-Diagonal Causal Mask + 每文档 `position_ids` 重置**，并在单测中用梯度反传验证零跨文档信息泄漏。

---

## 二、仓库目录结构与模块边界

```text
spark/
├── pyproject.toml                  # 依赖与构建配置 (PyTorch 2.5+, safetensors, liger-kernel 等)
├── configs/                        # 纯声明式 YAML 配置
│   ├── spark_25m_debug.yaml        # 本地/CPU 快速验证与 μP 调参代理模型
│   ├── spark_150m_base.yaml        # 单卡 L4 24GB 主力预训练配置
│   ├── spark_300m_base.yaml        # 进阶规模配置 (开启 Selective Checkpointing)
│   └── experiments/                # Phase 3 消融实验配置 (attnres / looped / mla / moe)
├── spark/
│   ├── config.py                   # SparkConfig / TrainConfig / DataConfig (dataclass)
│   ├── model/
│   │   ├── norm.py                 # RMSNorm (fp32 归约)
│   │   ├── rope.py                 # RoPE (fp32 缓存, HF 半切风格, 支持 YaRN 缩放)
│   │   ├── attention.py            # GQAAttention (FlexAttention / SDPA 双后端 + KV Cache)
│   │   ├── ffn.py                  # SwiGLU (合并 gate_up 投影)
│   │   ├── block.py                # TransformerBlock (标准残差 + Phase 3 插件钩子)
│   │   ├── transformer.py          # SparkForCausalLM (Weight Tying + 可选 Fused CE)
│   │   └── plugins/                # Phase 3 前沿插件 (不污染主干)
│   │       ├── attnres.py          # Block AttnRes (Kimi 2026 深度注意力残差)
│   │       ├── looped.py           # LoopedCore (Ouro 共享权重循环深度)
│   │       ├── mla.py              # DeepSeek MLA (含训练/推理权重吸收等价路径)
│   │       └── moe.py              # DeepSeekMoE (Shared Expert + Aux-Loss-Free)
│   ├── data/
│   │   ├── tokenizer.py            # 统一 Tokenizer 封装 (默认复用 SmolLM 49,152 或自训 BPE)
│   │   ├── prepare.py              # 离线分词写入 uint16 .bin memmap 分片
│   │   ├── dataset.py              # Deterministic MemmapDataset (精确断点恢复)
│   │   └── packing.py              # 依据 EOS 构造 doc_id / position_ids / FlexAttention BlockMask
│   ├── train/
│   │   ├── optim.py                # Decoupled AdamW + Muon 混合参数分组
│   │   ├── schedule.py             # WSD (Warmup-Stable-Decay) 学习率调度
│   │   ├── trainer.py              # 单卡/FSDP2 训练主循环、梯度累积、MFU & BPB 统计
│   │   └── checkpoint.py           # safetensors 权重 + 优化器/数据位点原子保存与恢复
│   ├── eval/
│   │   ├── bpb.py                  # 验证集 Val Loss / PPL / BPB (Bits Per Byte) 评测
│   │   └── generate.py             # KV Cache 流式推理采样 (Top-p / Temperature)
│   └── export/
│       └── to_hf.py                # 导出标准 HuggingFace (Llama/Qwen3 兼容) 目录 -> vLLM / GGUF
├── scripts/
│   ├── prepare_fineweb.py          # FineWeb-Edu 下载与分片脚本
│   ├── train.py                    # 统一训练入口
│   └── chat.py                     # 本地交互对话脚本
└── tests/
    ├── test_model_shapes.py        # 前向/反向/参数量/Weight Tying 单测
    ├── test_rope_and_norm.py       # fp32 数值精度与 HF RoPE 等价性单测
    ├── test_packing_leakage.py     # 跨文档零泄漏梯度单测 (核心防线)
    ├── test_kv_cache_equiv.py      # 全序列 Prefill == 逐 token KV Cache Decode 数值一致
    └── test_compile_no_break.py    # torch.compile fullgraph=True 零 Graph Break 校验
```

---

## 三、核心配置契约：`SparkConfig` 与预设档位

### 3.1 `SparkConfig` 字段定义
```python
@dataclass
class SparkConfig:
    # 词表与序列
    vocab_size: int = 49_152         # 对齐 128 倍数，<= 65536 可存 uint16
    max_seq_len: int = 2048
    tie_word_embeddings: bool = True

    # 主干维度（全部对齐 64/128 倍数，Tensor Core 友好）
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12                # head_dim = 64
    n_kv_heads: int = 4              # GQA 3:1 压缩
    d_ff: int = 2048                 # ≈ 8/3 * 768，128 的倍数

    # 归一化与位置编码
    norm_eps: float = 1e-6
    use_qk_norm: bool = True         # 先 QK-Norm 再 RoPE (Qwen3/Gemma3 标准)
    rope_theta: float = 100_000.0
    rope_scaling: str | None = None  # None | "yarn" (Mid-training 扩展至 8k/16k)

    # Phase 3 插件化扩展开关（Phase 1 全为默认值，零额外开销）
    residual_type: str = "standard"  # "standard" | "block_attnres"
    attnres_block_size: int = 4
    loop_steps: int = 1              # 1 = 标准独立层; >1 = Looped Transformer
    attention_type: str = "gqa"      # "gqa" | "mla" | "swa"
    ffn_type: str = "swiglu"         # "swiglu" | "moe"
    num_mtp_tokens: int = 0          # 0 = 纯 NTP; 1..2 = Multi-Token Prediction

    # 训练期加速与显存开关
    attn_backend: str = "flex"       # "flex" (默认主力) | "sdpa" (CPU/单测兜底)
    use_fused_ce: bool = True        # Liger Fused Linear Cross-Entropy
    use_grad_checkpoint: bool = False
```

### 3.2 三档标准模型规格与参数核算

| 预设名 | `d_model` | `n_layers` | `n_heads / n_kv` | `d_ff` | `vocab` | 非嵌入参数 | 总参数（Tied） | 定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`spark-25m`** | 384 | 6 | 6 / 2 | 1024 | 49,152 | ~10.2M | **~29.1M** | 秒级单测、消融快验、μP 代理模型 |
| **`spark-150m`** | 768 | 12 | 12 / 4 | 2048 | 49,152 | ~77.1M | **~114.8M** | **单卡 L4 (24GB) 主力标杆**（约 3B–10B tokens） |
| **`spark-300m`** | 1024 | 20 | 16 / 4 | 2816 | 49,152 | ~228.5M | **~278.8M** | 进阶规模（开 Selective Checkpointing） |

> 注：`spark-150m` 总参约 **115M–150M**（若设 `n_layers=16`，则非嵌入 ~102.8M、总参 ~140.5M，恰好落在 150M 甜点区）。

---

## 四、单卡 L4 (24GB) 精确显存与吞吐账本（以 `spark-150m` 为例）

配置：`d_model=768, n_layers=16`（总参 ~140.5M），`micro_batch=8, seq_len=2048`（每 micro-step 16,384 tokens），`grad_accum=16`（全局 Batch = 262,144 tokens ≈ 0.26M tokens/step）：

| 显存项 | 计算方式 | 显存占用 |
| :--- | :--- | :---: |
| **静态显存（权重 + 梯度 + AdamW 状态）** | `140.5M × 16 B`（用 Muon 可再省 ~0.4 GiB） | **~2.25 GiB** |
| **Transformer 激活值（无重算）** | 16 层 × `8 × 2048 × 768` 关键中间态（`bf16`） | **~4.8–6.0 GiB** |
| **Cross-Entropy Logits** | 开启 **Liger Fused CE**（若关闭则暴涨 +6.4 GiB） | **< 0.4 GiB** |
| **FlexAttention BlockMask + CUDA 缓冲区** | 块稀疏掩码 + `torch.compile` 工作区 | **~1.5 GiB** |
| **总计峰值显存** | — | **~9.5–10.5 GiB / 24 GiB** |

- **结论**：显存余量超过 **13 GiB**，无需激活重算即可直接拉满 `micro_batch=8` 或 `12`，在 L4 上通过 `torch.compile` + `FlexAttention` + Fused CE 冲击 **45%–52% 稳态 MFU**（显著超越前序 `attention` 的 39%）。

---

## 五、前向数据流与张量精度契约

```text
input_ids:    [B, T] (int64)
doc_ids:      [B, T] (int32)   ──► 预生成 FlexAttention BlockMask (所有层复用)
position_ids: [B, T] (int64)   ──► 每篇新文档从 0 重置

1. Embedding:   h = emb(input_ids)                     # [B, T, D], bf16
2. Repeat L layers (Block):
   a. x = RMSNorm(h)                                   # 内部 fp32 归约 -> bf16
   b. q, k, v = proj(x)                                # q:[B, Hq, T, dh], k/v:[B, Hkv, T, dh]
   c. q = RMSNorm_Q(q); k = RMSNorm_K(k)               # QK-Norm (fp32 归约 -> bf16)
   d. q, k = apply_rope(q, k, position_ids)            # 内部 fp32 旋转 (HF 半切配对) -> bf16
   e. o = flex_attention(q, k, v, block_mask, enable_gqa=True)
   f. h = h + o_proj(o)                                # 标准残差 (Phase 3 可切 Block AttnRes)
   g. h = h + SwiGLU(RMSNorm(h))                       # FFN (Phase 3 可切 DeepSeekMoE)
3. Final Norm:  h = final_norm(h)                      # [B, T, D], bf16
4. Loss / Head:
   - 训练期: FusedLinearCrossEntropy(h[:, :-1], lm_head.weight, targets[:, 1:])  # fp32 累加
   - 推理期: logits = linear(h[:, -1:], lm_head.weight)                          # [B, 1, V]
```

---

## 六、训练配方、优化器与评测契约

### 1. 优化器与 WSD 调度
- **参数分组规则**：
  - `decay_params`（所有 2D 线性权重矩阵，**不含** Embedding / Norm / Bias）：`wd=0.1`；若启用 **Muon**，隐藏层 2D 权重走 Muon（`lr=0.02`, 5 步 bf16 Newton-Schulz），Embedding / LM Head / Norm 仍走 AdamW（`betas=(0.9, 0.95), eps=1e-8`）。
  - `no_decay_params`（Embedding / Norm weight）：`wd=0.0`。
- **WSD（Warmup – Stable – Decay）**：
  - Warmup：前 1–2% 步数线性升温至峰值 LR（如 `6e-4`）；
  - Stable：保持恒定峰值 LR，每 2,000 步存一次 `safetensors` + 数据位点 checkpoint，随时可分叉；
  - Decay（最后 15% 步数）：`1 - sqrt(progress)` 线性/平方根退火至 0，同时切入高纯度合成数据与长上下文（4k/8k + YaRN）。

### 2. 可观测性日志（`metrics.jsonl`）
每 N 步记录标准化指标，确保所有消融实验可复现对比：
- `step`, `tokens_seen`, `train_loss`, `val_loss`, `val_ppl`, **`val_bpb`**
- `lr`, `grad_norm`, `tokens_per_sec`, **`mfu_pct`**, `peak_mem_gib`

---

## 七、分阶段开发里程碑（Checklist）

| 阶段 | 核心交付物 | 验收标准（Definition of Done） |
| :--- | :--- | :--- |
| **M0：工程骨架与单测** | `pyproject.toml` + `spark/model/*` + `tests/*` | 5 类核心单测全绿：**形状/梯度、HF RoPE 等价、Packing 零跨文档泄漏、KV Cache 等价、`torch.compile(fullgraph=True)` 零 Graph Break** |
| **M1：数据管线与微训** | `spark/data/*` + `spark/train/*` | FineWeb-Edu 样本切分为 `uint16 .bin`；`spark-25m` 单卡 5 分钟跑通训练、断点精确恢复与 `metrics.jsonl` |
| **M2：`Spark-150M` 预训练** | WSD Stable + Decay + BPB 评测 | 单卡 L4 稳态 **MFU ≥ 45%**；FineWeb-Edu 3B–6B tokens 稳定收敛，无 loss spike |
| **M3：后训练与生态导出** | ChatML SFT + SimPO + `to_hf.py` | 导出标准 HF 目录 → `lm-eval` 跑分（HellaSwag / PIQA / ARC-E）+ **GGUF 量化在 `llama.cpp` 本地流畅对话** |
| **M4：2026 前沿消融（可选）** | `plugins/attnres.py`, `looped.py`, `mla.py`, `moe.py` | 同数据、同激活 FLOPs 下产出 **Block AttnRes / Looped / MLA / DeepSeekMoE** 对比报告 |
