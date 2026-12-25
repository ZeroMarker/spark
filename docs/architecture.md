# Spark 架构定稿：2026 前沿 LLM 架构对比实验室（方案 B）

> **最终拍板方向**：**方案 B — 2026 前沿架构对比实验室**
> - **算力目标**：单卡 24GB（Colab L4 / RTX 4090 / 3090）
> - **语言与词表**：英文 + 代码，统一复用 **SmolLM `49,152`** 开源词表（`uint16` 分片，全实验固定词表确保 100% 公平对比）
> - **核心主攻四轴**：**Block AttnRes**（深度连接）× **Looped Transformer**（深度循环）× **DeepSeekMoE**（宽度稀疏）× **DeepSeek MLA / NSA / Gated DeltaNet-2**（序列注意力与 KV 压缩）

---

## 一、核心设计哲学：一套零冗余基准 + 四条正交可插拔实验轴

不做“大而全的产品聊天模型”，而是把所有工程精力聚焦在 **“严格控制变量、单卡可复现、源码级掌控 2025–2026 四大前沿架构范式”** 上：

```mermaid
flowchart TD
    Harness["Spark Unified Lab Harness\n固定 FineWeb-Edu (SmolLM 49k) · Document Packing · 固定 Seed\nDecoupled AdamW + WSD · bf16 + torch.compile + Liger Fused CE"]
    Harness --> A1["轴 1: 深度连接 (Depth Residual)\nStandard vs Block AttnRes (Kimi 2026)"]
    Harness --> A2["轴 2: 深度计算 (Depth Recurrence)\nUnrolled vs Looped Core (Ouro 隐空间循环)"]
    Harness --> A3["轴 3: 宽度稀疏 (Channel Mixer)\nSwiGLU vs DeepSeekMoE (Aux-Loss-Free)"]
    Harness --> A4["轴 4: 序列混合 (Sequence Mixer)\nGQA vs DeepSeek MLA vs NSA vs Gated DeltaNet-2"]
    A1 & A2 & A3 & A4 --> Report["统一消融报告引擎\n同激活FLOPs Val BPB 曲线 · KV Cache 显存基准 · 吞吐/MFU · 专项诊断图"]
```

### 四条实验室铁律（Lab Invariants）
1. **严格控制变量**：对比任何架构变体时，强制锁定 **相同数据集分片顺序、相同随机种子、相同词表（`49,152`）、相同优化器（AdamW + WSD）**，并按 **相同激活参数量 / 相同激活 FLOPs（Iso-FLOPs）** 对齐。
2. **零 Graph Break**：所有基线与插件模块必须通过 `torch.compile(fullgraph=True)` 或明确标注单卡算子边界，避免框架开销扭曲吞吐对比。
3. **严格精度与数值契约**：矩阵乘 `bf16`；RMSNorm、QK-Norm、HF 半切 RoPE、Cross-Entropy、MLA 权重吸收校验与优化器状态保持 `fp32`。
4. **单测先行**：每个前沿插件合入前必须通过专属数值/防泄漏单测（例如 MLA 三路径数值等价、Packing 跨文档零泄漏、MoE 动态 bias 无梯度污染）。

---

## 二、仓库目录结构与四轴插件边界

```text
spark/
├── pyproject.toml                   # PyTorch 2.5+, safetensors, liger-kernel, tokenizers, pytest
├── configs/
│   ├── lab0_baseline_100m.yaml      # Lab 0: 基准 Dense (~100M, 80M 激活基线)
│   ├── lab1_block_attnres.yaml      # Lab 1: Block AttnRes 对照
│   ├── lab2_looped_core.yaml        # Lab 2: Looped Transformer (4L×4 循环) 对照
│   ├── lab3_deepseek_moe.yaml       # Lab 3: 300M-A80M DeepSeekMoE (Aux-Loss-Free vs Aux-Loss)
│   ├── lab4_mla.yaml                # Lab 4a: DeepSeek MLA (低秩 KV + 权重吸收)
│   ├── lab4_nsa.yaml                # Lab 4b: Native Sparse Attention (FlexAttention 原型)
│   └── lab4_deltanet2.yaml          # Lab 4c: Gated DeltaNet-2 (混合线性注意力)
├── spark/
│   ├── config.py                    # SparkConfig (四轴插件配置) + TrainConfig
│   ├── core/                        # 不可动摇的共享底座
│   │   ├── norm.py                  # RMSNorm (fp32 归约)
│   │   ├── rope.py                  # RoPE (fp32 相位, HF 半切风格, 支持 Decoupled RoPE)
│   │   ├── transformer.py           # SparkModel (动态装配四轴插件 + Fused CE)
│   │   └── registry.py              # 插件注册表 (residual / recurrence / mixer / ffn)
│   ├── modules/                     # 四条正交实验轴的清晰实现
│   │   ├── residual/
│   │   │   ├── standard.py          # 标准 Pre-Norm 残差
│   │   │   └── block_attnres.py     # Kimi 2026 Block AttnRes (Block间深度Softmax Attention)
│   │   ├── recurrence/
│   │   │   ├── unrolled.py          # 标准独立层堆叠
│   │   │   └── looped.py            # Ouro 风格 Prelude -> [Core]×T -> Coda (+ 逐轮诊断钩子)
│   │   ├── mixer/
│   │   │   ├── gqa.py               # 基线 GQA (FlexAttention / SDPA + KV Cache)
│   │   │   ├── mla.py               # DeepSeek MLA (训练展开 / 缓存 / 权重吸收 三路径)
│   │   │   ├── nsa.py               # NSA 硬件对齐三分支稀疏注意力 (滑窗+压缩+Top-K)
│   │   │   └── deltanet.py          # Gated DeltaNet-2 (解耦擦除/写入门控线性注意力)
│   │   └── ffn/
│   │       ├── swiglu.py            # 基线 SwiGLU (合并 gate_up 投影)
│   │       └── deepseek_moe.py      # Shared Expert + 16 Routed + Aux-Loss-Free + grouped_mm
│   ├── data/
│   │   ├── prepare_smollm.py        # 复用 SmolLM 49,152 词表 -> uint16 .bin 分片
│   │   ├── dataset.py               # Deterministic MemmapDataset (精确位点恢复)
│   │   └── packing.py               # EOS 切分 -> doc_id / position_ids / FlexAttn BlockMask
│   ├── train/
│   │   ├── optim.py                 # Decoupled AdamW (默认控制变量) + 可选 Muon
│   │   ├── schedule.py              # WSD (Warmup-Stable-Decay)
│   │   ├── trainer.py               # 单卡训练主循环 + MFU / 显存 / 专项指标采集
│   │   └── checkpoint.py            # safetensors 权重 + 训练状态原子保存
│   └── bench/                       # 实验室核心产出工具
│       ├── eval_bpb.py              # 统一验证集 Val Loss / PPL / BPB
│       ├── bench_kv_cache.py        # 长上下文 (2k→32k) KV Cache 显存与 Decode 吞吐压测
│       ├── bench_retrieval.py       # 轻量 RULER / Needle-in-a-Haystack 长文检索基准
│       └── report.py                # 读取多组 metrics.jsonl 自动生成对比 Markdown 报告
└── tests/
    ├── test_baseline_invariants.py  # 形状、梯度、Weight Tying、Packing 零跨文档泄漏
    ├── test_compile_no_break.py     # torch.compile 零 Graph Break 校验
    ├── test_block_attnres.py        # Block AttnRes 梯度流与数值稳定性单测
    ├── test_looped_core.py          # Looped Transformer 权重共享与有效深度校验
    ├── test_deepseek_moe.py         # Aux-Loss-Free bias 无梯度污染 + grouped_mm 等价校验
    └── test_mla_absorption.py       # MLA 训练态 == 缓存态 == 权重吸收推理态 (<1e-5 误差)
```

---

## 三、核心配置契约：`SparkConfig`（四轴正交设计）

```python
@dataclass
class SparkConfig:
    # 固定实验室常量（全消融共享）
    vocab_size: int = 49_152          # SmolLM 词表，128 倍数，uint16 友好
    max_seq_len: int = 2048
    tie_word_embeddings: bool = True

    # 基准规模（~80M 非嵌入 / ~117M 总参，单卡 L4 极速消融甜点区）
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12                 # head_dim = 64
    n_kv_heads: int = 4               # GQA 基线 3:1
    d_ff: int = 2048                  # 8/3 * 768，128 倍数
    norm_eps: float = 1e-6
    use_qk_norm: bool = True
    rope_theta: float = 100_000.0

    # === 轴 1：深度连接 ===
    residual_type: str = "standard"   # "standard" | "block_attnres"
    attnres_block_size: int = 4       # 每 4 层一个 Block，Block 间做深度 Softmax Attention

    # === 轴 2：深度循环 ===
    recurrence_type: str = "unrolled" # "unrolled" | "looped"
    prelude_layers: int = 2           # Looped 入口层数
    core_layers: int = 4              # Looped 共享核心层数
    loop_steps: int = 3               # 循环次数 (有效深度 = 2 + 4*3 + 2 = 16L)
    coda_layers: int = 2              # Looped 输出层数

    # === 轴 3：宽度稀疏（FFN / MoE）===
    ffn_type: str = "swiglu"          # "swiglu" | "deepseek_moe"
    moe_num_routed: int = 16
    moe_num_shared: int = 1
    moe_top_k: int = 2
    moe_expert_d_ff: int = 512        # 激活 FFN 宽度 = (1 + 2) * 512 = 1536 (对齐基线 FLOPs)
    moe_balance_mode: str = "aux_loss_free"  # "aux_loss_free" | "aux_loss"
    moe_bias_lr: float = 1e-3

    # === 轴 4：序列注意力（Sequence Mixer）===
    mixer_type: str = "gqa"           # "gqa" | "mla" | "nsa" | "deltanet2"
    mla_kv_lora_rank: int = 192       # c_t^KV 低秩维度 (KV Cache 压缩至 GQA 的 ~1/3~1/5)
    mla_q_lora_rank: int = 384
    mla_rope_dim: int = 32            # Decoupled RoPE 维度
    nsa_window_size: int = 256
    nsa_block_size: int = 64
    nsa_top_k_blocks: int = 8
    deltanet_hybrid_ratio: int = 3    # 3 层 Gated DeltaNet-2 + 1 层 Full GQA 交替

    # 训练期系统开关
    attn_backend: str = "flex"        # "flex" | "sdpa"
    use_fused_ce: bool = True
    use_grad_checkpoint: bool = False
```

---

## 四、单卡 24GB 消融实验矩阵（Lab 0 → Lab 4）

为保证单卡 L4 / 4090 上**每组完整消融实验在 2–6 小时内出清晰结论**，默认以 **1B–2B tokens（FineWeb-Edu）** 作为标准消融预算（约 4,000–8,000 steps，全局 Batch = 262k tokens）：

| 实验编号 | 对照组 vs 实验组 | 控制变量对齐方式 | 核心观测与验收指标 |
| :--- | :--- | :--- | :--- |
| **Lab 0（基线）** | `Spark-Base`（12L Dense GQA + SwiGLU，~115M） | — | 锁定基线 **Val BPB 曲线**、L4 稳态 **MFU ≥ 45%**、峰值显存 ~10 GiB |
| **Lab 1（深度连接）** | `Standard Residual` vs **`Block AttnRes`** | 同参数、同深度、同数据 | 验证 **BPB 绝对收益与等效算力倍数**、训练/推理额外开销 (<4%)、各层激活范数分布对比 |
| **Lab 2（深度循环）** | `16L 独立层` vs **`Looped (2 + 4×3 + 2)`** | 同有效深度（16L）、同激活 FLOPs | 对比 **~45% 参数量下的 BPB 差距**、多步算术/逻辑合成任务表现、每轮循环隐状态熵演化 |
| **Lab 3（宽度稀疏）** | `Dense (A80M)` vs **`DeepSeekMoE (300M-A80M)`** + `Aux-Loss vs Aux-Loss-Free` | 同激活 FLOPs（~80M 激活） | 验证 MoE 相对 Dense 的 **BPB 清晰优势**、Aux-Loss-Free 的专家负载均衡熵、Token Drop Rate |
| **Lab 4a（KV 压缩）** | `GQA` vs **`DeepSeek MLA`** | 同参数量 / 同训练步数 | 单测 **三路径误差 < 1e-5**；实测 2k→32k **KV Cache 显存压缩比**与 BPB 无损性 |
| **Lab 4b/4c（长文）** | `Full GQA` vs **`NSA`** vs **`Hybrid Gated DeltaNet-2`** | 同序列长度（4k/8k） | 对比长上下文 **Prefill/Decode 吞吐、显存曲线与 RULER/NIAH 检索准确率** |

---

## 五、单卡 24GB 显存安全边界

- **Lab 0 / Lab 1 / Lab 4a（~115M–140M）**：开启 `bf16` + `Liger Fused CE`，`micro_batch=8, T=2048` 峰值显存约 **9.5–11 GiB**（余量充足）。
- **Lab 2（Looped ×3/×4）**：循环展开会成倍增加激活值，默认开启 `use_grad_checkpoint=True`（按循环步重算），峰值显存压在 **< 12 GiB**。
- **Lab 3（300M-A80M MoE）**：静态权重+AdamW 状态约 **4.8–5.4 GiB**，激活显存与 80M Dense 同级，总峰值 **~13–15 GiB**，单卡 24GB 无需多卡即可流畅跑通。

---

## 六、下一步开发节奏

1. **Step 1（M0：搭建 Lab 0 底座 + 单测防线）**：初始化 `pyproject.toml`、`spark/core/*`、`spark/modules/{residual/standard,recurrence/unrolled,mixer/gqa,ffn/swiglu}`、Document Packing 与 5 类核心单测。
2. **Step 2（M1：数据分片 + 训练器 + Lab 0 基线跑通）**：接入 SmolLM `49,152` 词表与 FineWeb-Edu 离线 `uint16` 分片，跑通 `trainer.py`、`metrics.jsonl` 与 `eval_bpb.py`。
3. **Step 3（M2–M5：按顺序逐个击破 Lab 1 → Lab 2 → Lab 3 → Lab 4）**：每完成一个实验轴，即产出源码级实现 + 专属单测 + 同算力对比报告。
