# 神经网络框架历史与演进（重点：PyTorch 与 TensorFlow）

> 梳理神经网络框架 20 年来的四代演进（从 Theano / Caffe 到 TensorFlow / PyTorch / JAX），并**重点拆解 PyTorch 1.x → 2.x 的底层架构与面向 LLM 的现代能力**，作为 `spark` 坚持 PyTorch 2.x 现代工程范式的依据。

---

## 一、宏观四代演进脉络

```mermaid
flowchart LR
    F1["第一代 2002-2014\n萌芽与专用工具\nTorch / Theano / Caffe"] --> F2["第二代 2015-2018\n静态图与工业爆发\nTensorFlow 1.x / MXNet"]
    F2 --> F3["第三代 2016-2022\n动态图统治与收敛\nChainer / PyTorch 1.x / TF 2.x"]
    F3 --> F4["第四代 2020-2026\n编译器驱动与大模型栈\nPyTorch 2.x / JAX / 系统分层"]
```

### 第一代：萌芽与专用工具期（2002–2014）
- **Torch (2002)**：基于 Lua/C，早期模块化与 GPU 支持先驱（PyTorch 的 C/ATen 底层前身）。
- **Theano (2007)**：首次系统引入 **“符号计算图 + 自动微分 + 编译到 GPU”**，直接启发 TensorFlow。
- **Caffe (2013)**：纯配置文件（`.prototxt`）定义网络，推理极快，一度统治 CV 工业界，但难以表达动态序列结构。

### 第二代：静态计算图与工业大爆发期（2015–2018）
- **TensorFlow 1.x (2015，Google)**：采用 **Define-and-Run（静态图 + `Session`）**，凭借 XLA、TensorBoard、TF Serving、TF Lite 与 TPU 生态垄断工业界；但调试困难、API 碎片化（`contrib`/`slim`/`Estimator`/`Keras` 并存）。
- **MXNet / CNTK / PaddlePaddle / Keras**：百花齐放；MXNet 率先探索混合编程，Keras 极大降低了静态图上手门槛。

### 第三代：动态图统治与生态收敛期（2016–2022）
- **Chainer (2015)**：首次提出 **Define-by-Run（动态计算图）**，前向计算即建图。
- **PyTorch (2016，Meta)**：吸收 Torch 底层与 Chainer 动态图思想，凭借“像写 NumPy 一样写神经网络”的极简体验横扫学术界，并迅速反向渗透工业界。
- **格局转折**：Google 在 2019 年发布 **TF 2.0** 转向 Eager + `tf.keras`（配合 `@tf.function` AutoGraph），但 1.x → 2.x 破坏性升级成本高昂，加速社区全面倒向 PyTorch；同期 MindSpore、OneFlow 等探索动静统一与自动并行。

### 第四代：编译器驱动 + 大模型原生系统栈时代（2020–2026）
- **底层框架收敛为双范式**：
  - **PyTorch 2.x（绝对主流）**：`torch.compile` 实现“写 Eager 动态图，跑静态融合 Triton Kernel”，同时原生补齐 `FlexAttention`、`DTensor` / `FSDP2` 与 FP8。
  - **JAX（Google 阵营 & 大规模研究）**：纯函数变换（`grad`/`jit`/`vmap`/`shard_map`）+ **XLA** 编译器，天然契合 TPU 与 SPMD 自动并行。
  - **垂直新锐**：Apple **MLX**（Apple Silicon 统一内存）、**tinygrad**（极简 IR 编译器）、**Candle / Burn**（Rust 推理）。
- **框架之上长出大模型专用系统层**：
  - **算子层**：Triton / CUTLASS / FlashAttention / Liger-Kernel
  - **训练并行层**：TorchTitan (`FSDP2`) / Megatron-LM / DeepSpeed
  - **推理引擎层**：vLLM / SGLang / TensorRT-LLM / llama.cpp

---

## 二、TensorFlow 演进简史与当前定位

1. **历史功勋**：奠定了工业级深度学习生产闭环标准（SavedModel、TFX、TensorBoard、XLA 编译器、移动端推理）。
2. **让出主导权的原因**：TF 1.x 静态图调试心智负担过重 + 1.x 到 2.x 生态割裂，错失了 Transformer 与开源 LLM 爆发的黄金窗口。
3. **当前定位**：Google 前沿大模型研发（Gemini 等）已全面转向 **JAX + XLA**；TensorFlow 进入稳定维护期，核心价值留在既有企业存量服务与端侧推理（TFLite 演进为 **LiteRT**，Keras 3 转向支持多后端）。

---

## 三、PyTorch 深度演进与核心架构拆解（重点）

PyTorch 的成功分为两个时代：**1.x 靠“极致开发体验”赢下生态，2.x 靠“无侵入式编译架构”赢下硬件性能与 LLM 基建**。

### 第一代：PyTorch 0.1–1.x（2016–2022）——极简四层底座
1. **ATen（C++ 张量核心库）**：所有 CPU/CUDA 算子的底层实现，Python 封装极薄。
2. **Autograd（动态反向磁带）**：前向执行时动态记录计算图，原生支持任意 Python 控制流与断点调试。
3. **Dispatcher（算子分发器）**：统一管理算子在不同设备（CPU/CUDA/MPS/XLA）与模式（Autograd/AMP/vmap）下的路由，解耦前端与硬件后端。
4. **基础训练设施**：DDP（分布式数据并行）与 AMP（自动混合精度）极大降低多卡与混合精度门槛。

> **1.x 时代的瓶颈**：纯 Eager 模式逐算子发射 CUDA kernel，导致频繁 Python 调度开销和大量 HBM 往返读写；早期 TorchScript 静态导出限制极严、侵入性强，难以普及。

---

### 第二代：PyTorch 2.0–2.x（2023–2026）——`torch.compile` 编译栈革命

PyTorch 2.x 用一行 `model = torch.compile(model)` 实现了“不改代码、获得静态图融合性能”，核心由 **四大组件** 串联：

```mermaid
flowchart LR
    Py["标准 PyTorch Python 代码"] --> Dynamo["1. TorchDynamo\nPEP 523 字节码级安全抓图"]
    Dynamo --> AOT["2. AOTAutograd\n前向 + 反向联合捕获"]
    AOT --> Prim["3. PrimTorch\n2000+ 算子归约至 ~250 原语"]
    Prim --> Ind["4. TorchInductor\n自动算子融合并生成 Triton Kernel"]
    Ind --> GPU["GPU 高效执行 (SRAM Tiling)"]
```

1. **TorchDynamo**：在 Python 字节码层（PEP 523 Frame Evaluation）拦截并捕获 FX 计算图；遇到不支持的动态 Python 逻辑时，不报错崩溃，而是安全插入 **Graph Break** 退回 Python 执行，保证 100% 兼容性。
2. **AOTAutograd**：提前将**前向图与反向图联合捕获**，使编译器能够跨前反向做全局显存规划与算子融合。
3. **PrimTorch**：将 2000+ 庞杂算子归约分解为 ~250 个基础原语算子，极大降低后端适配复杂度。
4. **TorchInductor**：默认编译后端，在 GPU 上直接生成 **OpenAI Triton** 融合 kernel（将 RMSNorm、RoPE、SwiGLU 等访存密集算子融进单次片上 SRAM 读写），典型带来 **20%–50%** 吞吐提升。

---

### PyTorch 2.3–2.6+ 面向现代 LLM 的四大原生能力

1. **Attention 演进：`SDPA` → `FlexAttention`**
   - PyTorch 2.0 引入 `F.scaled_dot_product_attention` 统一调度 FlashAttention / MemEfficient 后端；
   - PyTorch 2.5 引入 **`torch.nn.attention.flex_attention`**：用几行 Python 定义 `mask_mod` / `score_mod`（Document Packing、SWA、Soft-capping），由 Inductor 编译为块稀疏 Triton kernel。
2. **分布式演进：`DDP` → `FSDP1` → `FSDP2 (fully_shard)` + `DTensor`**
   - FSDP2 抛弃 FSDP1 侵入性的 `FlatParameter` 展平拼接，改为基于 **`DTensor`（分布式张量原语）** 的 **Per-Parameter Sharding（逐参数切分）**，与 `torch.compile`、TP、CP 原生正交组合（官方参考栈即 **TorchTitan**）。
3. **低精度与稀疏原生化**
   - 原生 `torch.float8_e4m3fn` / `e5m2` + **`torchao`**（FP8 训练与 INT4/FP4 量化）；
   - **`torch._grouped_mm`** 原生支持 MoE 专家并行向量化计算。
4. **导出与端侧部署革新**
   - 用 **`torch.export`**（无 Graph Break 整图导出）+ **ExecuTorch** 取代旧版 TorchScript。

---

## 四、现代三大框架定位对比与 `spark` 工程规范

| 框架 | 当前定位 | 核心优势 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **PyTorch 2.x** | **LLM 与开源 AI 绝对标准** | 动态易调试 + `torch.compile` 高性能 + `FlexAttention`/`FSDP2` + 最大开源生态 | 几乎所有 LLM 研究、预训练、后训练与开源开发 |
| **JAX** | **Google 阵营与大规模研究** | 纯函数变换 + XLA 极致编译 + TPU 原生最佳拍档 | Google TPU 集群训练、前沿算法研究 |
| **TensorFlow** | **存量工业与端侧部署** | 成熟 SavedModel / LiteRT 生态 | 既有企业系统维护、移动/IoT 端侧推理 |

### 对 `spark` 项目的直接工程规范
- **零 Graph Break 习惯**：模型 `forward` 中禁止 `.item()`、数据依赖 Python 分支和动态 shape 抖动，确保 `torch.compile` 整图编译；
- **原生现代 API 优先**：优先使用 `FlexAttention`（Document Packing / SWA）与 `enable_gqa=True`，避免手写低效 mask 或 K/V 拷贝；
- **面向多卡的干净边界**：单卡阶段保持模块纯粹，未来扩展多卡直接对接原生 **`FSDP2 (fully_shard)`**，不引入沉重外部并行框架。
