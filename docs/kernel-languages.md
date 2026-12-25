# 算子语言（GPU Kernel DSL）历史与演进

> 梳理 GPU / AI 算子编程语言从底层线程级 CUDA 到现代块级 Python DSL（Triton / TileLang / CuTe DSL）的演进历史，建立在 `spark` 等 LLM 工程中进行算子性能优化的**性价比选型阶梯**。

---

## 一、宏观四代演进脉络

算子语言演进的核心主线是 **编程抽象粒度不断抬升（Thread → Warp → Block/Tile → 自动图编译）**，目标是在不牺牲硬件极限吞吐的前提下，将算子开发成本从数千行底层代码压缩到几十行 Python。

```mermaid
flowchart LR
    K1["第一代 2006-2016\nThread 级 SIMT\nCUDA C++ / PTX / OpenCL"] --> K2["第二代 2017-2020\n算法-调度分离 & 图编译\nHalide / TVM / XLA / MLIR"]
    K2 --> K3["第三代 2021-2024\nBlock/Tile Python DSL\nTriton / CUTLASS-CuTe / Pallas"]
    K3 --> K4["第四代 2024-2026\n精细 Tile & 新硬件原语\nTileLang / ThunderKittens / CuTe DSL / AI 写算子"]
```

### 第一代：底层线程级编程（Thread-Level / SIMT，2006–2016）
- **代表语言**：**CUDA C++ / PTX / SASS**（NVIDIA）、**OpenCL**（跨厂商但生态碎片）、**HIP**（AMD 对标 CUDA）。
- **核心心智**：直接控制单个 Thread / Warp / Thread Block，手写 Shared Memory 搬运、`__syncthreads()` 同步、内存合并访存与 Bank Conflict 规避。
- **优缺点**：性能上限最高，但开发与维护成本极高（高效 GEMM / Attention 往往需数千行调优代码，且跨 GPU 架构迁移困难）。

### 第二代：算法与调度分离 & 图编译器（Schedule-based DSL，2017–2020）
- **代表框架/IR**：**Halide**（首创“算法 Algorithm 与调度 Schedule 分离”）→ **Apache TVM (TE / AutoTVM / Ansor)**、**XLA (HLO)**、**MLIR**（Google 提出的多层中间表示，成为现代 AI 编译器通用底座）。
- **核心心智**：先用数学公式描述算什么，再通过 `split / tile / vectorize / unroll` 等原语自动搜索最优 GPU 调度。
- **局限**：自动搜索耗时长、对动态形状支持弱，且难以优雅表达新一代 GPU 复杂的异步矩阵指令（Tensor Core / TMA）。

### 第三代：块级（Block/Tile-Level）编程与 Python DSL 爆发（2021–2024）
- **OpenAI Triton (2021) —— 历史性转折**：
  - **范式跃迁**：彻底告别“思考单个 Thread”，改为 **面向 Block / Tile（分块张量）编程**。开发者用 Python 描述数据块在 HBM 与片上 SRAM 之间的加载、计算与写回，编译器自动完成线程映射、Shared Memory 分配与指令流水。
  - **生态地位**：几十行 Python 即可写出媲美手写 CUDA 的融合算子，直接成为 **PyTorch `torch.compile` (TorchInductor)** 和 **Liger-Kernel** 的核心代码生成后端。
- **CUTLASS / CuTe (NVIDIA)**：
  - 面向极致性能的现代 C++ 模板库；**CuTe** 提出极具美感的 **Layout 代数**，将多维张量映射、Swizzle（防 Bank Conflict）、Tensor Core MMA 与异步搬运抽象为可组合数学对象，成为 **FlashAttention-2/3** 等顶级算子的底层基石。
- **Pallas (JAX)**：Google 推出的块级自定义算子 DSL，一套 Python 语法同时编译到 TPU（Mosaic）与 GPU（Triton）。

### 第四代：精细 Tile 控制、新硬件原语与 AI 自动写算子（2024–2026）
随着 **Hopper (TMA / WGMMA / Warp Specialization)** 与 **Blackwell (Tensor Memory / FP4)** 微架构高度复杂化，纯黑盒自动调度容易损失最后 15%–30% 的极限吞吐，催生新一轮演进：
- **TileLang（北大/微软）**：基于 Python 的显式 Tile 编程语言，在保持 Triton 级可读性的同时暴露更精细的内存布局与流水线控制（在 DeepSeek MLA、线性注意力等前沿算子中表现突出）。
- **ThunderKittens（Stanford）**：以 **Warp 级 16×16 Tile** 为核心原语的极简 C++ 嵌入式框架，大幅降低压榨 Hopper/Blackwell 极限算力的门槛。
- **NVIDIA CuTe DSL (Python) / cuTile**：NVIDIA 官方将 CuTe 抽象与 Tile 编程模型带入 Python，正面回应 Triton 与多代新硬件编程复杂度。
- **PyTorch Helion / Triton Gluon**：在 Triton 之上提供更贴近 PyTorch 语义的自动调优 DSL（Helion），在之下开放更细粒度的布局控制（Gluon）。
- **Mojo (Modular)**：基于 MLIR + Python 语法，试图用统一语言打通高层 AI 代码与底层 CPU/GPU 系统级算子。
- **LLM 自动生成算子（KernelBench 等）**：结合编译器与真实硬件 Profiler 反馈进行强化学习，让大模型自动编写与调优 Triton / CUDA kernel 成为前沿热点。

---

## 二、核心算子语言与抽象层级对比

| 抽象层级 | 代表语言 / 工具 | 开发效率 | 硬件极限性能 | 典型适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **自动图编译** | `torch.compile` (Inductor) / XLA | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 80%+ 日常逐元素融合（Norm / RoPE / SwiGLU） |
| **Block/Tile Python DSL** | **Triton** / **TileLang** / Pallas / cuTile | ⭐⭐⭐⭐ | ⭐⭐⭐⭐☆ | 自定义融合算子（Fused CE、MLA、线性注意力） |
| **Warp/Tile C++ 模板** | **CUTLASS / CuTe** / ThunderKittens | ⭐⭐ | ⭐⭐⭐⭐⭐ | 基础设施级极致算子（FlashAttention-3、DeepGEMM） |
| **Thread 级底层** | **CUDA C++ / PTX / SASS** | ⭐ | ⭐⭐⭐⭐⭐ | 微架构极限压榨、特定通信/非规则算子 |
| **编译器基础设施** | **MLIR** / LLVM / TVM | —（面向编译器开发者） | — | 跨 GPU / TPU / NPU 统一编译中台 |

---

## 三、对 `spark` 的实用算子优化选型阶梯

在 LLM 工程实践中，应严格遵循 **“四级性价比阶梯”**，避免过早陷入底层 CUDA 维护泥潭：

1. **第一级（默认首选）**：干净的原生 PyTorch 2.x + **`torch.compile` + `FlexAttention`**（Inductor 自动生成 Triton 融合 kernel，覆盖绝大多数访存密集算子）。
2. **第二级（成熟生态复用）**：直接接入经过充分验证的开源融合库（如 **Liger-Kernel** 解决 Fused Linear Cross-Entropy 显存瓶颈，或 **FlashAttention**）。
3. **第三级（研究型自定义）**：仅在探索全新架构（如自定义 **Linear Attention / MLA / MoE grouped kernel**）且原生 PyTorch 存在明显瓶颈时，使用 **Triton 或 TileLang** 手写百行级融合算子。
4. **第四级（引擎级压榨）**：仅当构建工业底层引擎（如 vLLM / SGLang / DeepGEMM）并面向 Hopper/Blackwell 榨干最后 10% 硬件算力时，才下沉到 **CUTLASS / CuTe / PTX**。
