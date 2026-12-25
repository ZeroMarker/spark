# GPU 发展历史与技术演进

> 梳理 GPU 从固定图形管线到 AI 超级节点（1990s–2026）的宏观演进与核心硬件技术，并重点剖析 **GPU 硬件约束（算力与显存带宽失衡）如何反向塑造现代 LLM 的架构与系统工程**，作为 `spark` 性能调优与 MFU 优化的底层认知参考。

---

## 一、宏观发展脉络（五个阶段）

```mermaid
flowchart LR
    G1["阶段一 1990s-2000\n固定图形管线"] --> G2["阶段二 2001-2005\n可编程着色器与 GPGPU"]
    G2 --> G3["阶段三 2006-2016\nCUDA 与通用并行计算"]
    G3 --> G4["阶段四 2017-2023\nTensor Core 与大模型算力爆发"]
    G4 --> G5["阶段五 2024-2026\nAI 超级节点与低精度全互联"]
```

### 1. 固定功能图形管线时代（1990s–2000）
- **定位**：纯粹的 3D 图形渲染加速器，光栅化、纹理映射等功能固化在硬件中，不可编程。
- **里程碑**：3dfx Voodoo 开启 3D 加速；NVIDIA **GeForce 256 (1999)** 首次提出 **GPU** 概念，将几何变换与光照（T&L）从 CPU 卸载至显卡。

### 2. 可编程着色器与 GPGPU 萌芽（2001–2005）
- **定位**：引入 Vertex Shader 与 Pixel Shader，随后演进为**统一着色器架构（Unified Shader）**，不再硬性划分顶点与像素单元。
- **GPGPU 雏形**：研究者尝试将矩阵数据伪装成纹理贴图，借助 OpenGL / DirectX 图形 API 执行通用科学计算，开发门槛极高。

### 3. CUDA 与通用并行计算时代（2006–2016）
- **历史转折**：NVIDIA **Tesla (G80, 2006)** 推出 **CUDA** 编程模型与 SIMT（单指令多线程）架构，开发者可直接用 C/C++ 编写通用并行程序，GPU 正式成为通用并行计算引擎。
- **深度学习引爆**：
  - 2012 年 AlexNet 在两张 GTX 580 上夺冠 ImageNet，开启深度学习算力时代。
  - **Pascal (P100, 2016)** 首次集成 **HBM2 显存、NVLink 高速互联与原生 FP16 半精度**，专为 AI 训练设计。

### 4. Tensor Core 与大模型算力爆发时代（2017–2023）
- **Volta (V100, 2017)**：首次引入 **Tensor Core**（专用矩阵乘加单元），深度学习算力密度跃升一个数量级。
- **Ampere (A100, 2020)**：引入 **TF32、BF16**、2:4 结构化稀疏与异步拷贝（`cp.async`），奠定 GPT-3 / Llama 时代基础设施基石。
- **Ada Lovelace (RTX 4090 / L4, 2022)** & **Hopper (H100 / H200, 2022–2023)**：
  - 引入 **Transformer Engine** 与硬件级 **FP8**；
  - 引入 **TMA（Tensor Memory Accelerator）** 与 Thread Block Cluster，大幅降低片上搬运开销；
  - H200 升级至 **HBM3e（141 GB，4.8 TB/s）**，缓解大模型显存带宽瓶颈。

### 5. AI 超级节点与低精度全互联时代（2024–2026）
- **Blackwell (B200 / GB200 NVL72, 2024–2025)**：
  - 双裸片 10 TB/s 片间封装互联，引入硬件级 **FP4（NVFP4）**；
  - **机柜级超节点（NVL72）**：通过第 5 代 NVLink + NVSwitch 将 72 张 GPU 互联为统一高带宽内存域，把整柜机器变成“一张逻辑大卡”，专门服务万亿级 MoE 专家并行（EP）与超长上下文推理。
- **多元竞争与后 Blackwell 演进（2025–2026）**：NVIDIA 迈向 Rubin 世代（HBM4 + 更高互联）；同时 AMD Instinct（MI300X / MI325X / MI355X，主打大 HBM 容量）、Google TPU（v5p / v6e / v7，脉动阵列 + 光互联 OCS）及专用推理芯片在每瓦推理性价比上展开全面竞争。

---

## 二、代表性 NVIDIA AI GPU 规格演进速览

| 架构 / 代表卡 | 年份 | 核心精度特性 | 显存类型与带宽 | 片间互联 | 历史意义 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Pascal (P100)** | 2016 | FP16 | HBM2 (~732 GB/s) | NVLink 1 (160 GB/s) | 首款面向深度学习的 HBM + NVLink 加速卡 |
| **Volta (V100)** | 2017 | FP16 Tensor Core | HBM2 (~900 GB/s) | NVLink 2 (300 GB/s) | 首代 Tensor Core，开启矩阵专用加速 |
| **Ampere (A100)** | 2020 | **BF16** / TF32 / 2:4 稀疏 | HBM2e (~2.0 TB/s) | NVLink 3 (600 GB/s) | BF16 普及，GPT-3 / Llama 时代主力 |
| **Ada (L4 / 4090)** | 2022 | **BF16 / FP8** | GDDR6 / 6X (300 GB/s / 1 TB/s) | PCIe Gen4 | 高性价比单卡推理与轻量训练标杆 |
| **Hopper (H100 / H200)** | 2022–23 | **FP8 Transformer Engine** + TMA | HBM3 / HBM3e (3.35 / 4.8 TB/s) | NVLink 4 (900 GB/s) | 万卡集群与 FP8 预训练标杆 |
| **Blackwell (B200 / NVL72)** | 2024–25 | **FP4 (NVFP4)** / FP8 | HBM3e (~8.0 TB/s) | NVLink 5 (**1.8 TB/s** × 72 卡) | 机柜级超节点，面向万亿 MoE 与长推理 |

---

## 三、核心硬件技术维度演进

### 1. 计算单元：从标量/向量到专用矩阵引擎
- **CUDA Core (SIMT)**：32 线程组成一个 Warp 同步执行，擅长通用标量/向量运算。
- **Tensor Core (MMA → WGMMA)**：硬件级小矩阵乘加指令，从 Volta 的 Warp 级同步 MMA 演进到 Hopper/Blackwell 的 Warp Group 级异步大矩阵执行（WGMMA），单芯片矩阵算力提升两个数量级以上。
- **Transformer Engine**：硬件协同动态缩放因子，让 FP8 / FP4 在极低位宽下依然保持稳定训练与推理精度。

### 2. 数值精度演进（以位宽换算力与带宽）
$$\text{FP64 / FP32} \longrightarrow \text{FP16 (需 GradScaler)} \longrightarrow \text{BF16 (免溢出)} \longrightarrow \text{FP8 (E4M3/E5M2)} \longrightarrow \text{FP4 (MXFP4/NVFP4)}$$
- **核心收益**：位宽每减半，理论矩阵吞吐翻倍、显存占用减半、HBM 访存压力减半。
- **关键转折**：**BF16** 保留与 FP32 相同的 8-bit 指数位，彻底消除 FP16 溢出隐患；**FP8 / FP4** 通过细粒度块级缩放（Block-wise / Microscaling）维持数值动态范围。

### 3. 存储层级与“内存墙（Memory Wall）”
GPU 内部存储呈现陡峭的容量-带宽金字塔：
- **Register / Shared Memory (SRAM)**：容量极小（每 SM 数百 KB），但带宽高达 **几十 TB/s**、延迟极低；
- **L2 Cache**：几十 MB 级，居中缓冲；
- **HBM / GDDR（全局显存）**：容量大（24–192 GB），但带宽相对算力严重滞后（0.3–8 TB/s）。

> **核心矛盾**：过去十年 GPU **矩阵算力增长了 >100×，但显存带宽只增长了 ~10×**。算术强度平衡点（FLOPs / Byte）不断抬高，导致大量逐元素算子（Norm、Activation、Softmax）和标准 Attention 全部卡在 **HBM 带宽墙** 上，而非计算单元上。

### 4. 片间与跨机互联
- **单机内**：PCIe Gen3/4/5（32–64 GB/s）→ **NVLink 1–5**（单卡双向带宽 160 GB/s → 900 GB/s → **1.8 TB/s**）+ NVSwitch 全互联。
- **跨机集群**：InfiniBand (HDR/NDR/XDR) / RoCEv2 + GPUDirect RDMA，支撑分布式 3D 并行（DP / TP / PP）、Context Parallel (CP) 与大规模 MoE 的 All-to-All 专家通信。

### 5. 软件栈与编译器演进
- **底层手写库**：CUDA C++ + cuBLAS + cuDNN（极致性能但定制门槛高）。
- **开源模板与块级 DSL**：**CUTLASS / CuTe**（现代 C++ 矩阵抽象）与 **OpenAI Triton**（用 Python 编写基于 SRAM Tiling 的高性能融合算子）。
- **自动图编译**：**PyTorch 2.x `torch.compile`（TorchInductor）** 自动融合零散算子并生成 Triton kernel，大幅降低手工优化成本。

---

## 四、硬件演进如何反向塑造现代 LLM 与 `spark` 工程

现代 LLM 几乎所有核心算法与系统优化，本质上都是在**顺应 GPU 的计算/带宽特性**：

| LLM 关键技术 | 对应的 GPU 硬件痛点 | 工程收益 |
| :--- | :--- | :--- |
| **FlashAttention / FlexAttention** | HBM 带宽远低于 SRAM | 在片上 SRAM 分块计算（Tiling），不把 $O(N^2)$ 注意力矩阵写回 HBM |
| **Fused Linear Cross-Entropy** | 物化 `(B, T, V)` logits 耗尽显存与带宽 | 流式分块融合计算，单卡可省 3–6 GiB 显存并提速 |
| **GQA / MLA / SWA** | Decode 阶段是 **Memory-bandwidth-bound** | 压缩 KV Cache 体积，直接拉高长上下文推理吞吐与并发上限 |
| **Continuous Batching / 投机解码** | 单条请求 Decode 算术强度极低，Tensor Core 严重空转 | 合并多请求或一次验证多个候选 token，提高算术强度（FLOPs/Byte） |
| **维度对齐 64 / 128 / 256 倍数** | Tensor Core Tile 尺寸与 HBM 合并访存对齐 | 避免尾部低效计算（Wave Quantization），压榨矩阵吞吐 |
| **`torch.compile` + 算子融合** | 零散小算子导致频繁 HBM 读写与 kernel launch 开销 | 将 Norm / RoPE / 激活等访存密集算子融合进单次 SRAM 读写 |

### 对 `spark` 单卡实践（L4 / 4090）的直接启示
- **Prefill / 训练是 Compute-bound，Decode 是 Memory-bound**：训练期提升 MFU 的核心是减少无用 HBM 往返与 Python 开销，让 Tensor Core 持续满载。
- **Colab L4 特性**：L4（Ada 架构，24 GB GDDR6，原生支持 `bf16` / `fp8`）的显存带宽仅 **~300 GB/s**，带宽瓶颈比 A100/H100 更明显。因此在 `spark` 中优先落地 **`bf16` + `torch.compile` + `FlexAttention` + Fused Cross-Entropy + 128/256 维度对齐**，是从前序 `attention` 的 39% MFU 继续向上突破的关键。
