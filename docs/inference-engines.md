# LLM 推理引擎解析（重点：vLLM 与 SGLang）

> 拆解现代大语言模型推理服务的底层瓶颈与核心调度算法，重点对比 **vLLM** 与 **SGLang** 两大开源主力引擎，并补全 TensorRT-LLM 与 llama.cpp 在整个推理生态中的定位，明确 `spark` 导出后如何无缝接入推理服务栈。

---

## 一、底层痛点：为什么原生 PyTorch 做不好 LLM 服务？

LLM 自回归生成分为两个硬件特性截然相反的阶段：

```mermaid
flowchart LR
    Req["输入 Prompt"] --> Prefill["1. Prefill 阶段\n并行计算全部输入 token\nCompute-bound (吃 Tensor Core)\n决定首字延迟 TTFT"]
    Prefill --> KV["写入 KV Cache"]
    KV --> Decode["2. Decode 阶段\n逐 token 自回归生成\nMemory-bandwidth-bound (卡 HBM 带宽)\n决定单字延迟 TPOT"]
```

如果直接使用原生 PyTorch (`model.generate`) 提供线上服务，会立刻撞上三大瓶颈：
1. **KV Cache 显存碎片化严重（浪费 60%–80%）**：传统静态分配必须按 `max_seq_len` 预留连续显存块，导致大量内部与外部碎片，极大限制并发数。
2. **Static Batching 尾部空等**：同批请求必须等最长那条生成结束才能一起释放，GPU 算力严重空转。
3. **公共前缀重复计算**：多轮对话、长 System Prompt、Few-shot 与 Agent 工具调用循环中，相同前缀反复 Prefill，浪费大量算力。

---

## 二、vLLM 核心原理与演进

由 UC Berkeley Sky Computing Lab 发起，是目前开源社区**模型覆盖最全、硬件适配最广、企业级生产最成熟**的推理引擎基准。

### 核心技术栈
1. **PagedAttention（分页注意力）**：
   - 借鉴操作系统**虚拟内存分页**机制，将 KV Cache 切分为固定大小的 Block（如每块 16 个 token），物理显存**无需连续**，通过 Block Table 建立逻辑到物理映射；
   - 几乎消除显存碎片，并发吞吐提升数倍，并天然支持并行采样 / Beam Search 下的 Copy-on-Write 物理块共享。
2. **Continuous Batching（迭代级连续批处理）**：
   - 在每个解码步（iteration）动态插入新请求、剔除已完成请求，消除尾部空等。
3. **Chunked Prefill（分块预填充）**：
   - 将超长 Prompt 切分为小块，与正在进行的 Decode 请求混批执行，防止长 Prefill 阻塞在线用户的 Decode 延迟（稳定 TPOT），同时提高计算密度。
4. **vLLM V1 架构重构（2025）**：
   - 重写核心引擎与多进程调度环，大幅压低 CPU 调度开销；原生一体化整合 Chunked Prefill、Automatic Prefix Caching（APC）、Speculative Decoding（含 MTP）、多模态以及大规模集群的 **Prefill-Decode（PD）分离** 与 MoE 专家并行（EP）。

---

## 三、SGLang 核心原理与演进

由 LMSYS 团队发起，以**极致吞吐、原生树状前缀复用、零开销调度与前沿架构首日优化**著称。

### 核心技术栈
1. **RadixAttention（基数树前缀缓存）**：
   - 将所有历史请求的 KV Cache 统一组织在一棵 **Radix Tree（压缩前缀树）** 中，配合 **LRU 淘汰策略**；
   - 在多轮对话、长 System Prompt、Agent 多分支探索、Few-shot 与 Tree-of-Thought 等场景下，自动命中并复用任意长度的公共前缀，大幅降低 TTFT 与计算成本。
2. **Zero-Overhead Batch Scheduler（零开销 CPU 调度器）**：
   - 让 CPU 提前一步准备好下一轮 Decode 迭代的输入元数据，与当前步 GPU 计算完全异步重叠，几乎消除 Python 层调度延迟（在高并发与小模型场景下优势显著）。
3. **Compressed FSM（压缩有限状态机）结构化输出**：
   - 针对 JSON Schema / 正则约束解码，预编译状态转移表并合并确定性单路径 token（一次性跳过固定语法片段如 `{"name": "`），相比传统逐 token 掩码校验提速数倍。
4. **前沿架构极限优化（如 DeepSeek-V3/R1）**：
   - 在 **MLA 权重吸收、FP8 矩阵核、大规模 PD 分离 + DeepEP（专家并行）+ Data Parallel Attention** 等前沿架构上落地极快，常在大规模高吞吐集群基准中领跑。

---

## 四、推理生态全景对比（vLLM / SGLang / TensorRT-LLM / llama.cpp）

| 维度 | **vLLM** | **SGLang** | **TensorRT-LLM** | **llama.cpp / Ollama** |
| :--- | :--- | :--- | :--- | :--- |
| **核心招牌技术** | **PagedAttention** + V1 统一调度 | **RadixAttention** + 零开销调度 + Compressed FSM | NVIDIA TensorRT 图编译 + 极致手写 CUDA 核 | 纯 C/C++ + **GGUF 量化**，零 Python 依赖 |
| **前缀复用能力** | APC（块哈希前缀缓存） | 原生 **Radix Tree**（多轮/Agent 极强） | 支持 KV Cache 复用 | 基础 Prompt 缓存 |
| **结构化输出** | 支持（Outlines / xgrammar） | 原生深度融合（Compressed FSM + xgrammar） | 基础支持 | Grammar (GBNF) 约束 |
| **模型与硬件生态** | **最全**（GPU / TPU / ROCm / 昇腾等） | 主流大模型快（尤其 DeepSeek/Qwen/Llama） | 强绑定 NVIDIA GPU | 全平台端侧（CPU / Apple Silicon / 单消费卡） |
| **典型选型定位** | 企业级通用推理平台、多模型混部首选 | 极致吞吐、高频 Agent/多轮前缀复用、强结构化输出首选 | NVIDIA 集群极致延迟/吞吐压榨 | 本地开发、个人电脑与边缘端侧部署 |

---

## 五、与 `spark` 项目的衔接

- **标准 Dense 路线（[directions.md](directions.md) 方案 A）**：只要 `spark` 在架构细节上对齐 Llama / Qwen3（HF 半切 RoPE、Pre-RMSNorm、SwiGLU、GQA），并通过轻量导出脚本输出标准 HuggingFace 目录（`config.json` + `model.safetensors` + `tokenizer.json`），即可：
  - **零代码改造直接托管到 vLLM 或 SGLang**，提供高并发 OpenAI 兼容 API；
  - 一键转换为 **GGUF** 格式，在 `llama.cpp` / `Ollama` 上实现消费级本地推理。
- **前沿自定义架构路线（方案 B，如 MLA / MoE）**：可通过自定义 HF `PreTrainedModel` 包装或对齐 DeepSeek 权重命名规范，同样对接 vLLM / SGLang 的 MLA 推理路径进行真实吞吐与 KV Cache 显存压测。
