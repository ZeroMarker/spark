# AI / LLM 前沿方向与宏观趋势（2026–2028）

> 综合 [人工智能方向全景](ai-landscape.md)、[LLM 演进](llm-evolution.md)、[GPU 演进](gpu-evolution.md) 与 [2025–2026 前沿新技术追踪](frontier-2025-2026.md)，提炼出决定未来 2–3 年技术格局的 **八大核心前沿方向与宏观趋势**，作为长期技术雷达与 `spark` 演进视野参考。

---

## 全景趋势总览

```mermaid
flowchart TD
    Core["未来 2-3 年核心竞争公式\n架构智能密度 × 自博弈进化能力 × 软硬件协同效率"] --> T1["1. 三维 Scaling 协同\nTest-Time / RLVR / 在线自适应"]
    Core --> T2["2. 全维度架构革新\n序列稀疏 × MoE宽度 × 深度AttnRes/Looped"]
    Core --> T3["3. 数据自主进化\n合成课程 → 零数据自博弈 → 代码进化"]
    Core --> T4["4. 精度极限下探\nFP8 → NVFP4 & 原生 1.58-bit"]
    Core --> T5["5. 硬件与算子跃迁\n机柜超节点 NVL72/Rubin + Tile 原生编程"]
    Core --> T6["6. 推理架构集群化\nPD分离 + 全局KV池 + MTP投机解码"]
    Core --> T7["7. 协议化多 Agent\nMCP / A2A 标准 + 自主软件工程"]
    Core --> T8["8. 物理与科学智能\nOmnimodel + 世界模型 + VLA + AI4S"]
```

---

## 一、Scaling 范式从“单一预训练”走向“三维协同扩展”
- **旧范式瓶颈**：单纯依赖互联网静态文本堆参数量（Pre-training Scaling）已逼近公开语料上限。
- **新趋势**：
  1. **推理时算力扩展（Test-Time Compute）**：通过显式长思维链（Long CoT）、树搜索或**隐空间循环深度（Looped Transformer / Ouro）**，按任务难度动态分配推理算力；
  2. **可验证强化学习（RLVR）扩展**：从 GRPO 演进至 **DAPO**、**Agentic RL** 与 **Generative Reward Models（GenRM）**，把数学、代码与工具执行环境变成无穷尽的自动训练场；
  3. **在线自适应（TTT / SEAL）**：模型在推理和部署后仍可动态更新记忆或自主改写权重，迈向真正的持续学习。

## 二、模型架构从“序列内卷”走向“全维度协同革新”
- **序列维度**：告别纯 $O(N^2)$ Full Attention，走向 **原生端到端稀疏（DeepSeek NSA / Moonshot MoBA）** 与 **新一代门控线性注意力（Gated DeltaNet-2 / Kimi Linear / RWKV-7）** 混合，压平长上下文 KV Cache 成本。
- **宽度维度**：细粒度路由专家 + 共享专家 + **Aux-Loss-Free 动态偏置均衡**成为超大规模模型标配。
- **深度维度（2026 新爆发点）**：打破沿用 10 年的固定残差加法与独立层堆叠——**Block AttnRes（深度注意力残差，Kimi）** 消除 PreNorm 深度稀释；**Looped Transformer（Ouro）** 用共享权重循环深度实现小参数越级推理。
- **底层范式挑战**：**BLT（无分词器动态字节分块）**、**COCONUT（连续隐空间思维链）** 与 **Diffusion LLM（LLaDA 离散扩散并行生成）** 正从根本上挑战“BPE + 纯左到右自回归”的统治地位。

## 三、数据范式从“人类语料开采”走向“合成、自博弈与自主进化”
- **提纯与课程化**：模型质量打分过滤（FineWeb-Edu）+ 多级去重 + WSD 退火期合成教科书/拒绝采样课程成为现代训练标配。
- **突破人类标注天花板**：从静态语料走向 **零人类数据自博弈（Absolute Zero Reasoner）**、**代码进化发现新算法（AlphaEvolve）**与**自我改写权重（SEAL）**，由确定性执行环境驱动模型自主出题、解题与演化。

## 四、数值精度极限下探：从 BF16 / FP8 走向 NVFP4 与原生 1.58-bit
- **集群训练与推理**：FP8 块级缩放全面普及，依托 Blackwell 原生算力进一步向 **NVFP4 训练与 RL（如 QeRL）** 下探；
- **端侧极简计算**：**BitNet b1.58（2B4T）** 验证了原生三值权重 $\{-1, 0, +1\}$ 规模化可行性，让强能力模型在亚 GB 内存与消费级 CPU 上极低能耗运行成为现实。

## 五、GPU 硬件与算子生态：迈向“机柜级超节点 + Tensor-Native Tile 编程”
- **硬件形态**：从单卡走向机柜级高带宽统一内存域（**Blackwell NVL72 → Rubin / HBM4**），整柜即一张逻辑大卡，专服务万亿 MoE 专家并行与超长上下文；
- **算子编程跃迁**：彻底告别手写底层 Thread 级 CUDA，转向 **块/张量级 Tile 抽象（Triton / TileLang / CuTe-DSL / NVIDIA CUDA cuTile）** + **NVSHMEM 异步通信隐藏（DeepEP）** + **FlashAttention-4 异步流水线**，同时 **LLM 自动生成与调优 GPU Kernel** 成为系统新方向。

## 六、推理服务架构：PD 分离 + 全局 KV 内存池 + 原生投机解码
- **引擎融合收敛**：vLLM V1 与 SGLang 共同确立现代服务底座——PagedAttention、Chunked Prefill、**RadixAttention 树状前缀复用**、零开销 CPU 调度与压缩状态机结构化输出；
- **集群级演进**：**Prefill-Decode（PD）物理分离** + 跨机 DRAM/SSD **全局 KV Cache 池化（Mooncake 范式）** + 预训练自带的 **MTP 原生投机解码**，将单瓦特、单美元 Token 吞吐推向极限。

## 七、应用形态：协议化多 Agent 协作与自主软件工程
- **开放协议定型**：**MCP（含 MCP Apps 交互式 UI）** 与 **A2A（Agent-to-Agent）** 确立为 Agent 时代的“HTTP 级标准”，终结碎片化胶水对接；
- **落地主战场**：Coding Agent、Deep Research 与 Computer Use 从“单轮补全”进化为“长程规划 → 调工具执行 → 自动验证纠错”的闭环自主系统。

## 八、物理智能与科学发现：全模态 Omnimodel + 世界模型 + VLA
- **全模态统一**：终结“VLM 看 + Diffusion 画”拼装管线，**BAGEL (MoT) / Janus-Pro / Transfusion** 用单一主干统一多模态理解、自由编辑与视频生成；
- **Physical AI 与 AI for Science**：**世界模型（NVIDIA Cosmos 3）+ VLA** 让机器人在虚拟物理仿真中先推演再真机执行；生命科学（AlphaFold 3）、气象（GraphCast）、数学与算法/芯片设计（AlphaEvolve）全面进入 AI 闭环加速科研时代。

---

## 战略判断总结

未来 2–3 年，AI 竞争的核心不再是谁能堆出更大的单次静态稠密模型，而是三者的乘积：
$$\text{综合竞争力} = \text{架构智能密度 (AttnRes / Looped / MLA / MoE)} \times \text{可验证自博弈进化 (RLVR / AZR)} \times \text{软硬件 Tile 协同效率 (FP4 / DeepEP / PD分离)}$$
