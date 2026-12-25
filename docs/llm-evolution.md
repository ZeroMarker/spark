# LLM 发展历史与技术演进

> 梳理大语言模型（LLM）从前 Transformer 时代至今（2013–2026）的宏观脉络与核心技术演进，明确 `spark` 在整个技术演进谱系中所处的位置——**继承哪些现代共识、舍弃哪些历史包袱**。

---

## 一、宏观发展脉络（五个阶段）

```mermaid
flowchart LR
    P1["阶段一 2013-2016\n词向量与 RNN+Attention"] --> P2["阶段二 2017-2019\nTransformer 与三线分流"]
    P2 --> P3["阶段三 2020-2022\nScaling Law 与 RLHF 对齐"]
    P3 --> P4["阶段四 2023-2024\n开源爆发与现代架构收敛"]
    P4 --> P5["阶段五 2024末-2026\n推理时扩展与高效/Agent 时代"]
```

### 1. 前 Transformer 时代（2013–2016）：分布式表示与序列建模
- **词向量突破**：Word2Vec (2013)、GloVe (2014) 将离散词映射到稠密语义空间。
- **序列建模**：RNN / LSTM / GRU 配合 Seq2Seq 成为机器翻译与序列生成主流，但受限于串行计算（难以并行扩展）和长程梯度消失。
- **注意力机制萌芽**：Bahdanau Attention (2014)、Luong Attention (2015) 允许解码器动态关注输入序列的不同位置，为后续彻底抛弃循环结构埋下伏笔。

### 2. Transformer 与预训练范式确立（2017–2019）
- **架构奇点**：*Attention Is All You Need* (2017) 提出纯自注意力架构 **Transformer**，彻底解锁 GPU 大规模并行训练。
- **三条路线分流**：
  - **Encoder-only**：BERT (2018)、RoBERTa，主打掩码语言建模（MLM），统治 NLU 理解任务。
  - **Encoder-Decoder**：T5、BART (2019)，统一“文本到文本”范式。
  - **Decoder-only**：GPT-1 (2018)、GPT-2 (2019)，坚持纯自回归下一词预测（NTP），初现 Zero-shot 泛化能力。

### 3. Scaling Law 与涌现时代（2020–2022）
- **规模定律**：Kaplan Scaling Laws (2020) 与 DeepMind **Chinchilla Scaling Laws (2022)** 揭示了参数量 $N$、数据量 $D$ 与算力 $C$ 的幂律关系；Chinchilla 指出早期模型普遍“参数过大、训练 token 不足”，推动行业转向数据优先。
- **上下文学习（ICL）**：GPT-3 (175B, 2020) 证明无需梯度更新，仅靠 Prompt 中的少样本示例即可完成新任务。
- **对齐引爆通用交互**：InstructGPT (2022) 与 **ChatGPT (2022.11)** 引入 **SFT + RLHF (PPO)**，让模型从“文本续写器”蜕变为“指令遵循助手”。

### 4. 开源爆发与现代架构收敛（2023–2024）
- **开源追赶闭源**：Meta LLaMA / Llama 2 / Llama 3、Mistral / Mixtral、Qwen、DeepSeek 等推动开源生态全面成熟。
- **架构高度收敛**：Decoder-only 成为绝对主流，现代组件定型为 **Pre-RMSNorm + RoPE + SwiGLU + GQA**。
- **能力边界扩张**：上下文窗口从 2K/4K 跃升至 128K–1M+；原生多模态（GPT-4o、Gemini 1.5/2.0、Qwen-VL）打通文本、图像、音频与视频。

### 5. 推理范式跃迁与极致效率时代（2024 末–2026）
- **Test-Time Compute Scaling（推理时扩展）**：OpenAI o1/o3 与 **DeepSeek-R1** 开启第二条 Scaling 曲线——通过大规模 **RLVR（可验证奖励强化学习，如 GRPO）**，让模型涌现长思维链（Long CoT）、自我验证与回溯纠错能力。
- **稀疏与高效架构普及**：**DeepSeek-V3** 验证了细粒度 MoE + Aux-Loss-Free 负载均衡 + MLA（多头潜在注意力）+ FP8 混合精度的极高性价比；Hybrid Attention（SWA / Linear Attention + Full Attention）成为长上下文新趋势。
- **小模型越级与 Agent 化**：借助高质量过滤数据、合成教科书与蒸馏，小参数模型（100M–7B，如 SmolLM、Qwen3 小尺寸）能力大幅跃升；应用重心从“单轮聊天”转向 **Coding / 工具调用 / 自主 Agent**。

---

## 二、核心架构演进

| 模块 | 早期（2017–2020） | 经典现代（2023–2024） | 前沿演进（2025–2026） |
| :--- | :--- | :--- | :--- |
| **整体范式** | Encoder-Decoder / Encoder-only | 纯 Decoder-only | Decoder-only（Dense / 稀疏 MoE / 混合序列层） |
| **归一化** | Post-LayerNorm | Pre-RMSNorm | Pre-RMSNorm + **QK-Norm**（抑制 logits 尖峰） / Pre+Post Norm |
| **位置编码** | 绝对位置 / Sinusoidal PE | **RoPE**（提高基频 $\theta$） | RoPE + **YaRN** 外推 / 部分层 **NoPE** 混合 / M-RoPE（多模态） |
| **注意力机制** | MHA（多头注意力） | **GQA**（分组查询注意力） | **MLA**（低秩 KV 压缩） / **Hybrid SWA** / **Linear Attention (DeltaNet / Mamba-2)** 混合 |
| **FFN / 稀疏化** | ReLU / GELU Dense | **SwiGLU** Dense | **细粒度 MoE + Shared Expert + Aux-Loss-Free**（DeepSeekMoE 范式） / ReLU² |
| **训练目标** | 单步 Next-Token Prediction | NTP | NTP + **MTP（Multi-Token Prediction）**（增强表征并加速投机解码） |

---

## 三、分词与数据工程演进

### 1. Tokenizer 演进
- **早期（30k–50k）**：GPT-2 (`50,257`)、LLaMA 1 (`32,000`) 以英文为主，中文和代码切分效率较低。
- **大模型主流（100k–200k）**：Llama 3 (`128k`)、Qwen (`152k`)、tiktoken `o200k` (`200k`) 大幅提升多语言与代码压缩率。
- **小模型务实回归（32k–64k）**：对 `< 500M` 模型而言，超大词表会导致 Embedding 占比过高，因此 SmolLM (`49,152`) 等现代小模型重新回到 `32k–64k` 甜点区，并配合 Weight Tying 节省参数与显存。

### 2. 数据范式与序列组织演进
1. **阶段 1（堆规模）**：CommonCrawl 粗清洗、Books、Wikipedia，关注 token 总量。
2. **阶段 2（提纯与配比）**：分类器/模型打分过滤（FineWeb-Edu、DCLM）、全局去重、跨领域配比优化。
3. **阶段 3（合成数据与课程学习）**：引入大规模高质量合成教科书/代码/推理轨迹；引入 **Mid-training（退火阶段）**，在预训练末期切入高纯度数据并扩展上下文长度。
4. **序列打包升级**：从容易造成跨文档污染的 Naive Concat 演进为 **Document Packing + 块对角因果掩码（Block-Diagonal Mask）+ 每文档 `position_ids` 重置**，实现零 padding 浪费且零跨文档泄漏。

---

## 四、预训练配方、优化器与系统工程演进

| 维度 | 传统方案 | 现代主流 / 前沿方案 | 核心演进动机 |
| :--- | :--- | :--- | :--- |
| **优化器** | Adam / AdamW | Decoupled **AdamW** + **Muon**（对 2D 隐藏层做 Newton-Schulz 正交化更新） | 更快收敛、更优同算力最终 PPL |
| **学习率调度** | 固定步数 Cosine Decay | **WSD（Warmup-Stable-Decay）** | 无需提前锁死总步数，可随时从 Stable 阶段分叉退火或继续拉长训练 |
| **参数化** | 标准正态 + 残差缩放 | 残差缩放 / **μP** | 跨模型尺寸稳定迁移学习率等超参 |
| **计算精度** | FP32 / FP16 (+ GradScaler) | **BF16** / **FP8**（Hopper/Blackwell） | 避免下溢、无需 GradScaler、压榨硬件 Tensor Core 吞吐 |
| **核心算子** | 标准 Attention + 物化 Logits CE | **FlashAttention / FlexAttention** + **Fused Linear Cross-Entropy** | 打破 $O(N^2)$ 显存墙；避免物化 `(B, T, V)` 巨型 fp32 logits |
| **分布式并行** | DDP / ZeRO / FSDP1 | **FSDP2 (`fully_shard`)** + 3D 并行 (DP/TP/PP) + CP + EP | 更好兼容 `torch.compile`，支撑超长上下文与大规模 MoE |

---

## 五、后训练与推理范式演进

1. **指令微调（SFT）**：从少量人工模板演进到高纯度多轮对话（ChatML，仅计算 assistant loss）、代码与长思考轨迹蒸馏。
2. **人类偏好对齐**：
   - **RLHF（Reward Model + PPO）**：奠定对齐范式，但训练链路重、显存占用大。
   - **离线偏好优化（DPO / SimPO）**：去掉 Reward Model（SimPO 进一步去掉 Reference Model），大幅降低单卡对齐门槛。
3. **可验证奖励强化学习（RLVR）**：
   - 针对数学、代码、逻辑等可自动校验结果的任务，采用 **GRPO** 等无 Critic 算法直接做大规模 RL，推动模型在推理时自动分配更多思考 token（Test-Time Compute Scaling）。

---

## 六、推理加速与部署生态演进

- **显存与调度层**：基础 KV Cache → **PagedAttention（vLLM）** + Continuous Batching + Chunked Prefill + Prefill/Decode 分离（PD 分离）。
- **模型与解码层**：GQA / MLA / SWA 从架构端压缩 KV Cache；**Speculative Decoding（投机解码）** 与 MTP 缓解自回归访存带宽瓶颈。
- **量化与端侧格式**：FP8 / INT4（AWQ / GPTQ）与 **GGUF（llama.cpp / Ollama）** + `safetensors` 标准化权重格式，让小模型与量化大模型在消费级设备上高效运行。

---

## 七、主线总结与 `spark` 定位映射

回顾十余年演进，LLM 的核心驱动力经历了三次重心转移：
1. **2017–2022（规模驱动）**：Transformer 并行化 + 堆参数与算力，换取通用涌现。
2. **2023–2024（效率与数据驱动）**：架构收敛（GQA/RoPE/SwiGLU/MoE）+ FlashAttention + 高质量/合成数据，拉高每 FLOP 智能密度。
3. **2025–2026（推理与交互驱动）**：RLVR 扩展推理时算力、MLA/Hybrid 突破长上下文瓶颈，能力延伸到代码与工具调用 Agent。

### 对 `spark` 设计的直接映射

结合 [方向整理与路线对比](directions.md) 与 [技术路线与核心选型分析](tech-stack-and-choices.md)，`spark` 的定位非常清晰：
- **彻底舍弃的历史包袱**：Encoder-Decoder 兼容层、Post-LayerNorm、Sinusoidal PE、Naive Concat 无隔离拼接、不安全的 `.pt` pickle 权重。
- **默认继承的现代共识**：纯 Decoder-only + Pre-RMSNorm + **QK-Norm** + RoPE (`θ >= 100k`) + SwiGLU + **FlexAttention Document Packing** + **WSD / Muon** + **Fused Cross-Entropy** + `safetensors` + **BPB / `lm-eval`** 评测。
- **按所选路线切入的前沿演进**：
  - 选 **方案 A（Dense 全链路）**：补齐 Pretrain → Mid-training → SFT → SimPO/DPO → 导出 HF/GGUF 的完整闭环；
  - 选 **方案 B（架构实验场）**：在统一基准上直接对照验证 **MLA、SWA 与 Aux-Loss-Free DeepSeekMoE**；
  - 选 **方案 C（极速训练引擎）**：聚焦 **FlexAttention、Muon、Triton 融合算子与极限 MFU / 壁钟时间**。
