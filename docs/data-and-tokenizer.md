# 数据工程与 Tokenizer 深度拆解

> 填补“只选模型、轻视数据”的常见盲区。现代 LLM 的实践反复证明：**同等架构与算力下，数据质量、去重纯度、领域配比与 Tokenizer 压缩率决定模型 70% 以上的上限**。本文拆解从原始语料到 `spark` 训练分片的完整链路。

---

## 一、现代 LLM 数据工程全链路

```mermaid
flowchart LR
    Raw["原始语料\nCommonCrawl / GitHub / 论文"] --> Clean["1. 文本提取与启发式清洗\n去HTML / 语言识别 / 规则过滤"]
    Clean --> Dedup["2. 多级去重\nURL去重 → MinHash LSH → 子串去重"]
    Dedup --> Score["3. 模型质量打分\nFineWeb-Edu 分类器 / 教育价值筛选"]
    Score --> Decontam["4. 防污染检测\nN-gram 剔除 Benchmark 泄漏"]
    Decontam --> Mix["5. 领域配比与课程设计\nPretrain 均衡 → Mid-training 退火"]
    Mix --> Pack["6. 分词与序列打包\nBPE → uint16 memmap + Document Packing"]
```

### 1. 清洗与启发式过滤（第一道防线）
- **文本提取**：用 `trafilatura` / `resiliparse` 替代粗糙 HTML 去标签，保留代码块、公式与段落结构。
- **语言识别**：用 `fastText` 按语言置信度过滤（如 `score >= 0.65`）。
- **启发式规则（Gopher / C4 / FineWeb 规则）**：过滤过短/过长文档、高频重复行（导航栏/版权声明）、异常符号占比、停用词缺失与高困惑度乱码。

### 2. 多级去重（大幅提升收敛与防记忆化）
- **为什么去重极其重要**：重复文本不仅浪费算力，还会引发双下降异常与训练期剧烈记忆化（背诵而非泛化）。
- **三级去重体系**：
  1. **URL / Exact Hash 去重**：最快，剔除完全相同的页面。
  2. **MinHash + LSH（局部敏感哈希）近似文档去重**：基于 5-gram / 13-gram 计算 Jaccard 相似度（典型阈值 `0.7–0.8`），剔除改写/模板化网页。
  3. **Suffix Array 精确子串去重**：跨文档剔除重复段落（如大段引用的法律条款、开源协议）。

### 3. 质量打分、防污染与领域配比
- **模型质量打分（FineWeb-Edu / DCLM 范式）**：先用强模型（如 Llama-3-70B）给几十万条样本按“教育价值/信息密度”打 0–5 分，再蒸馏训练轻量分类器（如 `Snowflake-Arctic-Embed` + 线性头）对全量百亿 token 高速打分筛选。
- **Benchmark 防污染（Decontamination）**：用 10-gram / 13-gram 匹配剔除与 `HellaSwag / ARC / MMLU / GSM8K / HumanEval` 测试集重合的训练样本，确保评测真实可信。
- **领域配比与分阶段课程（Data Curriculum）**：
  - **方法论**：通过小代理模型搜索最优配比（**DoReMi / RegMix**），避免纯凭感觉调比例；
  - **两阶段课程（配合 WSD 调度）**：
    - *Stable 阶段*：通用网页 + 百科 + 代码（高多样性、建立广泛世界知识）；
    - *Decay 退火阶段（Mid-training）*：切入高纯度合成教科书、数学推理、高质量代码与长上下文文档（PPL 迅速陡降、下游跑分跃升）。

### 4. 合成数据工程（Synthetic Data）
小模型（100M–3B）靠纯互联网网页很难学会严密逻辑，现代标杆（Phi / SmolLM / Qwen）高度依赖合成数据：
- **教科书风格改写（Cosmopedia 范式）**：将晦涩网页/论文改写为结构清晰、概念自洽的教学文本。
- **拒绝采样（Rejection Sampling）**：针对数学与代码题，让强模型生成多条带思维链解答，**只保留通过单测或最终答案校验正确的轨迹**。
- **避坑点（Model Collapse）**：必须保证种子主题的高度多样性，避免递归吃“低多样性合成数据”导致分布坍塌。

---

## 二、Tokenizer 深度拆解（Byte-Level BPE）

### 1. Byte-Level BPE 核心原理
- **为什么用 Byte-Level**：将原始文本编码为 UTF-8 字节流（基础词表固定 256 个字节），**彻底消除 `<unk>`（未知词）问题**，任何生僻字、Emoji、代码符号均可无损编解码。
- **训练过程**：统计相邻 token 对频次，贪心合并最高频 pair 直到达到目标词表大小 $V$。

### 2. Pre-Tokenization 正则规则（极易踩坑的细节）
在 BPE 合并前，必须先用正则表达式做预切分，防止跨语义边界错误合并（如把单词末尾和标点粘在一起）：
- **数字切分（数学能力关键）**：GPT-4 / Llama 3 采用 `1–3 位数字切分`，而 Qwen / DeepSeek 更倾向 **单数字切分（每个数字独立成 token）**——单数字切分能让小模型做多位加减乘除的难度显著下降。
- **空格与换行处理**：保留前导空格（如 `Ġthe`），同时避免把大量连续缩进空格全拆成单字节（对 Python 代码压缩率很关键）。

### 3. 词表大小权衡（小模型甜点区）
| 词表大小 $V$ | Embedding 参数（$d=768$，Weight Tying） | 压缩率（Chars/Token） | 适用规模 |
| :---: | :---: | :---: | :--- |
| `32,768` | ~25.2M | 英文良好，中文一般 | 50M–150M 轻量/双语自训词表 |
| `49,152` | ~37.7M | 英文/代码优秀（SmolLM 标配） | **100M–300M 英文/代码甜点区** |
| `65,536` | ~50.3M | 中英双语均衡（`uint16` 上限！） | **150M–500M 中英双语甜点区** |
| `128k–152k` | ~98M–117M | 多语言与代码极优 | ≥ 1B 大模型（小模型占比过重） |

> **工程细节**：词表大小 $\le 65,536$ 时，预处理分片可直接存为 **`uint16`**（相比 `int32` 硬盘与内存占用直接减半）；同时确保 $V$ 为 **64 / 128 的倍数** 以利 Tensor Core `lm_head` GEMM 加速。

### 4. Special Tokens 规范
预留清晰的特殊控制符且不参与普通 BPE 切分：
- `<|endoftext|>`：预训练文档边界分隔符（触发 `doc_id` 递增与 `position_ids` 重置）；
- `<|im_start|>` / `<|im_end|>`：ChatML 对话轮次边界；
- 预留 16–64 个 `<|reserved_special_token_i|>`，方便未来扩展思考标签（`<think>`/`</think>`）或工具调用标签而无需改动 Embedding 维度。

---

## 三、`spark` 离线数据管线工程落地

针对单卡 L4 / 4090 实战，推荐最稳健、零 CPU 瓶颈的离线分片方案：
1. **离线预处理**：将清洗好的语料分词为连续 `uint16` 二进制分片（`.bin`，每片 ~100M tokens），文档间插入 `<|endoftext|>`。
2. **内存映射（`np.memmap`）**：训练时直接按索引切片读取，零全量加载内存开销，且严格支持按 `(shard_id, offset)` 断点精确恢复（Deterministic Resume）。
3. **动态构造 Packing 元数据**：在 Dataloader collator 中根据 `<|endoftext|>` 位置实时生成 `doc_id` 与重置后的 `position_ids`，直接喂给 `FlexAttention` 的 `create_block_mask`。
