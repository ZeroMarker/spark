# 现代 LLM 关键技术拆解

> 承接 [LLM 发展历史与技术演进](llm-evolution.md) 与 [技术路线与核心选型分析](tech-stack-and-choices.md)，本文面向工程实现，逐项拆解现代 LLM 最核心的 8 大关键技术：**数学原理、解决的痛点、张量/数值细节与实现避坑点**，作为 `spark` 后续编码的直接技术参考。

---

## 1. 归一化与稳定性：Pre-RMSNorm 与 QK-Norm

### 1.1 RMSNorm（Root Mean Square Layer Normalization）
- **痛点**：传统 LayerNorm 需要计算均值与方差（两次归约），且在深层 LLM 中去中心化（减均值）对性能贡献极小。
- **公式**：
  $$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \mathbf{g}$$
- **工程细节**：
  - **必须使用 `fp32` 计算方差与倒数平方根**，再 cast 回 `bf16`，否则深层训练易出现下溢或精度漂移。
  - **Pre-Norm 结构**：`x = x + sublayer(norm(x))`，保持主干残差通路梯度畅通，无需脆弱的精细 warmup；在最终 `lm_head` 前需补一层 `final_norm`。
  - 参数 $\mathbf{g}$（weight）不施加 weight decay。

### 1.2 QK-Norm（Query-Key Normalization）
- **痛点**：在大模型、深层网络或大学习率（特别是配合 Muon 等激进优化器）训练时，Attention logits $\frac{QK^T}{\sqrt{d_k}}$ 容易出现幅值爆炸，导致 softmax 饱和、熵坍塌和 loss spike。
- **做法**：在投影得到 $Q, K$ 后、计算点积前，对每个 head 维度 $d_h$ 独立施加 `RMSNorm`：
  $$\hat{Q} = \text{RMSNorm}_Q(Q), \quad \hat{K} = \text{RMSNorm}_K(K)$$
- **工程细节**：
  - **顺序约定（重要）**：先对 $Q, K$ 做 **QK-Norm**，再施加 **RoPE**（Qwen3 / Gemma 3 标准顺序）。因为 RoPE 是正交旋转，不改变向量范数，先 Norm 再旋转可以保证旋转后的模长受控且几何关系纯净。
  - 与 **MLA** 联用时，通常对压缩后的潜在向量 $c_t^{KV}$ 和 $c_t^Q$ 做 RMSNorm，而非对展开后的高维 $K$ 做逐头 Norm。

---

## 2. 位置编码：RoPE 与长上下文外推（YaRN）

### 2.1 RoPE（Rotary Position Embedding）
- **核心思想**：不把位置向量“加”到输入上，而是将 $Q, K$ 的每两个相邻维度视为二维平面向量（或复数），按位置索引 $m$ 旋转角度 $m\theta_i$：
  $$\theta_i = \text{base}^{-2i/d_h}, \quad i \in \{0, 1, \dots, d_h/2 - 1\}$$
- **数学性质**：旋转矩阵满足正交性与群性质，使得内积 $\langle R_m \mathbf{q}, R_n \mathbf{k} \rangle = \mathbf{q}^T R_{n-m} \mathbf{k}$ **仅依赖相对位置 $n - m$**，天然兼容线性/标准注意力与 KV Cache。
- **工程细节**：
  - **高精度要求**：`inv_freq`、`cos`、`sin` 缓存与旋转计算务必保持 **`fp32`**，旋转完成后再转回 `bf16`；否则在长序列下高频分量会出现相位失真。
  - **大基频 $\theta$**：现代模型（Llama 3 / Qwen3）将 `rope_theta` 从早期 `10,000` 提高到 `100,000`–`500,000`，延缓高频衰减，为后续长上下文扩展留足空间。
  - **两种等价配对方式**：相邻配对 `(2i, 2i+1)`（GPT-J/原论文）与半切配对 `(i, i + d/2)`（HuggingFace/Llama）。两者数学等价，但若要无缝导出 HF 权重，**必须采用 HF 半切配对风格**。

### 2.2 长上下文外推（YaRN / NTK-Aware）
- **痛点**：在 2k/4k 长度上预训练的模型，直接推理 16k/32k 时，未见过的位置角度会导致注意力崩溃。
- **核心思路**：
  - **NTK-Aware**：直接调大 `rope_theta`（相当于对低频做更大拉伸、保留高频局部分辨率）。
  - **YaRN（Yet another RoPE extensioN）**：按波长将维度分为高频（不插值，保留局部语法）、低频（线性插值，扩展全局视野）和中频（平滑过渡），并微调 Attention temperature 缩放因子 $\sqrt{1/t}$。配合少量 Mid-training 长文本退火步数即可实现 4×–16× 稳定外推。

---

## 3. 注意力机制演进：GQA、MLA 与 Hybrid SWA

```mermaid
flowchart TD
    MHA["MHA\n每头独立 K/V\nKV Cache 最大"] --> GQA["GQA\n多组 Q 共享 1 组 K/V\nKV Cache 降至 1/4 ~ 1/8"]
    GQA --> MLA["MLA (DeepSeek)\n低秩压缩 c_t^KV + Decoupled RoPE\nKV Cache 降至 1/5 ~ 1/10 of GQA"]
    GQA --> SWA["Hybrid SWA + Full\n局部滑窗(O(W)) + 少量全局层\n长上下文显存大幅下降"]
```

### 3.1 GQA（Grouped-Query Attention）
- **机制**：将 $H_q$ 个 Query head 分为 $H_{kv}$ 组（如 $H_q=16, H_{kv}=4$，每 4 个 Q 共享 1 个 K 和 1 个 V）。
- **收益**：KV Cache 显存与推理期访存带宽直接降为 MHA 的 $H_{kv}/H_q$，同时质量几乎无损。
- **工程细节**：PyTorch 2.5+ 的 `F.scaled_dot_product_attention(..., enable_gqa=True)` 与 `flex_attention(..., enable_gqa=True)` 原生支持 GQA，**不要手动 `repeat_interleave` 物理拷贝 K/V 张量**，以节省显存带宽。

### 3.2 DeepSeek MLA（Multi-Head Latent Attention）
- **核心痛点**：即使使用 GQA，在超长上下文（128k）和大 batch 推理下，KV Cache 依然是显存瓶颈。
- **机制拆解**：
  1. **低秩联合压缩**：不再分别缓存展开后的 $K, V$，而是将输入 $h_t$ 投影到一个极低维的共享潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（通常 $d_c \ll H \cdot d_h$），**推理时只缓存 $c_t^{KV}$**。
  2. **上投影恢复**：$K^C = W_{UK} c_t^{KV}$，$V^C = W_{UV} c_t^{KV}$。
  3. **Decoupled RoPE（解耦位置编码）**：若直接对 $K^C$ 施加 RoPE，由于旋转矩阵 $R_m$ 依赖位置 $m$，会导致 $W_Q^T R_{n-m} W_{UK}$ 无法在推理时合并吸收。因此 MLA 将 Q/K 拆为两部分：
     - **Content 部分**（$q^C, k^C$）：不加 RoPE，走低秩压缩与权重吸收；
     - **RoPE 部分**（$q^R, k^R$）：极小维度（如 64 维，且 $k^R$ 全头共享），专门承载位置信息。
  4. **推理期权重吸收（Weight Absorption）**：在 Decode 阶段，将 $W_{UK}$ 吸收到 $W_Q$ 中（计算 $q^C W_{UK}^T$ 后直接与缓存的 $c_t^{KV}$ 做点积），将 $W_{UV}$ 吸收到输出矩阵 $W_O$ 中，从而**完全无需在推理时反解压完整 $K, V$**。
- **实现避坑点**：必须编写严格单测，验证 **训练路径（展开 $K, V$）== 推理缓存路径 == 权重吸收路径** 三者在 `fp32` 下数值误差 $< 10^{-5}$。

### 3.3 Hybrid SWA（Sliding Window Attention）
- **机制**：大部分层只关注局部窗口 $W$（如 512 / 1024 / 4096 tokens），每间隔 3–5 层插入 1 层全局 Full Attention（如 Gemma 3 的 5:1 比例）。
- **收益**：局部层 KV Cache 上限固定为 $O(W)$，不随序列长度无限增长；配合 `flex_attention` 仅需一行 `mask_mod` 即可编译为高效 Triton kernel。

---

## 4. FFN 与稀疏化：SwiGLU 与 DeepSeekMoE

### 4.1 SwiGLU（Swish-Gated Linear Unit）
- **公式**：
  $$\text{SwiGLU}(\mathbf{x}) = W_{\text{down}}\Big(\text{SiLU}(W_{\text{gate}}\mathbf{x}) \odot (W_{\text{up}}\mathbf{x})\Big)$$
- **工程细节**：
  - 由于有 3 个线性矩阵（传统 FFN 是 2 个），为了保持与传统 $4d$ 相同的参数量与 FLOPs，中间维度取 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$，并**向上对齐到 128 或 256 的倍数**（确保 Tensor Core GEMM 高效）。
  - 训练优化：可将 $W_{\text{gate}}$ 和 $W_{\text{up}}$ 合并为一个 `[d_model, 2 * d_ff]` 的大矩阵一次 GEMM 后 `chunk(2, dim=-1)`，减少 kernel 启动开销。

### 4.2 细粒度 MoE（DeepSeekMoE + Aux-Loss-Free）
- **核心演进**：
  1. **细粒度专家（Fine-grained）**：把传统大专家切分为更小、更多的专家（如 16–64 个路由专家，每次激活 top-2/top-4），组合空间指数级扩大，专家专业化程度更高。
  2. **共享专家（Shared Expert）**：固定 1–2 个始终激活的专家捕获通用知识（语法、高频常识），避免路由专家重复学习冗余特征。
  3. **Aux-Loss-Free 负载均衡**：
     - 传统辅助损失 $\mathcal{L}_{\text{aux}}$ 会直接叠加到主梯度上，为了强行均衡路由而损害语言建模质量。
     - **Aux-Loss-Free 做法**：为每个专家维护一个无梯度的动态偏置 $b_i$：
       - **路由选 Top-k 时**：用 $s_{t,i} + b_i$ 排序选择专家；
       - **加权聚合输出时**：仅用原始门控权重 $g_{t,i}$（不含 $b_i$）；
       - **每步更新**：若专家 $i$ 负载过高则 $b_i \leftarrow b_i - \gamma$，过低则 $b_i \leftarrow b_i + \gamma$（$\gamma$ 如 `1e-3`）。
- **工程避坑点**：
  - 严禁在 forward 中用 Python `for` 循环逐个专家计算；应先按 `expert_id` 对 tokens 排序（`argsort` + `bincount`），再用 `torch._grouped_mm` 或批量 GEMM 并行计算。
  - 必须监控 **路由熵、最大/最小专家负载比、Token Drop Rate**，防止早期路由坍塌。

---

## 5. 序列组织与计算后端：Document Packing + FlexAttention

### 5.1 为什么必须做 Document Packing？
- **Padding 浪费**：短文档补零导致大量无效 FLOPs。
- **Naive Concat 污染**：把多篇文档首尾拼进固定 `seq_len`（如 2048）却只用普通下三角因果掩码，会导致第 2 篇文档错误 attend 到第 1 篇无关文档的 token，严重影响上下文边界建模与长文能力。

### 5.2 Document Packing 的三大要素
1. 文档间插入 `<|endoftext|>` 分隔符；
2. 构造 `doc_id` 序列（同一篇文档内编号相同）；
3. **重置 `position_ids`**：每篇新文档开始时 RoPE 位置索引重新从 `0` 计数。

### 5.3 FlexAttention（PyTorch 2.5+）
- **痛点**：标准 PyTorch `SDPA` 一旦传入自定义 2D boolean mask，就会退化回慢速 Math/MemEfficient 路径，丧失 FlashAttention 的 $O(N)$ 显存与极速吞吐；而 `flash_attn_varlen_func` 安装编译依赖复杂。
- **FlexAttention 优势**：通过 Python 回调定义 `mask_mod`，经 `torch.compile` 自动编译为块稀疏 Triton FlashAttention kernel，**零外部依赖且速度接近原生 FlashAttention**：
  ```python
  def causal_doc_mask(b, h, q_idx, kv_idx):
      causal = q_idx >= kv_idx
      same_doc = doc_id[b, q_idx] == doc_id[b, kv_idx]
      return causal & same_doc
  ```
- **工程细节**：`create_block_mask` 在数据加载或 step 开始时生成一次，并在整层 Transformer 的所有 Attention 层间复用，摊薄掩码构建开销。

---

## 6. 现代训练配方：WSD、Muon 与 Fused Cross-Entropy

### 6.1 WSD 学习率调度（Warmup – Stable – Decay）
- **痛点**：传统 Cosine Decay 必须提前锁死总步数 `max_steps`，一旦中途想追加数据继续训，学习率已衰减到谷底，无法平滑续训。
- **三阶段结构**：
  1. **Warmup**：线性升至峰值 LR；
  2. **Stable**：恒定峰值 LR 长期训练（可按预算无限延续）；
  3. **Decay（退火）**：占总步数 10%–20%，线性或 `1 - sqrt` 迅速衰减至 0，同时**切换至高纯度/长上下文数据（Mid-training）**，在此阶段模型 PPL 会出现标志性的陡降。
- **工程价值**：随时可以从任意 Stable checkpoint 分叉做消融实验或产出阶段性可用模型。

### 6.2 Muon 优化器（MomentUm Orthogonalized by Newton-Schulz）
- **原理**：对隐藏层 2D 权重矩阵的动量更新矩阵 $G$，不再直接按元素缩放，而是通过 5 步 **Newton-Schulz 迭代**（仅需 `bf16` 矩阵乘法，极快）将其近似正交化为极因子 $UV^T$，使更新方向在所有奇异值维度上均匀推进，显著加速收敛。
- **混合使用规范**：
  - **隐藏层 2D 权重**（Attention Q/K/V/O、FFN 线性层）→ 使用 **Muon**；
  - **Embedding、LM Head、1D Norm/Bias 参数** → 仍使用 **Decoupled AdamW**。

### 6.3 Fused Linear Cross-Entropy（单卡显存救星）
- **痛点**：常规实现中，`lm_head(h)` 会生成形状为 `(B, T, V)` 的 logits 张量，并在 CrossEntropy 中转 `fp32` 做 log-softmax。以 `B=8, T=2048, V=50000` 为例，仅这一步中间张量与梯度就占用 **~6.4 GiB 显存**。
- **解法**：使用 **Liger-Kernel**（`LigerFusedLinearCrossEntropyLoss`）或按序列分块（Chunked CE）流式计算，**永远不在 HBM 中物化完整的 `(B, T, V)` logits**，单卡 24GB 即可轻松跑大 batch 或长上下文。

---

## 7. 后训练与推理范式：SFT、SimPO/DPO 与 GRPO

### 7.1 ChatML SFT（监督微调）
- 统一对话格式（`<|im_start|>role\ncontent<|im_end|>`）；
- **核心细节**：严格构造 `labels`，将 `system`、`user` 轮次及模板控制符对应的位置设为 **`-100`**，**仅对 `assistant` 回复内容及结束符计算交叉熵损失**，避免模型去拟合用户提问的分布。

### 7.2 偏好对齐：DPO 与 SimPO
- **DPO（Direct Preference Optimization）**：利用闭式解将奖励函数隐式表示为策略与参考模型的对数概率比，省去独立 Reward Model：
  $$\mathcal{L}_{\text{DPO}} = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)$$
- **SimPO（Simple Preference Optimization）**：用平均对数似然（长度归一化）+ Margin 替代 Reference Model：
  $$\mathcal{L}_{\text{SimPO}} = -\log \sigma\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l|x) - \gamma\right)$$
  **单卡优势**：完全不需要常驻显存的 `ref_model`，显存减半且天然抑制回复变长倾向。

### 7.3 GRPO（Group Relative Policy Optimization / RLVR）
- **核心机制**：对同一问题 $q$ 采样一组 $G$ 个回答 $\{o_1, \dots, o_G\}$，通过**可验证规则奖励**（数学答案比对、代码单测通过率、格式校验）得到标量奖励 $\{r_1, \dots, r_G\}$，在组内归一化作为相对优势：
  $$\hat{A}_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r}) + \epsilon}$$
- **突破点**：彻底省去与 Policy 同等大小的 Critic（Value）网络，大幅降低 RL 训练显存与方差，是催生 DeepSeek-R1 式长思维链自我反思能力的核心算法。

---

## 8. 评测与权重生态：BPB 与 `safetensors` / HF 互通

### 8.1 BPB（Bits Per Byte）
- **痛点**：不同 Tokenizer 的词表大小和压缩率不同，直接比较 Token-level Loss 或 PPL 毫无意义（词表越大，单 token loss 越高，但总比特数可能更低）。
- **公式**：
  $$\text{BPB} = \frac{\sum \mathcal{L}_{\text{nats}}}{\ln 2 \times \text{Total UTF-8 Bytes}}$$
- **价值**：严格独立于词表，是跨 Tokenizer、跨项目公平衡量语言建模压缩能力的黄金指标。

### 8.2 权重格式与推理生态
- **Weight Tying**：`< 500M` 模型默认共享 `embed_tokens.weight` 与 `lm_head.weight`，可省 15%–35% 参数；序列化为 `safetensors` 时注意去重或显式标记共享键。
- **HF / vLLM / llama.cpp 互通**：只要在架构上保持与 Llama / Qwen3 对齐（半切 RoPE、标准 RMSNorm、SwiGLU、GQA），只需 ~50 行权重键名映射脚本即可导出标准 HuggingFace 目录，直接接入 `lm-eval`、`vLLM` 和 `llama.cpp`（GGUF 量化）。
