# Spark

From-scratch modern LLM implementation in PyTorch.

## Docs

### 基础知识与技术脉络
- [人工智能方向全景与重要成果（模型）](docs/ai-landscape.md)
- [基础神经网络架构演进（MLP / CNN / RNN / Transformer / SSM）](docs/nn-architectures.md)
- [LLM 发展历史与技术演进](docs/llm-evolution.md)
- [现代 LLM 关键技术拆解](docs/key-technologies.md)
- [数据工程与 Tokenizer 深度拆解](docs/data-and-tokenizer.md)
- [训练系统、显存账本、Scaling Laws 与分布式并行](docs/training-systems-and-scaling.md)
- [GPU 发展历史与技术演进](docs/gpu-evolution.md)
- [神经网络框架历史与演进（重点：PyTorch 与 TensorFlow）](docs/framework-evolution.md)
- [算子语言（GPU Kernel DSL）历史与演进](docs/kernel-languages.md)
- [LLM 推理引擎解析（重点：vLLM 与 SGLang）](docs/inference-engines.md)
- [模型量化与推理加速算法拆解](docs/quantization-and-decoding.md)
- [2025–2026 前沿 AI / LLM 新技术追踪](docs/frontier-2025-2026.md)
- [AI / LLM 前沿方向与宏观趋势（2026–2028）](docs/trends-and-outlook.md)
- [潜在新理论与下一代技术探索（2027–2030+）](docs/next-gen-theories-and-tech.md)

### Spark 项目规划与选型
- [方向整理与路线对比](docs/directions.md)
- [技术路线与核心选型分析](docs/tech-stack-and-choices.md)
- [Spark 系统架构与工程设计方案](docs/architecture.md)
- [三个架构研究方向与实验设计（Looped Transformer、MLA、MoE）](docs/looped-mla-moe.md)
- [探索性 Toy Lab 实验设计（自适应深度、重整化记忆、双曲残差流）](docs/frontier-toy-labs.md)

## 前沿探索待办（Frontier TODO）

### Tier 1｜单卡 / Colab 探索性 Toy Labs（详见 [frontier-toy-labs.md](docs/frontier-toy-labs.md)）
- [x] **Toy Lab A**：动态停机 + 跨迭代 AttnRes（`recurrence × residual`）原型、16 项回归单测、Colab Notebook 与 T4 实测（v1/v2）
- [ ] **Toy Lab A+**：为 `halt_step_cost_weight` 加入线性 Warmup，验证 `adaptive_looped + block_attnres` 同时兼得 `99%+` 准确率与正向步数分化
- [ ] **Toy Lab B**：重整化群多尺度粗粒化记忆 `RGMemoryAttention`（`mixer` 轴），在多尺度宏观汇总 + 远距针孔检索基准上对比 GQA 与滑动窗口
- [ ] **Toy Lab C**：双曲 / 混合曲率残差流 `HyperbolicResidual`（`residual` 轴），在深度树 LCA 基准上做低维度（`d_model=24..64`）与 `euclidean_tanh` 对照

### 核心四轴正式实验（100M 级，详见 [looped-mla-moe.md](docs/looped-mla-moe.md)）
- [ ] **Looped Transformer**：独立 8/16 层 vs 共享核心 16 层（U8 / L16 / U16）等参数与等深度 BPB 对照
- [ ] **MLA**：低秩 KV 压缩缓存 + 矩阵吸收解码路径，验证显存节省与实际解码延迟
- [ ] **MoE**：Shared + Top-3 路由专家，对比 Aux-Loss 与 Aux-Loss-Free 动态偏置均衡

### Tier 2 / Tier 3｜中长期理论与前沿跟踪（详见 [next-gen-theories-and-tech.md](docs/next-gen-theories-and-tech.md)）
- [ ] **Tier 2**：宏观连续潜空间规划 + 微观离散解码；多时间尺度快慢权重（TTT / 在线巩固）原型调研
- [ ] **Tier 3**：统一动力学局部学习（Equilibrium Propagation / Active Inference）、拓扑相变 Scaling（SLT）、形式化验证开放式真理引擎、热力学噪声原生计算跟踪
