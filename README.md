# Spark

From-scratch modern LLM implementation in PyTorch.

## 实验设备要求

所有训练、评估和基准测试必须使用 CUDA GPU，优先 Kaggle 私有任务，失败时切换到 Colab T4。无 GPU 时直接退出。详见[实验规范](AGENTS.md)。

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
- [x] **Toy Lab A+**：已实现步数惩罚线性 Warmup。[Kaggle T4 单种子实验](docs/frontier-toy-labs.md#toy-lab-a-plus)在 1500 步未达标，延长至 2500 步后 Easy / Hard 准确率为 100% / 100%，期望步数差 +0.253。
- [x] **Toy Lab B**：已实现多尺度记忆与 Top-2 展开，完成[四组 Kaggle T4 对照](docs/frontier-toy-labs.md#toy-lab-b)。展开版缓存占 22.87%，宏观汇总与远距检索未达到联合提升目标。
- [x] **Toy Lab C**：混合曲率与欧氏残差已完成[四档宽度的 Kaggle T4 对照](docs/frontier-toy-labs.md#toy-lab-c)。LCA 准确率接近随机水平，未验证双曲优势。

### 单卡 GPU 研究扩展（[对照设计与验收条件](docs/gpu-research-roadmap.md)）

- [x] **A++** [硬早停 T4 实测](docs/hard-exit.md)。批量 1 有 2/3 个种子达标，批量 8 和 32 均变慢，默认保持关闭。
- [ ] **B+** 分离键值绑定、检索距离与压缩损失。
- [ ] **C+** 分阶段验证根、父节点与非根 LCA 预测。
- [x] **D 首轮** [反事实记忆更新与删除](docs/memory-update.md)。GQA 与滑窗均未达到写入门实验条件。
- [ ] **D 后续** 控制无关删除与原值读取，验证基线后再试写入门。
- [x] **E 首轮** [未见指令组合与长链泛化](docs/toy-composition.md)。三组在留出的两步顺序上均为 0/2048，长链整串准确率均低于 1%。
- [x] **E+ 首轮** [配对诊断、中间监督与推理轮数](docs/toy-composition-plus.md)。两组在交换后反转上均为 0/2048，增加推理轮数未带来一致改善。
- [ ] **E 后续** 加入单步训练，轮换留出的操作对，比较显式逐步回写。
- [ ] **F** 固定缓存预算下的稀有事件保留。
- [ ] **G** 快权重适应与任务切换后的遗忘。
- [ ] **H** 多步预测辅助训练与主头 BPB。
- [ ] **I** 分层 KV 精度与真实显存占用。
- [ ] **J** 前缀复用与分支解码的缓存隔离。
- [ ] **K** 置信度校准与选择性拒答。

### GPU 性能专项（[完整报告与复现方法](docs/gpu-performance.md)）

- [x] **P0 / P1** 在 Colab T4 与 L4 上复测三份检查点，记录延迟、吞吐、显存与 Profiler 事件。
- [x] **P3** 固定四轮整图编译。T4 稳态加速 3.79–3.96 倍，短任务需考虑首次编译时间。
- [x] **P5** 活跃序列压缩原型。循环量下降，批量 32 延迟未改善。
- [x] **P2 / P4** [混合精度与 CUDA Graphs](docs/cuda-graphs.md)。固定四轮 FP32 图回放的中位延迟，L4 比 T4 低 43.2%–55.2%。
- [x] **P6 / P7** [Triton 算子融合与四档规模扫描](docs/triton-scale.md)。1.13 亿参数的 FP32 短序列前向优先 L4，批量 1、8 使用融合图，批量 32 的融合普通前向略快。

### 核心四轴正式实验（100M 级，详见 [looped-mla-moe.md](docs/looped-mla-moe.md)）
- [x] **Lab 0** [113M Dense 真实文本短程训练](docs/dense-pilot.md)。同环境 FP16 训练，L4 吞吐为 T4 的 2.04 倍。
- [x] [L4 BF16 训练优化](docs/dense-scan.md)。固定有效批量扫描 8 组，逐块编译配普通交叉熵达到 31,068 token/s。
- [x] [Looped、MLA、MoE 单种子短训与缓存检查](docs/architecture-pilot.md)
- [x] [MLA 秩、CUDA Graph 解码和 MoE 路由三种子复验](docs/architecture-scan.md)。MLA 秩 128 的平均验证 BPB 为 2.7624。
- [x] [WikiText-2 每组 209.7 万 token 对照](docs/wiki-compare.md)。MoE 辅助损失组验证 BPB 为 1.9376，GQA 为 1.9408。MLA + Looped 以 87.11M 参数接近独立层 MLA。
- [x] [MLA 128 三种子循环次数对照](docs/wiki-loops.md)。固定 12 层执行深度，循环 4 次减少 33.1% 参数，平均验证 BPB 增加 0.0134。
- [x] [WikiText-103 循环步嵌入、跨轮残差与提前退出](docs/wiki-transfer.md)。基础共享组 BPB 1.85581，自适应整窗前向节省 6.4% 耗时。
- [x] [深度蒸馏、可学习门控和 INT8 前缀缓存](docs/wiki-depth.md)。四轮基线验证 BPB 最低，INT8 缓存存储量减少 48.75%。
- [ ] **Looped Transformer**：独立 8/16 层 vs 共享核心 16 层（U8 / L16 / U16）等参数与等深度 BPB 对照
- [ ] **MLA**：低秩 KV 压缩缓存 + 矩阵吸收解码路径，验证显存节省与实际解码延迟
- [ ] **MoE**：Shared + Top-3 路由专家，对比 Aux-Loss 与 Aux-Loss-Free 动态偏置均衡

### Tier 2 / Tier 3｜中长期理论与前沿跟踪（详见 [next-gen-theories-and-tech.md](docs/next-gen-theories-and-tech.md)）
- [ ] **Tier 2**：宏观连续潜空间规划 + 微观离散解码；多时间尺度快慢权重（TTT / 在线巩固）原型调研
- [ ] **Tier 3**：统一动力学局部学习（Equilibrium Propagation / Active Inference）、拓扑相变 Scaling（SLT）、形式化验证开放式真理引擎、热力学噪声原生计算跟踪
