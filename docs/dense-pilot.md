# Lab 0 · 113M Dense 短程训练

在 Colab 相同 PyTorch 2.14.1+cu130 环境中，L4 的 FP16 训练吞吐为 T4 的 2.04 倍。L4 上 BF16 又比 FP16 快 3.9%。按运行时显示的费率（L4 每小时 2.73 CU，T4 每小时 2.17 CU），稳定训练阶段每百万 token 约需 0.036 CU（L4 BF16）或 0.061 CU（T4 FP16）。这项估算不含分配、上传、预热与验证，也不代表实际账单。

| GPU 与原始记录 | token/s | MFU 估算 | 峰值分配 GiB | 初始 → 最终验证 BPB ↓ |
| --- | ---: | ---: | ---: | ---: |
| [Colab T4 FP16](../results/colab_t4/dense_pilot_fp16.json) | 9,889 | 12.06% | 3.693 | 5.102 → 2.710 |
| [Colab L4 FP16](../results/colab_l4/dense_pilot_fp16.json) | 20,165 | 13.21% | 3.693 | 5.036 → 2.670 |
| [Colab L4 BF16](../results/colab_l4/dense_pilot_bf16.json) | 20,951 | 13.73% | 3.693 | 5.036 → 2.693 |

另行核验的 [Kaggle 私有 T4 FP16 记录](../results/kaggle_t4/dense_pilot_fp16.json) 使用 PyTorch 2.11.0+cu130，相同 128 步预算下为 4,189 token/s，MFU 5.11%，峰值分配 6.102 GiB，验证 BPB 从 5.102 降到 2.689。软件环境有差异，未用于上面的同平台换卡比较。

## 复现

安装项目 data 可选依赖后，从仓库根目录运行。T4 选择 fp16，bf16 要求原生支持。文件首次获取需要网络，也可预先将校验一致的 dense.txt 和 dense.tok 放在工作目录。

```bash
python -m scripts.dense_pilot --precision bf16 --output-json dense_pilot_bf16.json
python -m scripts.dense_pilot --precision fp16 --output-json dense_pilot_fp16.json
```

- 读取 [Lab 0 配置](../configs/lab0_baseline_100m.yaml)，12 层、宽度 768、GQA 12/4、共享嵌入，共 113,266,944 个参数。为跨卡比较，统一使用 eager、因果 SDPA、普通交叉熵和 FP32 主权重。未启用 FlexAttention、融合交叉熵或编译。
- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) 在 90% 位置后的首个换行处分段，前后分别用 [SmolLM2 分词器](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/tokenizer.json) 编码。训练使用前 262,144 个目标 token，验证使用尾段的 34,816 个目标 token（108,015 字节）。BPB 为验证负对数似然之和除以 ln(2) 和实际目标字节数。报告含输入文件 SHA-256。
- 种子 42，批量 1，序列长 2,048，128 次 fused AdamW 更新，前 10 步线性升至 0.0003 后保持。第 11–128 步前后同步 CUDA，计入反向、裁剪与更新。峰值为计时段 PyTorch 分配量，未计缓存池及驱动占用。
- MFU 近似为每秒 token 数 × (6 × 总参数量 + 6 × 层数 × 宽度 × 序列长) ÷ 非稀疏峰值。第二项按因果注意力估计。分母取 [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) 的 65 TFLOPS 和 [L4](https://www.nvidia.com/en-us/data-center/l4/) 的 121 TFLOPS。

单次短跑验证了模型能学习，跨设备初始 BPB 已有差异，不能据此排名最终质量。仅存指标，未保存模型权重。下一步固定训练 token 与更新次数，通过调整梯度累积比较不同微批量，再测试融合交叉熵对显存与吞吐的影响。
