# Spark 实验规范

- 所有训练、评估、消融、基准和性能测量必须使用 CUDA GPU。优先使用 Kaggle 私有 GPU 任务，失败时使用 Colab T4。无法获得 GPU 时停止实验并报告原因，禁止自动回退或手动切换到 CPU。
- 新增实验入口和可直接调用的训练函数都要通过 `spark.experiment.require_gpu` 检查设备。模型与数据必须在该设备上运行。仅做静态检查、设备拒绝测试和报告整理时无需分配 GPU。
- 只将 GPU 实测 JSON 归档到 `results/<平台>_<型号>/`。用 `spark.experiment.gpu_metadata` 记录设备、型号、PyTorch 和 CUDA 版本，同时保留参数、随机种子和评估数据。更新文档前核验记录，禁止把旧 CPU 结果改标为 GPU 结果。
