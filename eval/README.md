# 评估归档

本目录集中存放离线评估代码、历史报告、指标和缓存结果，不属于在线服务运行依赖。

```text
eval/
├── scripts/                 # 主评估管线、变换代码及专项评估脚本
└── results/
    ├── baseline/            # 旧基准与矩阵结果
    ├── robustness/          # 鲁棒性评估
    ├── unified/              # 统一图库旧评估
    └── expanded_0041/       # 0041 扩库实验缓存
```

统一评估的入口是 `eval/scripts/pipeline.py`，变换实现位于 `eval/scripts/processing.py`。在宿主机运行评估时，默认从同级 embed 仓库的 `embed/` 下读取模型，也可以用 `TRUEHERO_MODEL` 指定路径。包含本地导入步骤的旧扩库脚本已移至 `migration/legacy/scale_evaluate.py.txt`，原入口撤销。数据导入统一使用独立的 [migration 项目](../migration/README.md)，评测目录不再提供导入工具。运行日志属于临时记录，不归档在本目录。

旧本地目录扫描器 `catalog.py` 已移至 `scripts/catalog.py`，仅供历史离线评测使用；在线服务与 migration 项目均不依赖此模块。


## 对比 SSCD 缩放策略

`eval/scripts/compare_preprocessing.py` 在隔离的 GPU 容器内对比 `small_288`、`square_288` 和官方 `square_320`，不修改线上预处理或向量库。

默认固定随机种子，从已有 catalog 选择 3,000 张图库图片及 200 张查询来源，复用 26 类变换生成 5,200 个查询。原始图片长宽比大于 4 或超过 3,200 万像素时排除，并记录排除数量；结论只覆盖这部分受控样本。图库与查询在每个方案下重新提取特征，以 exact float32 点积和保守并列排名评估 Recall@1、Recall@10、MRR。置信区间按来源图片进行配对 bootstrap，避免把同一来源的变换视为独立样本。

性能测试使用同一组预读图片、生产推理流水线、每任务最多 128 张、batch 上限 8；每方案预热后重复三轮并交错次序。另测单张延迟，记录实际 forward 批量及 PyTorch CUDA 分配/保留峰值。计时不包括 S3、Redis 和 Qdrant，不能代表线上端到端吞吐。

复现时使用 `truehero-embed:1.0`，将项目挂载到 `/repo`、原图目录只读挂载到 `/dataset`，结果目录可写挂载到 `/results`；设置 `PYTHONPATH=/repo:/repo/shared:/app`、`TRUEHERO_DEVICE=cuda:0`、`TRUEHERO_INFERENCE_CONCURRENCY=1`、`OPENBLAS_NUM_THREADS=4`，以 `--gpus device=0 --network none` 运行：

```sh
python -u -m eval.scripts.compare_preprocessing
```

容器内 `/app/embed/sscd_disc_mixup.torchscript.pt` 是模型输入。原图、模型和变换代码指纹、样本清单、原始向量、逐条件指标及性能轮次数据保存在输出目录中。
