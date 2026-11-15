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

项目根目录的 `pipeline.py` 与 `processing.py` 是兼容入口，`/mnt/e/PixivBench/run.sh` 仍通过它们启动统一评估。实际实现位于 `scripts/pipeline.py` 和 `scripts/processing.py`。包含本地导入步骤的旧扩库脚本已移至 `migration/legacy/scale_evaluate.py.txt`，原入口撤销。数据导入统一使用独立的 [migration 项目](../migration/README.md)，评测目录不再提供导入工具。运行日志属于临时记录，不归档在本目录。

旧本地目录扫描器 `catalog.py` 已移至 `scripts/catalog.py`，仅供历史离线评测使用；在线服务与 migration 项目均不依赖此模块。
