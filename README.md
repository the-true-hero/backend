# SSCD 图片来源匹配实验

使用官方 `sscd_disc_mixup` TorchScript 模型，将经过裁剪、旋转、压缩、水印等处理的图片匹配回原图库，并统计Top-K检索效果。使用本机conda `d2l` 与GPU，没有训练步骤。

代码和模型在本项目，数据统一在 `/mnt/e/PixivBench/`。原图平铺在 `originals/`，按文件SHA256命名；去除字节完全相同的副本，不保留数据集分类目录，不重编码原图。压缩包中的完整图片解出并入库，不完整图片丢弃。测试变体只存放在 `generated/`，报告位于 `runs/`。

固定查询比较导入前后与新增25%、50%、75%、100%时的图库表现：

```sh
bash /mnt/e/PixivBench/evaluate_scale.sh
```

默认500张固定来源、每张26种变体，共13,000个查询。比较raw与centered，统计Top1/3/5/10/20/50/100、MRR、排名分布、向量占用及单次搜索耗时。扩库报告为本轮 `SCALE_REPORT.md`、`scale_summary.csv`，完成路径记录在 `scale_experiments/<批次>/complete.json`。

每轮扩库之后还会从当前完整图库均匀随机抽取1,000张来源，生成26,000个查询并输出完整分布评估。各轮运行的 `performance.json` 记录扫描、图库特征提取（缓存命中/新提取/失败与张每秒）、查询生成、查询特征提取（查询每秒）、检索吞吐和总时间；扩库对比耗时单列在 `scale_performance.json`。启动计时记录前已开始的旧轮次，另存带测量边界说明的 `performance_observed.json`，未记录的阶段不会推算成精确时长。

从整个当前图库重新均匀抽样，完成独立的整体评估：

```sh
bash /mnt/e/PixivBench/run.sh --sources 500
```

## 在线图片添加与搜索服务

在线服务由用户 API、独立特征 worker 和向量服务组成。`feature_service.py` 是轻量队列 API；独立的 `feature_worker.py` 加载 SSCD TorchScript，从共享 SQLite 队列原子领取任务，每张 GPU 绑定一个 worker；通过 `FEATURE_WORKER_DEVICES=0,1` 指定多卡并均衡分配待处理任务。`vector_service.py` 调用开源 Qdrant 做余弦索引和Top-K搜索。特征、向量操作和用户工作流各有持久化 SQLite 任务队列，存放在 `/home/z0z0r4/.local/share/sscd/service_queue/`。HTTP 请求立即返回任务ID，客户端通过 `/api/jobs/<id>` 查询状态。图库图片保存在 `originals/<SHA256>.<extension>`，Qdrant 数据持久化到 `vector_db/qdrant/`。性能指标可由 `/api/metrics` 查询，设备信息由 `/api/device` 查询。

完整HTTP API、参数、任务状态和响应示例见 [API.md](API.md)。

网页源文件独立保存在 `web/index.html`；用户 API 使用 FastAPI/Uvicorn，OpenAPI 文档可在 `http://127.0.0.1:8100/docs` 查看。首次部署先安装用户服务依赖：

```sh
/home/z0z0r4/miniconda3/envs/d2l/bin/python -m pip install -r /home/z0z0r4/projects/SSCD/requirements-services.txt
```

Qdrant 在当前标准容器中使用 CPU 执行相似度检索；GPU 用于 SSCD 特征生成。Qdrant 默认按可用 CPU 自动选择搜索线程。`/api/metrics` 报告实际特征 worker 实例、Qdrant 单次搜索耗时、索引状态、等待/运行任务数和 CPU/GPU 利用率。

批量导入使用独立的 [migration 项目](migration/README.md)，通过用户 API 完成存储、特征生成及索引补齐：

```sh
python migration/import_api.py --source /path/to/images --api http://your-api:8100 --limit 1000 --output ./migration-report/run-001
```

浏览器打开 `http://127.0.0.1:8100/`，可以添加图片或搜索图片。两个操作区都支持拖入图片、点击选择，或聚焦对应区域后粘贴剪贴板图片。页面底部每5秒刷新CPU、内存、GPU与worker状态，图片数单独显示。服务地址分别为用户接口8100、特征服务8101、Qdrant向量服务API8102、Qdrant管理API6333；后台接口默认只监听本机。上传由用户 API 保存到对象存储，再按图片 SHA256 和模型 ID 补齐特征与 Qdrant 索引。查询会生成特征并由Qdrant返回候选。停止服务运行 `bash /home/z0z0r4/projects/SSCD/stop_services.sh`。

数据导入不直接操作 S3、SQLite 或 Qdrant；历史导入源码已移至 `migration/legacy/`，不再提供原入口。

详细布局与统计口径见 [DATA_LAYOUT.md](DATA_LAYOUT.md)。离线评估代码和历史结果统一放在 `eval/`：`eval/scripts/` 保存主评估管线、处理变换和专项评估工具，`eval/results/` 保存各项历史输出及图表。项目根目录的 `pipeline.py` 和 `processing.py` 是兼容入口，供现有 `run.sh` 和调用方使用。带本地导入步骤的旧扩库实验已归档至 `migration/legacy/`。

官方项目：https://github.com/facebookresearch/sscd-copy-detection

论文：https://arxiv.org/abs/2202.10261

模型SHA256：`9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`。
上游说明与许可见 `UPSTREAM_README.md`、`UPSTREAM_LICENSE`。
