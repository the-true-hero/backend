# SSCD Migration

独立数据导入项目，只使用 Python 标准库和用户公开 HTTP API。可单独复制此目录、构建镜像或维护仓库，无需安装 SSCD、模型、数据库驱动或 S3 SDK。

```sh
python migration/import_api.py \
  --source /path/to/images \
  --api http://your-api:8100 \
  --limit 1000 --concurrency 4 \
  --output ./migration-report/run-001
```

默认导入最多 1000 张；使用 `--all` 导入全部图片（与 `--limit` 互斥）。默认只读取源目录当前层，使用 `--recursive` 递归。输出目录必须是新目录，每次运行独立统计，不读取旧数据库或旧迁移断点。重复文件由服务端按图片 SHA256 和模型 ID 处理；重复执行仍会检查和补齐缺项。

上传采用 `POST /api/add`，轮询 `GET /api/jobs/{id}`，只有后台任务完成才计为成功。`results.jsonl` 保存逐张结果，`summary.json` 汇总成功、失败、唯一图片数、文件/特征/索引复用情况和模型 ID。失败时进程返回非零状态。超时不撤销服务端任务，再次提交由服务端处理重复情况。

```sh
docker build -t sscd-migration:1.0 migration
docker run --rm \
  -v /path/to/images:/images:ro \
  -v /path/to/reports:/reports \
  sscd-migration:1.0 \
  --source /images --api http://your-api:8100 \
  --limit 1000 --output /reports/run-001
```

`legacy/` 保存已撤销的历史导入代码文本，供追溯使用，不是运行入口，也不会打入镜像。在线服务、模型项目和评测代码均不依赖本项目。
