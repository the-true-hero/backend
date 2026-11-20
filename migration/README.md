# truehero Migration

独立数据导入项目，只使用 Python 标准库和用户公开 HTTP API。可单独复制此目录、构建镜像或维护仓库，无需安装 truehero、模型、数据库驱动或 S3 SDK。

`delete_images.py` 从 ID 清单调用用户的异步删除 API，并轮询每个 job；输出逐项记录和服务端 job 耗时。清理一批导入数据前，应从本批导入结果中限定 ID，不要使用图库全量清单。

```sh
python migration/import_api.py \
  --source /path/to/images \
  --api http://your-api:8100 \
  --limit 1000 --concurrency 4 \
  --output ./migration-report/run-001
```

默认导入最多 1000 张；使用 `--all` 导入全部图片（与 `--limit` 互斥）。默认只读取源目录当前层，使用 `--recursive` 递归。输出目录必须是新目录，每次运行独立统计，不读取旧数据库或旧迁移断点。重复文件由服务端按图片 SHA256 和模型 ID 处理；重复执行仍会检查和补齐缺项。

导入通过 `POST /api/add/batch` 提交一组图片，并轮询 `GET /api/jobs/{id}`；只有后台 job 完成才计为成功。`results.jsonl` 保存逐张结果，`summary.json` 汇总成功、失败、唯一图片数、文件/特征/索引复用情况和模型 ID。时间拆分为 `upload_seconds`、`job_wait_seconds` 和服务端 `job_execution_seconds`；评估服务处理效率时看 job 执行时间，不把客户端图片上传时间计入。`client_wall_seconds` 保留完整客户端耗时作端到端参考。失败时进程返回非零状态。超时不撤销服务端任务，再次提交由服务端处理重复情况。

```sh
docker build -t truehero-migration:1.0 migration
docker run --rm \
  -v /path/to/images:/images:ro \
  -v /path/to/reports:/reports \
  truehero-migration:1.0 \
  --source /images --api http://your-api:8100 \
  --limit 1000 --output /reports/run-001
```

`legacy/` 保存已撤销的历史导入代码文本，供追溯使用，不是运行入口，也不会打入镜像。在线服务、模型项目和评测代码均不依赖本项目。
