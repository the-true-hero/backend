# truehero Webapp

该目录包含唯一的 FastAPI HTTP 入口、浏览器页面和图片工作流。GPU 推理通过 Redis Streams 调用 embed worker；特征复用、检索、写入和删除由后端直接操作 Qdrant，没有独立向量服务和向量子任务队列。

- `webapp/app/api.py`：上传、任务状态、健康和统计接口。
- `webapp/app/schemas.py`：Pydantic 请求、响应、工作流结果和监控指标模型。
- `webapp/app/workflows.py`：图片添加、检索及删除工作流，直接返回对应的 Pydantic 结果模型；通过构造函数接收共享的 `S3` 实例。
- `webapp/app/tasks.py`：队列适配层，在 Redis 边界将结果模型序列化为 JSON 数据。
- `webapp/app/qdrant.py`：Qdrant HTTP 传输和集合初始化。
- `webapp/app/vector_repository.py`：按图片与模型组织的向量操作及输入校验。
- `webapp/app/feature_client.py`：webapp 自用的 Redis 推理客户端。
- `webapp/app/http.py`：HTTP JSON 请求及任务等待辅助函数。
- `webapp/app/config.py`：集中读取环境配置。

通过 `FEATURE_QUEUE_NAME`（默认 `features`）、`QDRANT_URL`、`QDRANT_COLLECTION`（默认 `truehero_images`）、Redis 和 S3 配置连接后端。`USER_WORKERS` 限制并发工作流数量。共享运行库位于同级 [utils 仓库](../utils/README.md)。

任务入口使用 `TaskProducer` 提交和读取结果，执行端使用独立的 `TaskConsumer`；生命周期显式启动消费者，关闭时先等待消费结束，再关闭 Redis 和 S3 连接。监控通过 `queue.monitor` 读取。

## 运行

将 `webapp`、`embed` 和 `utils` 三个仓库放在同一目录，在 `webapp` 仓库中复制 `.env.example` 为 `.env`，填写 S3 凭据，并在 `SEAWEED_DATA_DIR` 中提供 SeaweedFS 的 `s3.json`。模型放置位置见 [embed 说明](../embed/README.md)。随后运行 `bash start_services.sh`。单独构建 API 镜像可运行 `docker build --build-context utils-src=../utils -t truehero-webapp:1.0 .`。

如果仓库放在其他位置，可用 `EMBED_REPO_DIR` 和 `UTILS_REPO_DIR` 指定路径。

## 接入已有部署

从旧项目切换时，先停止旧 Compose 服务，再用绝对路径将 `QDRANT_DATA_DIR`、`SEAWEED_DATA_DIR` 和 `REDIS_DATA_DIR` 指向已有的数据目录。使用旧部署的 S3 凭据，必要时设置 `TRUEHERO_STATE_DIR`。如果旧部署使用原默认命名，在新 `.env` 中设置以下值以复用原有图库、对象和任务：

```dotenv
QDRANT_COLLECTION=sscd_images
S3_BUCKET=sscd-images
REDIS_KEY_PREFIX=sscd
```

将以 `SSCD_` 开头的旧项目环境变量改为 `TRUEHERO_` 前缀。保留原模型权重和预处理策略即可保留原有模型标识。
