# SSCD Webapp

该目录包含唯一的 FastAPI HTTP 入口、浏览器页面和图片工作流。GPU 推理通过 Redis Streams 调用 embed worker；特征复用、检索、写入和删除由后端直接操作 Qdrant，没有独立向量服务和向量子任务队列。

- `app/api.py`：上传、任务状态、健康和统计接口。
- `app/schemas.py`：Pydantic 请求、响应、工作流结果和监控指标模型。
- `app/workflows.py`：图片添加、检索及删除工作流，直接返回对应的 Pydantic 结果模型；通过构造函数接收共享的 `S3` 实例。
- `app/tasks.py`：队列适配层，在 Redis 边界将结果模型序列化为 JSON 数据。
- `app/qdrant.py`：Qdrant HTTP 传输和集合初始化。
- `app/vector_repository.py`：按图片与模型组织的向量操作及输入校验。
- `app/feature_client.py`：webapp 自用的 Redis 推理客户端。
- `app/http.py`：HTTP JSON 请求及任务等待辅助函数。
- `app/config.py`：集中读取环境配置。

通过 `FEATURE_QUEUE_NAME`（默认 `features`）、`QDRANT_URL`、`QDRANT_COLLECTION`（默认 `sscd_images`）、Redis 和 S3 配置连接后端。`USER_WORKERS` 限制并发工作流数量。共享运行库位于 `shared/sscd/`，详见 [工程说明](../docs/ARCHITECTURE.md)。

任务入口使用 `TaskProducer` 提交和读取结果，执行端使用独立的 `TaskConsumer`；生命周期显式启动消费者，关闭时先等待消费结束，再关闭 Redis 和 S3 连接。监控通过 `queue.monitor` 读取。
