# SSCD 服务 HTTP API

本文档描述 `start_services.sh` 启动的三个服务及其依赖的 Qdrant。默认服务仅监听本机。

用户服务由 FastAPI/Uvicorn 提供，交互式 OpenAPI 页面为 `http://127.0.0.1:8100/docs`，原始 OpenAPI JSON 为 `/openapi.json`。前端静态页面独立存放于 `web/index.html`。

| 服务 | 默认地址 | 用途 |
|---|---|---|
| 用户 API 和网页 | `http://127.0.0.1:8100` | 添加图片、搜索、轮询工作流任务 |
| 特征服务 | `http://127.0.0.1:8101` | 图片转 512 维 SSCD 特征向量 |
| 向量服务 | `http://127.0.0.1:8102` | Qdrant 向量入库和 Top-K 搜索 |
| Qdrant REST | `http://127.0.0.1:6333` | 向量数据库管理和索引导入 |

## 任务接口约定

用户 API、特征服务和向量服务均采用异步 HTTP 任务。成功提交返回 `202 Accepted` 和 `job_id`；用 `GET .../jobs/{job_id}` 查询进度。

```json
{"job_id":"866e1c00254648e5829f79c59decdec7","status":"queued"}
```

任务状态对象：

```json
{
  "id":"866e1c00254648e5829f79c59decdec7",
  "kind":"search:.jpg:10",
  "status":"running",
  "result":null,
  "error":null,
  "created_at":1794700000.0,
  "updated_at":1794700001.0
}
```

`status` 为 `queued`、`running`、`completed` 或 `failed`。成功时 `result` 为该操作响应对象；失败时 `error` 包含错误描述。任务记录和队列保存在本机 Linux 状态目录 `/home/z0z0r4/.local/share/sscd/service_queue/` 下的 SQLite 数据库中，避免把高频队列 I/O 放在 `/mnt/e` 慢速盘。服务重启会把遗留的 `running` 任务重新排队；因此写向量任务采用幂等 upsert。

所有错误响应均为 JSON：

```json
{"error":"具体错误信息"}
```

## 用户服务：8100

### `GET /`

返回网页。支持拖放、文件选择和剪贴板粘贴；网页会自动提交任务并轮询状态。

### `GET /health`

返回用户服务状态和后台服务地址。

```json
{"status":"ok","feature_service":"http://127.0.0.1:8101","vector_service":"http://127.0.0.1:8102"}
```

### `GET /api/stats`

返回 Qdrant 当前向量条目数、已完成索引数和集合状态。

```json
{"collection":"sscd_images","images":198603,"indexed_vectors":198602,"status":"green"}
```

### `GET /api/metrics`

聚合返回用户工作流、特征队列和向量队列的等待/运行任务数、Qdrant 数据库状态与硬件状态。只把独立特征 worker 进程作为 worker 列出，包含主机、PID、绑定设备及该机器的 CPU/内存/GPU采样；用户工作流和向量队列的内部消费者线程不列为 worker。

```json
{"user":{"queue":{"counts":{"queued":0,"running":1,"completed":10,"failed":0}}},"feature":{"configured_devices":["0"],"queue":{"counts":{"queued":2,"running":1},"workers":[{"host":"host-a","pid":1234,"device":"cuda:0","status":"busy","telemetry":{"host":{"cpu_utilization_percent":18.2,"memory":{"used_percent":28.5,"available_bytes":12000000000}},"gpus":[{"index":0,"name":"NVIDIA GPU","utilization_percent":34,"memory_used_bytes":2147483648,"memory_total_bytes":4294967296,"temperature_c":65,"power_watts":42.0}]}}]}},"vector":{"search_engine":"Qdrant","search_device":"CPU","collection":{"status":"green","points":198603,"indexed_vectors":198602,"segments":4},"queue":{"counts":{"queued":0,"running":2,"completed":120,"failed":0},"p95_duration_seconds":0.006}},"device":{"host":{"cpu_count":16,"cpu_utilization_percent":18.2,"memory":{"total_bytes":16777216000,"available_bytes":12000000000,"used_percent":28.5}},"gpus":[],"gpu_available":true}}
```

### `GET /api/device`

单独返回 CPU、内存和 GPU 设备状态。GPU 信息由本机 `nvidia-smi` 采集，不依赖额外 exporter；没有 NVIDIA 工具时仍返回 CPU 和内存数据，并带 `gpu_available:false`。

### `GET /api/jobs/{job_id}`

查询添加或搜索的工作流任务。成功的 `result` 见下面两个提交接口。

### `POST /api/add`

使用 `multipart/form-data` 上传图片，文件字段为 `image`。支持 JPG/JPEG、PNG、WebP、BMP、GIF、TIFF，单张最大 32 MiB。服务计算 SHA256，将原始字节保存为 `originals/<sha256>.<extension>`，提取特征并将向量写入 Qdrant。

```sh
curl -F 'image=@./image.jpg' http://127.0.0.1:8100/api/add
```

提交返回 `202` 和任务 ID。完成后的 `result`：

```json
{"id":"<64位SHA256>","filename":"<64位SHA256>.jpg","indexed":true}
```

同一内容重复添加会使用同一 SHA256 标识和 Qdrant 点 ID。

### `POST /api/search`

使用 `multipart/form-data` 上传查询图片，字段 `image` 必填，`limit` 可选，范围 1–100，默认 10。服务提取查询向量并请求 Qdrant 搜索。

```sh
curl -F 'image=@./query.jpg' -F 'limit=10' http://127.0.0.1:8100/api/search
```

提交返回 `202` 和任务 ID。完成后的 `result`：

```json
{"results":[
  {"id":"<64位SHA256>","filename":"<64位SHA256>.jpg","score":1.0}
]}
```

### `GET /image/{sha256}`

按 64 位小写 SHA256 返回原图字节，供网页显示搜索候选图片。无此图片时返回 `404`。

## 特征服务：8101

### `GET /health`

返回模型配置、向量维数、队列任务数和独立特征 worker 实例。模型实际由独立进程加载，API 进程不执行推理。

```json
{"status":"ok","model":"sscd_disc_mixup.torchscript.pt","device":"auto","dimension":512,"configured_devices":["0"],"queue_metrics":{"counts":{"queued":0,"running":0,"completed":12,"failed":0},"workers":[{"host":"host-a","pid":1234,"device":"cuda:0","status":"idle","telemetry":{"host":{"cpu_utilization_percent":18.2,"memory":{"used_percent":28.5}}}}]}}
```

### `GET /v1/metrics`

返回特征任务等待/运行数量、吞吐、任务耗时和真实 worker 实例清单。向量服务同路径返回等待/运行任务数、Qdrant 集合状态、点数、索引点数、segment 数和向量请求耗时。用户服务队列也只报告任务数，不把内部工作线程列为 worker。

```json
{"role":"queue_api","configured_devices":["0"],"queue":{"counts":{"queued":3,"running":1,"completed":120,"failed":0},"throughput_tasks_per_second":0.033,"p95_duration_seconds":0.83,"workers":[{"host":"host-a","pid":1234,"device":"cuda:0","status":"busy","current_task":"...","telemetry":{"host":{"cpu_utilization_percent":18.2,"memory":{"used_percent":28.5}},"gpus":[{"index":0,"utilization_percent":34,"memory_used_bytes":2147483648,"memory_total_bytes":4294967296}]}}]}}
```

### `POST /v1/jobs`

请求体直接使用图片原始字节，`Content-Type` 可设为图片 MIME 类型或 `application/octet-stream`。大小为 1 byte–32 MiB。图片方向按 EXIF 校正，透明通道合成白底，然后执行 SSCD 预处理。

```sh
curl --data-binary @./image.jpg -H 'Content-Type: image/jpeg' http://127.0.0.1:8101/v1/jobs
```

提交返回 `202`。完成后的任务 `result`：

```json
{"dimension":512,"vector":[0.01,-0.02,"…共512个浮点数…"]}
```

### `GET /v1/jobs/{job_id}`

查询特征生成任务状态和结果。

## 向量服务：8102

### `GET /health`

检查 Qdrant 集合连通性，返回集合名和向量维数。Qdrant 不可用时返回 `503`。

### `GET /v1/stats`

返回集合名、点数量、已建索引的向量数和 Qdrant 集合状态。用户服务的 `/api/stats` 会转发此统计。

### `POST /v1/jobs`

接收 JSON，字段 `operation` 选择 `upsert` 或 `search`。两种操作都返回 `202` 和任务 ID。

添加向量请求：

```json
{"operation":"upsert","id":"<64位SHA256>","filename":"image.jpg","vector":[0.01,-0.02,"…共512个浮点数…"]}
```

成功结果：

```json
{"id":"<64位SHA256>","indexed":true}
```

搜索请求：

```json
{"operation":"search","vector":[0.01,-0.02,"…共512个浮点数…"],"limit":10}
```

`limit` 默认为 10，并限制在 1–100。成功结果包含 `results` 和 Qdrant 返回的 `qdrant_search_seconds`。相似度使用 Qdrant 的 Cosine 距离；Qdrant 在本配置中使用 CPU 执行查询。

### `GET /v1/jobs/{job_id}`

查询入库或向量检索任务状态和结果。

## Qdrant REST 接口

Qdrant 管理 API 在 `127.0.0.1:6333`，由 Docker Compose 启动，集合名默认 `sscd_images`。项目通过 Qdrant REST 使用以下接口：

| 方法和路径 | 用途 |
|---|---|
| `GET /collections/sscd_images` | 集合信息与统计 |
| `PUT /collections/sscd_images` | 首次创建 512 维 Cosine 集合 |
| `PUT /collections/sscd_images/points?wait=true` | 批量写入/更新向量 |
| `POST /collections/sscd_images/points/search` | 余弦 Top-K 检索 |

Qdrant 存储目录为 `/mnt/e/PixivBench/vector_db/qdrant/`。Qdrant 自带 REST API/UI 文档端点也可通过本机管理端口访问。

## 队列 worker

特征 HTTP API 不加载模型；独立 `feature_worker.py` 进程加载模型，并从共享 SQLite 队列原子领取任务。按设备配置 worker，每张 GPU 绑定一个特征 worker；多个设备的空闲 worker 自动分担队列积压。扩展到两张 GPU：

```sh
FEATURE_WORKER_DEVICES=0,1 bash /home/z0z0r4/projects/SSCD/start_services.sh
```

再次运行启动脚本可增加或移除设备 worker；同一主机上的 worker 共享 `/home/z0z0r4/.local/share/sscd/service_queue/features.sqlite3`。编号 `0,1` 分别绑定 `cuda:0`、`cuda:1`，也可指定 `cpu`。设备列表不允许重复，避免多个模型 worker 无意绑定同一设备。

默认配置为每张 GPU 一个特征 worker。用户和向量队列内部的消费者线程不作为 worker 暴露。性能检测通过 `/api/metrics` 或各服务 `/v1/metrics` 获取，无需压测工具。

向量检索计算在 Qdrant 内部完成，不将队列消费线程作为 worker 实例列出。查询向量的 GPU 推理由特征 worker 承担；扩 GPU 时通过 `FEATURE_WORKER_DEVICES` 配置每卡一个 worker。Qdrant 默认 `max_search_threads: 0`，按可用 CPU 自动选择搜索线程；单次延迟还受 HNSW 参数和 segment 布局影响。应结合 `/api/metrics` 中的 CPU 利用率、等待/运行任务数、Qdrant 单次搜索耗时和索引状态判断瓶颈。

## 模型绑定与缺项补齐

特征由 `(图片 SHA256, model_id)` 唯一标识。`model_id` 使用实际模型文件 SHA256 加预处理版本，不能把不同模型或预处理的向量混用。

`POST /api/add` 分别补齐 S3 文件、持久化特征缓存和 Qdrant 索引。已有当前模型特征时不读取原图、不执行模型推理；缓存缺失时可从带相同模型标记的 Qdrant 记录恢复。响应增加 `model_id`、`feature_reused`、`feature_source`（`cache`/`index`/`inference`）和 `index_reused`。

向量 `/v1/jobs` 请求必须携带 `model_id`；检索只返回该模型记录。`POST /v1/features/lookup` 接收 `id` 和 `model_id`，返回向量或 `null`。索引 ID 由图片与模型共同生成，多个模型可以共存。旧的无模型标记记录保留，但不用于当前模型检索；再次入库时会补齐带模型标记的记录。

worker 的 `FEATURE_CACHE_DB` 指定特征缓存 SQLite 文件，默认位于特征队列旁的 `image_features.sqlite3`；`VECTOR_URL` 指向 query 服务。缓存及按图片/模型的文件锁随状态卷持久化，里面只保存向量和元数据。
