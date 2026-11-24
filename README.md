# truehero Backend

提供图片入库与相似图片检索 API。浏览器界面由独立的 [truehero Frontend](https://github.com/the-true-hero/frontend) 提供。

```mermaid
flowchart TD
    subgraph query["查询"]
        direction TD
        QA["backend 上传查询图"] --> |写入临时图| QS["S3 · queries/"]
        QS -->|写入成功后入队| QR["Redis · 添加任务"]
        QR --> QV{"Qdrant 已有该图的向量？"}
        QV -->|有，复用向量| QD["Qdrant · 相似图检索"]
        QV -->|无，Redis · 提交 features 任务| QE["embed_worker"]
        QS -.->|读取查询图| QE
        QE -->|返回向量给 backend| QD
        QD --> QF["返回检索结果"]
        QF -.->|尝试删除临时图| QS
    end

    subgraph build["构建索引"]
        direction TD
        BA["backend 上传原图"] -->|查重，缺失时写入| BS["S3  originals/"]
        BS --> BR["Redis · 添加任务"]
        BR --> BV{"Qdrant 已有该图的向量？"}
        BV -->|有，复用向量| BF["返回入库结果"]
        BV -->|无，Redis · 提交 features 任务| BE["embed_worker"]
        BS -.->|读取原图| BE
            BE -->|返回向量给 backend| BD["Qdrant · 写入向量"]
        BD --> BF
    end

```


## 部署

你需要提供 S3 兼容的对象存储服务用于存放图片（Docker Compose 中默认部署了 SeaweedFS），以及部署用于向量嵌入的 [the-true-hero/embed_worker](https://github.com/the-true-hero/embed_worker)，除此之外，还依赖 redis 和 qdrant。

你需要自行配置 S3 的认证。如果使用 SeaweedFS，你应该

```bash
mkdir -p data/seaweedfs
cat > data/seaweedfs/s3.json <<'JSON'
{
  "identities": [
    {
      "name": "truehero",
      "credentials": [
        {
          "accessKey": "truehero",
          "secretKey": "REPLACE_WITH_YOUR_SECRET_KEY"
        }
      ],
      "actions": ["Admin", "Read", "Write", "List", "Tagging"]
    }
  ]
}
JSON
```

然后配置 `AWS_ACCESS_KEY_ID` 和 `AWS_SECRET_ACCESS_KEY` 环境变量（同样在接下来的 embed_worker 中也需要配置）。

使用有镜像读取权限的 GitHub 凭据运行 `docker login ghcr.io`，然后运行 `docker compose up -d`。前端容器可在 `truehero_default` 网络上访问 `backend:8100`。

从旧版升级时，先拉取新镜像，再停止旧容器以释放宿主机的 8100 端口。默认 Compose 项目名下可执行以下命令。

```sh
docker compose pull backend
docker stop truehero-webapp-1
docker compose up -d --no-deps backend
curl --fail http://127.0.0.1:8100/health
```

确认新后端健康后，可运行 `docker rm truehero-webapp-1` 清理旧容器。如需指定镜像版本，使用 `BACKEND_IMAGE_TAG`。

更多环境变量参见 `docker-compose.yml`。
