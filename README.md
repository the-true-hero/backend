# truehero Webapp

提供完成图片上传、相似图片检索流程的网页与 API。

```mermaid
flowchart TD
    subgraph query["查询"]
        direction TD
        QA["webapp 上传查询图"] --> |写入临时图| QS["S3 · queries/"]
        QS -->|写入成功后入队| QR["Redis · 添加任务"]
        QR --> QV{"Qdrant 已有该图的向量？"}
        QV -->|有，复用向量| QD["Qdrant · 相似图检索"]
        QV -->|无，Redis · 提交 features 任务| QE["embed_worker"]
        QS -.->|读取查询图| QE
        QE -->|返回向量给 webapp| QD
        QD --> QF["返回检索结果"]
        QF -.->|尝试删除临时图| QS
    end

    subgraph build["构建索引"]
        direction TD
        BA["webapp 上传原图"] -->|查重，缺失时写入| BS["S3  originals/"]
        BS --> BR["Redis · 添加任务"]
        BR --> BV{"Qdrant 已有该图的向量？"}
        BV -->|有，复用向量| BF["返回入库结果"]
        BV -->|无，Redis · 提交 features 任务| BE["embed_worker"]
        BS -.->|读取原图| BE
            BE -->|返回向量给 webapp| BD["Qdrant · 写入向量"]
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

更多环境变量直接参见 `docker-compose.yml`。