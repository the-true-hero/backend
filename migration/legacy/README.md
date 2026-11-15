# 历史导入归档

以下原入口已从业务目录移除，源码以 `.txt` 保存，不再作为可执行工具维护：

- `services/import_via_api.py`：旧批量 API 导入器，已由 `../import_api.py` 替代。
- `services/index_gallery.py`：直接将本地缓存写入 Qdrant。
- `services/migrate_originals.py`：直接写 S3 的目录迁移器。
- `import_canonical.py`、`canonical_copy.ps1`：旧本地目录/tar 平铺入库。
- `add_gallery.py`：旧评测兼容入口。
- `eval/scripts/scale_evaluate.py`：包含原图库移动及软链接操作的扩库实验。

旧脚本依赖历史路径、缓存及评测环境，仅作源码归档。所有新导入都使用 migration 的公开 API 客户端。
