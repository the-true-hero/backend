# 当前数据布局：按内容哈希平铺原图

```text
/mnt/e/PixivBench/
├── originals/                      # 只放原图；没有数据集子目录或压缩包
│   ├── <SHA256>.jpg
│   ├── <SHA256>.png
│   └── <SHA256>.webp …
├── generated/
│   ├── <查询集指纹>/
│   │   ├── sources/<SHA256>.png     # 查询生成用的标准化副本，最长边不超过1024
│   │   ├── queries/<SHA256>/<处理方式>.png
│   │   ├── queries.json            # 查询与原图的对应关系
│   │   ├── traces.json             # 每次处理的实际参数
│   │   └── features.npy            # 查询特征及断点文件
│   └── legacy_initial/             # 历史测试变体、缩放副本与参数，不参与原图库扫描
├── cache/
│   ├── catalog.sqlite3 / catalog.json
│   ├── features.sqlite3            # 按内容ID、模型和预处理版本复用特征
│   ├── flattening/                 # 扁平化校验、截断包恢复和ZIP核对记录
│   ├── pipeline_validation/        # 小样本验证数据，不参与正式图库
│   └── legacy_initial/             # 旧特征、日志和元数据
├── runs/
│   ├── <本轮指纹>/                 # REPORT.md、summary.csv、逐条候选、图库映射
│   │   ├── SCALE_REPORT.md         # 固定查询的扩库对比
│   │   ├── scale_summary.csv       # 各规模、模式、处理方式的详细统计
│   │   └── ranks_*.npy             # 与 queries.json 顺序一致的逐条排名
│   ├── legacy_initial/             # 历史评估产物
│   └── latest.json                # 最近完成的标准评估路径
├── scale_experiments/
│   ├── fixed_source_catalog.json   # 跨批次固定来源候选，仅读取内容ID
│   └── <批次>/                    # 扩容前清单、导入记录、完成路径
├── LAYOUT_REPORT.json
├── run.sh
└── evaluate_scale.sh
```

原图名称为文件字节的SHA256，扩展名保留为对应图片格式。只去除字节完全相同的副本，不按相似度或作品去重；不重编码原图，不保留数据集目录分类。

完整tar中的图片解出后核对SHA256。截断tar只恢复字节完整且能正常解码的成员，不完整图片丢弃。分卷ZIP合并为可寻址的数据流读取，检查成员CRC和长度，按内容ID去重；不会把历史裁剪、旋转等测试变体导入原图库。完成校验后移除冗余压缩包和旧原图目录，历史测试产物单独归入 generated、runs、cache。

## 固定查询比较图库扩容

```sh
bash /mnt/e/PixivBench/evaluate_scale.sh
```

使用导入前已保存的来源清单，默认固定抽500张，每张执行26种处理，共13,000个查询。各规模均包含原图库，新增唯一内容按固定哈希顺序加入25%、50%、75%、100%。跨后续批次继续复用 fixed_source_catalog.json，不重新挑选来源群体。

raw对同一套特征只做一次全库打分，再限制候选列；centered在每个规模重新计算图库均值。没有拒绝阈值。按精确内容ID判分，同作品其他文件版本仍是其他候选。

报告包含Top1/3/5/10/20/50/100、MRR、排名分布、向量占用、单次搜索中位数及P95。搜索计时只含常驻图库的向量搜索，不包含图片解码、模型推理和启动加载。

固定查询只从旧来源抽样，衡量新增干扰图的影响，不代表新来源查询的表现。若同时恢复了旧压缩包中的漏计图片，这些图片也计入新增候选，恢复记录在 cache/flattening/。

## 从整个当前图库均匀抽样的独立评估

```sh
bash /mnt/e/PixivBench/run.sh --sources 500
```

此命令使用当前全部可解码、字节唯一原图抽样；来源群体可能改变，不能直接用两轮百分比衡量扩库的因果影响。

所有原图统一EXIF方向、透明通道白底、首帧、RGB与SSCD预处理。生成的查询保存为PNG；处理中的JPEG退化保留在PNG像素里。单个Bench避免同时运行多个任务；中断重跑可复用特征和查询断点。新结果不可与旧87,423张图库的历史实验直接比较。

扫描缓存按路径、大小和纳秒mtime复用哈希；若人为保持大小及mtime而修改字节，需要清除相应扫描缓存后重新导入。文件名本身不替代完整性校验。

相同来源、处理、模型和预处理的固定查询跨图库规模共用查询集目录及查询特征；图库扩容生成新的 runs 指纹，不重复生成完全相同的查询。

历史本地目录/tar 入库流程已经撤销，源码存放于 `migration/legacy/`。新导入通过独立的 [migration 项目](migration/README.md) 调用用户 API。导入 tar 数据前，在外部工作目录准备图片，再通过公开 API 提交；业务代码不执行归档解包、数据库导入或本地图库移动。
