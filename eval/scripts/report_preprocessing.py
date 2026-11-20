"""Render the completed resize-policy experiment as a standalone Markdown report."""

import argparse
import json
from pathlib import Path

POLICIES = ("small_288", "square_288", "square_320")


def percent(value):
    return f"{value * 100:.2f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.results / "results.json").read_text())
    concurrent = json.loads((args.results / "concurrency.json").read_text())
    config, performance, accuracy = (
        result["config"],
        result["performance"],
        result["accuracy"],
    )
    speedup = (
        performance["square_320"]["images_per_second"]
        / performance["small_288"]["images_per_second"]
    )
    delta = result["paired_source_bootstrap"]["square_320"]["recall_at_1"]
    recommendation = (
        "建议保留 small_288 作为全局默认：长截图召回损失不适合直接换取吞吐。"
        if delta["high"] < 0
        else "该样本不足以确认全局切换无损，切换前还需扩大质量验证。"
    )
    lines = [
        "# SSCD 预处理对比：small_288 与正方形缩放",
        "",
        "## 结论",
        "",
        f"square_320 的主测试吞吐提高 {(speedup-1)*100:.1f}%，Recall@1 下降 {-delta['delta']*100:.3f} 个百分点。{recommendation}本轮只做离线评估，线上仍使用 small_288。",
        "",
        "## 固定实验条件",
        "",
        f"- GPU：{config['gpu']}；PyTorch {config['torch']} / torchvision {config['torchvision']}。",
        f"- 同一模型：`{config['model_id']}`（此处是基线运行时的模型标识，三方案共享同一权重）。",
        f"- 随机种子 {config['seed']}；从 catalog 的 {config['catalog_count']:,} 张图片抽取 {config['gallery']:,} 张图库、{config['sources']} 个来源，每来源 26 种变换，共 {config['queries']:,} 个查询。",
        f"- 安全过滤：原图长宽比不超过 4、像素不超过 3,200 万；在抽样过程中排除数量为 `{config['excluded']}`。",
        "- 三方案都执行相同的 EXIF 校正、白底透明合成、首帧读取、ToTensor 和 ImageNet 输入归一化。正方形是直接拉伸，不做中心裁剪。",
        "- 查询来源先按历史评估协议限制长边到 1,024，再生成固定种子的裁剪、旋转、截图、压缩、水印等 26 类变换。",
        "- 每个方案重新计算对应的图库与查询；模型直接输出向量，不增加第二次 L2 归一化。以 exact float32 点积、1e-6 保守并列排名评分，内容 SHA256 是唯一正确匹配标签。",
        "",
        "## 主性能测试：单调用者、批量任务",
        "",
        "同一组 256 张原图字节预读到内存。每个任务至多 128 张，GPU batch 上限 8，预取 16，解码线程 8；每方案每轮先预热，再测量，交错顺序重复三轮，以下取中位数。计时含解码、缩放、归一化、H2D、模型计算和结果回传；不含磁盘、S3、Redis、Qdrant。",
        "",
        "| 方案 | 吞吐 图/秒 | 相对基线 | 三轮范围 | 单张 p50 ms | 单张 p95 ms | 平均 forward batch | CUDA 分配峰值 MiB |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    reference = performance["small_288"]["images_per_second"]
    for policy in POLICIES:
        metrics = performance[policy]
        values = [point["images_per_second"] for point in metrics["rounds"]]
        lines.append(
            f"| {policy} | {metrics['images_per_second']:.2f} | {metrics['images_per_second']/reference:.2f}× | {min(values):.2f}–{max(values):.2f} | {metrics['single_p50_ms']:.2f} | {metrics['single_p95_ms']:.2f} | {metrics['mean_forward_batch']:.2f} | {metrics['peak_allocated_mib']:.1f} |"
        )
    lines += [
        "",
        "CUDA 分配峰值仅指 PyTorch 进程分配器，不含驱动/context、同卡线上 worker 或所有设备内存。单张延迟来自每轮前 32 张图片；不能用批量吞吐提升比例推断单张请求同等提速。",
        "",
        "## 并发补充：相同 256 张、每任务 64 张",
        "",
        "该补充使用生产推理并发上限 8，分别以 1 与 4 个调用者执行同一批任务；同样预热、交错顺序、重复三轮后取中位数。每组新建调用线程池，显存峰值包含进程跨组缓存，因此作为并发诊断，不等同于长期运行的固定线程池基准。",
        "",
        "| 方案 | 1 并发 图/秒 | 4 并发 图/秒 | 4 并发相对基线 | 4 并发 CUDA 峰值 MiB |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    concurrency = concurrent["results"]
    concurrent_reference = concurrency["small_288/concurrency_4"]["images_per_second"]
    for policy in POLICIES:
        one, four = (
            concurrency[policy + "/concurrency_1"],
            concurrency[policy + "/concurrency_4"],
        )
        lines.append(
            f"| {policy} | {one['images_per_second']:.2f} | {four['images_per_second']:.2f} | {four['images_per_second']/concurrent_reference:.2f}× | {four['peak_allocated_mib']:.1f} |"
        )
    lines += [
        "",
        "并发性能存在明显轮次波动，以下为 4 并发三轮范围；中位数仅代表本次样本，不是稳定扩展系数：",
        "",
    ]
    for policy in POLICIES:
        points = concurrency[policy + "/concurrency_4"]["rounds"]
        values = [point["images_per_second"] for point in points]
        lines.append(f"- {policy}：{min(values):.2f}–{max(values):.2f} 图/秒。")

    lines += [
        "",
        "## 检索质量",
        "",
        "| 方案 | Recall@1 | Recall@10 | MRR | Top1 失败数 | 正样本平均相似度 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy in POLICIES:
        metrics = accuracy[policy]["overall"]
        failures = round((1 - metrics["recall_at_1"]) * config["queries"])
        lines.append(
            f"| {policy} | {percent(metrics['recall_at_1'])} | {percent(metrics['recall_at_10'])} | {metrics['mrr']:.5f} | {failures} / {config['queries']} | {metrics['positive_cosine_mean']:.4f} |"
        )
    lines += [
        "",
        "### Recall@1 配对差值的 95% 区间",
        "",
        "按 200 个来源整体 bootstrap 2,000 次，保留同一来源 26 个变换之间的相关性。单位为百分点，相对 small_288：",
        "",
    ]
    for policy in POLICIES[1:]:
        interval = result["paired_source_bootstrap"][policy]["recall_at_1"]
        lines.append(
            f"- {policy}：{interval['delta']*100:+.3f} pp，95% 区间 [{interval['low']*100:+.3f}, {interval['high']*100:+.3f}] pp。"
        )
    lines += [
        "",
        "### 按变换分类",
        "",
        "| 条件 | small_288 R@1 | square_288 R@1 | square_320 R@1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for condition in config["conditions"]:
        values = [
            percent(accuracy[policy]["conditions"][condition]["recall_at_1"])
            for policy in POLICIES
        ]
        lines.append("| " + condition + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "### 张量形状与像素量",
        "",
        "| 方案 | 图库输出形状种类 | 图库平均张量像素数 |",
        "| --- | ---: | ---: |",
    ]
    for policy in POLICIES:
        metrics = accuracy[policy]
        lines.append(
            f"| {policy} | {metrics['unique_gallery_shapes']} | {metrics['mean_gallery_tensor_pixels']:.0f} |"
        )
    lines += [
        "",
        "固定正方形同时改变了批处理效率、总像素量和长宽比，不能把全部加速归因于 batch。长截图被整体压成正方形时，主体区域的像素预算和形变均与保持长宽比的方案不同；分类结果显示其损失更集中。",
        "",
        "## 混用旧图库的附加诊断",
        "",
        "以下只改变查询预处理，图库仍为 small_288，不作为主配置推荐：",
        "",
        "| 查询预处理 | Recall@1 | Recall@10 |",
        "| --- | ---: | ---: |",
    ]
    for policy, metrics in result["mixed_query_policy"].items():
        lines.append(
            f"| {policy} | {percent(metrics['recall_at_1'])} | {percent(metrics['recall_at_10'])} |"
        )
    lines += [
        "",
        "正式切换前应更新 PREPROCESS_ID，并重新生成对应的图库向量与模型标识，避免未评估的混用。",
        "",
        "## 适用范围",
        "",
        "这是一轮受控样本实验：3,000 张候选图库、200 个来源、合成变换，而非全量 198,602 图或人工标注自然传播图片的评测。它没有测定误报率，也没有证明原相似度阈值仍然适用。应按实际长截图占比决定是否接受召回损失。",
        "",
        "线上 worker 保留运行；实验容器不连接线上数据库，只读原图。没有将任何方案部署到线上。",
        "",
        "## 复现与原始数据",
        "",
        "- 主程序：`eval/scripts/compare_preprocessing.py`。",
        "- 并发补充：`eval/scripts/compare_preprocessing_concurrency.py`。",
        "- 汇总程序：`eval/scripts/report_preprocessing.py`。",
        f"- 原始结果目录：`{args.results}`，含 config、manifest、逐轮性能、向量快照、逐条件 CSV 和完整 results.json。",
        "- 所有特征提取均在 `truehero-embed:1.0` GPU 容器中执行；具体挂载/参数见 `eval/README.md`。",
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
