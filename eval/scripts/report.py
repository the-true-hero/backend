"""Generate a report and crop recall plot from completed benchmark outputs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results" / "baseline"


def main():
    config = json.loads((OUT / "config.json").read_text())
    metrics = json.loads((OUT / "metrics.json").read_text())
    tables = {
        mode: list(csv.DictReader(open(OUT / f"{mode}_summary.csv")))
        for mode in ["raw", "centered"]
    }
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for mode, rows in tables.items():
        rows = sorted(
            (
                r
                for r in rows
                if r["group"].startswith("synthetic") and r["crop_kind"] == "all"
            ),
            key=lambda r: float(r["nominal_keep"]),
        )
        for key, label, style in [
            ("recall_at_1", "R@1", "-o"),
            ("recall_at_10", "R@10", "--s"),
        ]:
            ax.plot(
                [float(r["nominal_keep"]) * 100 for r in rows],
                [float(r[key]) * 100 for r in rows],
                style,
                label=f"{mode} {label}",
            )
    ax.set(
        xlabel="Original area retained (%)",
        ylabel="Retrieval recall (%)",
        ylim=(0, 102),
        title=f'SSCD crop retrieval: {config["gallery_n"]:,} gallery images, '
        f'{len(config["selected_sources"])} source images',
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "crop_recall.png", dpi=180)
    plt.close(fig)
    lines = [
        "# SSCD 本地裁剪检索测试",
        "",
        "本次重新提取特征并运行精确余弦检索；历史结果仅用于了解数据结构，没有作为本次结果复用。",
        "",
        f'- 模型：`sscd_disc_mixup`，512 维；SHA256 `{config["model_sha256"]}`。',
        f'- 环境：d2l / PyTorch {config["torch"]} / {config["gpu"] or "CPU"}。',
        f'- 图库：PixivBench 的全部 {config["gallery_n"]:,} 张 PNG，包括 500 张查询来源和 2,341 张干扰图。',
        "- PixivBench 图库来自 `/mnt/e/Pixiv`，已缩到长边不超过 1024；本次没有在完整 Pixiv 图库搜索。",
        "- 预处理：短边 288、保留宽高比、RGB、ImageNet 归一化；不做中心裁剪，不使用旋转/翻转增强。",
        "- 现有裁剪集：全部 500 张来源 × 3 档（剩余面积 80%、55%、30%），共 1,500 次查询。",
        f'- 新裁剪集：固定种子 {config["seed"]}，随机选择 {len(config["selected_sources"])} 张来源；每个裁剪档各有中心、随机角落、随机位置三种裁剪。',
        "- 新裁剪保持原宽高比、不额外压缩；100% 档只测试一次原图；具体坐标在 `queries.json`。",
        "- raw：直接比较模型输出。centered：减去全部图库向量均值后重新归一化，不训练模型。",
        "",
        "## 新生成的裁剪查询",
        "",
        "表中百分比是剩余面积，R@1 是正确原图排第一的比例；每个裁剪档 300 次查询，100% 档 100 次。",
        "",
        "| 剩余面积 | raw R@1 | raw R@10 | raw 正确且接受 | centered R@1 | centered R@10 | centered 正确且接受 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for raw in tables["raw"]:
        if not raw["group"].startswith("synthetic") or raw["crop_kind"] != "all":
            continue
        centered = next(
            r
            for r in tables["centered"]
            if r["group"] == raw["group"] and r["crop_kind"] == "all"
        )
        lines.append(
            f'| {float(raw["nominal_keep"]):.0%} | {float(raw["recall_at_1"]):.1%} | '
            f'{float(raw["recall_at_10"]):.1%} | {float(raw["correct_accepted_rate"]):.1%} | '
            f'{float(centered["recall_at_1"]):.1%} | {float(centered["recall_at_10"]):.1%} | '
            f'{float(centered["correct_accepted_rate"]):.1%} |'
        )
    lines += [
        "",
        "**排名正确与通过阈值是两回事：raw 在剩余 20% 时 R@1 为 97.3%，但在本次负样本校准阈值下只有 20.3% 能正确且被接受。剩余 10% 及以下时没有查询通过该阈值。**",
        "",
        "这说明全局相似度随重度裁剪下降，跨裁剪程度共用单一阈值会损失召回；高候选召回适合配合局部验证，但本次没有验证该组合。",
        "",
        "![裁剪召回曲线](crop_recall.png)",
        "",
        "## 现有裁剪集",
        "",
        "| 档位 | 查询数 | raw R@1 | centered R@1 |",
        "|---|---:|---:|---:|",
    ]
    for raw in tables["raw"]:
        if not raw["group"].startswith("existing") or raw["crop_kind"] != "all":
            continue
        centered = next(
            r
            for r in tables["centered"]
            if r["group"] == raw["group"] and r["crop_kind"] == "all"
        )
        lines.append(
            f'| {raw["group"]}（剩余 {float(raw["nominal_keep"]):.0%}） | {raw["n"]} | '
            f'{float(raw["recall_at_1"]):.1%} | {float(centered["recall_at_1"]):.1%} |'
        )
    lines += [
        "",
        "## 拒绝无对应原图的查询",
        "",
        "负样本按来源图片划分校准集与测试集，避免同一来源的不同变换跨集。阈值在校准集上设置，测试集不参与调阈值。",
        "依据历史审计记录排除来源 n02853，其在图库中存在变体；本次未重新进行完整负样本标签审计。",
        "",
    ]
    for mode in ["raw", "centered"]:
        m = metrics[mode]
        lines.append(
            f'- {mode}：阈值 {m["threshold"]:.4f}（严格大于才接受）；'
            f'校准 {m["calibration_n"]} 张，FPR {m["calibration_fpr"]:.2%}；'
            f'独立测试 {m["test_n"]} 张，误接受 {m["test_false_positives"]} 张，FPR {m["test_fpr"]:.2%}。'
        )
    lines += [
        "",
        "各裁剪档的 `correct_accepted_rate` 位于 summary CSV，要求排第一且超过上述阈值。",
        "",
        "## 耗时与局限",
        "",
        f'- 图库提取：{metrics["timing"]["gallery_seconds"]:.1f} 秒；查询提取：{metrics["timing"]["query_seconds"]:.1f} 秒。',
        f'- 平均每次查询特征提取：{metrics["timing"]["query_ms"]:.1f} ms，含读取、预处理和 CPU/GPU 数据传输，不含检索。',
        "- 新裁剪只有 100 张独立来源，三个位置的结果相关，不能当作 300 张独立图片。",
        "- 结论只适用于当前插画样本和 2,841 张图库；扩大图库可能降低召回并增加误报。",
        "- 按精确来源 ID 判分；相似版本或重复图片可能被算作错误。没有人工复核全部错误。",
        "- 负样本数量有限且含混合变换，不能用来证明大规模低误报率或裁剪专属误报率。",
        "- 本次只测试 SSCD，没有运行 XFeat 或局部几何验证。",
        "",
        "## 结果文件",
        "",
        "- `raw_summary.csv` / `centered_summary.csv`：各裁剪档和裁剪位置的 R@1、R@10、R@50、接受率。",
        "- `*_predictions.jsonl`：每次查询的真值、排名、相似度、前五候选及裁剪坐标。",
        "- `config.json` / `queries.json`：模型校验值、环境、样本与实验参数。",
        "- `gallery.npy` / `queries.npy`：本次重新计算的特征。",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
