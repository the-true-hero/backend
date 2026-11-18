"""Report saved Top-K robustness results."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results" / "robustness"
LABELS = {
    "C1": "裁剪，保留80%",
    "C2": "裁剪，保留55%",
    "Q1": "JPEG80或缩小到75%",
    "Q2": "缩小50%＋JPEG50",
    "Q3": "缩小25%再放大＋两轮低质量JPEG",
    "G1": "水平镜像",
    "G2": "随机±3°—10°旋转并填边",
    "G3": "90°/180°/270°及翻转组合",
    "L1": "亮度/对比度轻微调整",
    "L2": "色相/饱和度/gamma/色温调整",
    "L3": "灰度",
    "W1": "角落文字水印",
    "W2": "中央文字水印",
    "W3": "平铺斜向水印",
    "crop50_center": "中心裁剪，保留50%",
    "crop50_random": "随机裁剪，保留50%",
    "rotate90": "旋转90°",
    "rotate180": "旋转180°",
    "rotate270": "旋转270°",
    "rotate15": "旋转15°，扩展白色画布",
    "rotate45": "旋转45°，扩展白色画布",
    "mirror": "水平镜像",
    "resize256": "长边缩到256像素",
    "grayscale": "灰度",
    "screenshot65_light": "浅色模拟截图，图片占画布约65%",
    "screenshot30_dark": "深色模拟截图，图片占画布约30%",
    "border30": "白边，宽度为短边30%",
    "jpeg5rounds": "5轮缩放和JPEG转存",
    "share3_keep51": "3轮裁剪/调色/缩放/JPEG＋署名，剩余51.2%",
    "share3_keep51_rot90": "3轮转存，再旋转90°",
    "share3_keep51_screen30": "3轮转存，再嵌入占比30%深色截图",
    "crop50_rot15_jpeg": "保留50%＋旋转15°＋长边384＋JPEG45",
    "aspect_stretch15": "横向拉伸15%",
    "blur1_sharpen": "轻微模糊后锐化",
    "ops2": "2项处理组合",
    "ops3": "3项处理组合",
    "ops4": "4项处理组合",
    "ops5": "5项处理组合",
    "ALL": "全部（按本次抽样分布）",
}


def main():
    cfg = json.loads((OUT / "config.json").read_text())
    rows = list(csv.DictReader(open(OUT / "summary.csv")))
    lines = [
        "# SSCD：正常网络传播处理的 Top-K 鲁棒性",
        "",
        f'本次共 {cfg["queries"]:,} 次查询；基础图库 {cfg["base_gallery"]:,} 张，扩大图库 {cfg["extended_gallery"]:,} 张。',
        "目标是原图进入候选列表，由用户判断；没有相似度接受阈值，没有使用局部验证。",
        "",
        "## 数据与口径",
        "",
        "- Bench单项：500张来源的6625次查询，含裁剪、压缩、旋转、调色、水印；灰度125张，其余每个条件500张。",
        "- Bench组合：固定100张来源，按2/3/4/5项处理分层，每来源每层最多抽3个组合，共1069次查询。",
        "- Bench顺序变化：20张来源的520次查询，用于观察组合处理顺序变化。",
        "- 新增模拟：固定100张来源×20个条件，共2000次；测试脚本和每条查询种子可复现。",
        "- 排除裁剪C3（剩余30%）、反色、强染色和人为加噪；保留灰度、常规调色及较重JPEG/水印作为压力测试。",
        "- Bench裁剪C1/C2保留的是裁剪步骤输入图像的80%/55%；若先旋转扩展画布，真实原图保留面积可能不同。",
        "- 新增crop50直接从原图裁剪；share3为连续3次保留80%，累计约51.2%，不包括像素舍入误差。",
        "- 截图为脚本生成的界面画布，不是真实社交平台截图；不覆盖透视拍屏、遮挡、拼图或二次创作。",
        "- 额外73918张干扰图来自Bench现有Danbooru2023历史特征，同一SSCD模型及短边288，历史特征为FP16。",
        "- 历史额外特征直接复用，没有重新下载或提取；保留全部有效向量，没有按相似度排除疑似重复。",
        "- 图库原始2841张特征复用本次先前运行；所有本轮查询特征重新提取。centered固定使用原2841张图库的均值。",
        "- 按精确来源ID判分；额外图库中的相同作品/变体可能占据候选名次，尚未做作品级去重。",
        "- 同一来源的多个处理版本相关；分层组合样本不代表真实用户处理频率，不能用总平均代表线上成功率。",
        "",
        "## 分组总览",
        "",
        "| 查询集 | 模式 | 图库 | N | Top1 | Top5 | Top10 | Top20 | Top50 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    suite_names = {
        "existing_single": "Bench单项",
        "existing_combo": "Bench组合",
        "existing_order": "Bench顺序变化",
        "supplemental": "新增模拟",
    }
    for r in rows:
        if r["condition"] != "ALL":
            continue
        lines.append(
            "| "
            + suite_names[r["suite"]]
            + " | "
            + r["mode"]
            + " | "
            + r["gallery"]
            + " | "
            + r["n"]
            + " | "
            + " | ".join(
                f'{float(r["recall_at_"+str(k)]):.2%}' for k in [1, 5, 10, 20, 50]
            )
            + " |"
        )
    for mode in ["raw", "centered"]:
        lines += [
            "",
            f"## 扩大图库：{mode} 逐条件结果",
            "",
            "| 查询集 | 处理条件 | N | Top1 | Top5 | Top10 | Top20 | Top50 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            if (
                r["mode"] != mode
                or r["gallery"] != "extended"
                or r["condition"] == "ALL"
            ):
                continue
            lines.append(
                "| "
                + suite_names[r["suite"]]
                + " | "
                + LABELS.get(r["condition"], r["condition"])
                + " | "
                + r["n"]
                + " | "
                + " | ".join(
                    f'{float(r["recall_at_"+str(k)]):.2%}' for k in [1, 5, 10, 20, 50]
                )
                + " |"
            )
    lines += [
        "",
        "## 低成本 pHash 粗筛的代价",
        "",
        "在2841张基础图库上，用256位pHash先选100张，再用SSCD排序；单独计算原图进入前100/500的覆盖率。",
        "pHash距离相同的情况，覆盖率按所有同分错误图都排在真值之前保守计数；实际重排使用固定候选列表。",
        "",
        "| 查询集 | N | pHash前100覆盖 | pHash前500覆盖 | pHash100→SSCD Top10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for suite, m in cfg["phash_filter"].items():
        lines.append(
            f'| {suite_names[suite]} | {m["n"]} | {m["coarse100_recall"]:.2%} | '
            f'{m["coarse500_recall"]:.2%} | {m["coarse100_then_sscd_top10"]:.2%} |'
        )
    lines += [
        "",
        "## 计算成本",
        "",
        (
            f'- 本轮查询特征提取总时间 {cfg["feature_seconds"]:.1f} 秒，平均 {cfg["feature_ms"]:.1f} ms/次；含读取/预处理/pHash，不含检索。'
            if cfg["feature_seconds"]
            else "- 查询特征使用本轮缓存。"
        ),
        "- 硬件为GTX1650，d2l / PyTorch1.12；没有训练或修改模型。",
        f'- 扩大图库512维FP32向量理论存储：{cfg["extended_gallery"]*512*4/1024**2:.1f} MiB，FP16约减半，不含索引或元数据。',
        "- 下列为64查询一批的矩阵相似度计算与传输耗时，不含TopK选择/pHash/完整服务开销，不能等同单请求延迟：",
        f'  raw总计 {cfg["raw_retrieval_seconds"]:.2f} 秒；centered总计 {cfg["centered_retrieval_seconds"]:.2f} 秒。',
        "",
        "## 结果文件",
        "",
        "- summary.csv：全部分组、图库规模与模式的Top1/3/5/10/20/50/100命中数及比例。",
        "- predictions.jsonl：逐条排名、精确来源、前20候选、真值相似度与pHash筛选结果。",
        "- queries.json：来源、处理参数和新增条件随机种子；config.json：实验配置。",
        "- examples/：同一张来源图的20种新增处理图片与操作轨迹。",
        "- failures_top10.json：扩大图库Top10失败查询，供复核。",
        "",
    ]
    if (OUT / "retrieval_cost.json").exists():
        cost = json.loads((OUT / "retrieval_cost.json").read_text())
        lines += [
            "## 单查询检索耗时补测",
            "",
            f'图库常驻GPU，预热{cost["warmup"]}次后测试{cost["measured_queries"]}次；完整精确相似度计算、Top20和结果回传：中位数{cost["median_ms"]:.2f} ms，P95 {cost["p95_ms"]:.2f} ms。',
            "不包括图片解码、SSCD特征提取、首次加载和服务开销。详见retrieval_cost.json。",
            "",
            "方案建议见ASSESSMENT.md。",
            "",
        ]
    predictions = [json.loads(line) for line in open(OUT / "predictions.jsonl")]
    queries = json.loads((OUT / "queries.json").read_text())
    failures = [
        dict(**p, query_record=queries[p["index"]])
        for p in predictions
        if p["extended_rank"] > 10
    ]
    (OUT / "failures_top10.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2)
    )
    (OUT / "REPORT.md").write_text("\n".join(lines))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, mode in zip(axes, ["raw", "centered"]):
        subset = [
            r
            for r in rows
            if r["suite"] == "supplemental"
            and r["condition"] != "ALL"
            and r["mode"] == mode
            and r["gallery"] == "extended"
        ]
        x = range(len(subset))
        for k in [1, 5, 10, 20]:
            ax.plot(
                x,
                [float(r["recall_at_" + str(k)]) * 100 for r in subset],
                "-o",
                markersize=3,
                label=f"Top{k}",
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels(
            [r["condition"] for r in subset], rotation=70, ha="right", fontsize=7
        )
        ax.set_title(f'{mode}: {cfg["extended_gallery"]:,} gallery')
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("Retrieval recall (%)")
    fig.tight_layout()
    fig.savefig(OUT / "robustness.png", dpi=160)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
