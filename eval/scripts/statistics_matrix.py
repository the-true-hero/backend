"""Summarize saved predictions; no model inference or threshold fitting."""

import collections
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "baseline"


def save_csv(name, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matrix(mode, group, kind, rs, threshold):
    positive = bool(rs[0]["gt"])
    correct = [r["rank"] == 1 for r in rs]
    accept = [r["top_score"] > threshold for r in rs]
    row = dict(
        mode=mode,
        group=group,
        crop_kind=kind,
        n=len(rs),
        threshold=threshold,
        correct_accepted=(
            sum(c and a for c, a in zip(correct, accept)) if positive else ""
        ),
        correct_rejected=(
            sum(c and not a for c, a in zip(correct, accept)) if positive else ""
        ),
        wrong_accepted=(
            sum(not c and a for c, a in zip(correct, accept)) if positive else ""
        ),
        wrong_rejected=(
            sum(not c and not a for c, a in zip(correct, accept)) if positive else ""
        ),
        negative_accepted=sum(accept) if not positive else "",
        negative_rejected=sum(not a for a in accept) if not positive else "",
    )
    for label, lo, hi in [
        ("rank_1", 1, 1),
        ("rank_2_10", 2, 10),
        ("rank_11_50", 11, 50),
        ("rank_above_50", 51, 10**9),
    ]:
        row[label] = sum(lo <= r["rank"] <= hi for r in rs) if positive else ""
    row["recall_at_1"] = sum(correct) / len(rs) if positive else ""
    row["recall_at_10"] = sum(r["rank"] <= 10 for r in rs) / len(rs) if positive else ""
    row["recall_at_50"] = sum(r["rank"] <= 50 for r in rs) / len(rs) if positive else ""
    row["correct_accepted_rate"] = row["correct_accepted"] / len(rs) if positive else ""
    row["top1_precision_among_accepted"] = (
        row["correct_accepted"] / sum(accept) if positive and sum(accept) else ""
    )
    row["negative_fpr"] = sum(accept) / len(rs) if not positive else ""
    return row


def table(rows):
    lines = [
        "| 分组 | N | 正确且接受 | 正确但拒绝 | 错误且接受 | 错误且拒绝 | 真值前10 | 真值前50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        group = (
            r["group"]
            .replace("synthetic_keep_", "新增 剩余 ")
            .replace("existing_C", "已有 C")
        )
        if r["group"].startswith("synthetic"):
            group = f'新增 剩余 {float(r["group"].split("_")[-1]):.0%}'
        lines.append(
            f'| {group} | {r["n"]} | {r["correct_accepted"]} | '
            f'{r["correct_rejected"]} | {r["wrong_accepted"]} | {r["wrong_rejected"]} | '
            f'{r["rank_1"]+r["rank_2_10"]} | {r["rank_1"]+r["rank_2_10"]+r["rank_11_50"]} |'
        )
    return lines


def main():
    metrics = json.loads((OUT / "metrics.json").read_text())
    matrices, quantiles, sweeps = [], [], []
    report = [
        "# SSCD 完整统计矩阵",
        "",
        "本文件直接统计本次保存的全部预测，不重新运行模型或调整实验。",
        "",
        "接受规则：最高余弦相似度严格大于该模式的固定阈值。正确：精确来源 ID 排第一。",
        "每个正样本条件分为正确且接受、正确但拒绝、错误且接受、错误且拒绝四格，四格之和为 N。",
        "“错误且拒绝”意味着没有输出错误映射，但查询实际有对应原图，所以仍是漏检；不是负样本真阴性。",
        "前10/前50仅统计候选排名，不施加阈值。已有 C1/C2/C3 分别剩余 80%/55%/30%。",
        "",
        "新增裁剪与已有裁剪部分共享来源，位置之间也相关，不能把这些查询当作完全独立的图片。",
        "",
        "## 阈值来源",
        "",
        "负样本按来源分为校准集371次查询/124个来源、测试集374次查询/125个来源，无来源交叉。",
        "阈值取校准最高分的第 ceil(0.99*N) 个顺序统计量，接受规则用严格 >，故每个模式校准误接受3/371=0.809%。",
        "测试集每个模式误接受0/374；这不代表总体误报率为零。负样本含混合变换，也未经本次完整人工重审。",
        "",
    ]
    for mode in ["raw", "centered"]:
        threshold = metrics[mode]["threshold"]
        groups = collections.defaultdict(list)
        for line in open(OUT / f"{mode}_predictions.jsonl"):
            r = json.loads(line)
            groups[r["group"]].append(r)
        for group, rs in groups.items():
            kinds = ["all"] + sorted({r["crop_kind"] for r in rs})
            for kind in kinds:
                subset = (
                    rs if kind == "all" else [r for r in rs if r["crop_kind"] == kind]
                )
                row = matrix(mode, group, kind, subset, threshold)
                matrices.append(row)
                if subset[0]["gt"]:
                    assert sum(
                        row[k]
                        for k in [
                            "correct_accepted",
                            "correct_rejected",
                            "wrong_accepted",
                            "wrong_rejected",
                        ]
                    ) == len(subset)
                    assert sum(
                        row[k]
                        for k in ["rank_1", "rank_2_10", "rank_11_50", "rank_above_50"]
                    ) == len(subset)
                for field in ["top_score", "gt_score"]:
                    values = [r[field] for r in subset if r[field] is not None]
                    if values:
                        qs = np.quantile(values, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
                        quantiles.append(
                            dict(
                                mode=mode,
                                group=group,
                                crop_kind=kind,
                                field=field,
                                n=len(values),
                                **{
                                    key: float(value)
                                    for key, value in zip(
                                        [
                                            "min",
                                            "p05",
                                            "p25",
                                            "p50",
                                            "p75",
                                            "p95",
                                            "max",
                                        ],
                                        qs,
                                    )
                                },
                            )
                        )
        report += [f"## {mode}：阈值 {threshold:.10f}", ""]
        rows = [
            r
            for r in matrices
            if r["mode"] == mode
            and r["crop_kind"] == "all"
            and r["correct_accepted"] != ""
        ]
        report += table(rows) + [""]
        for group in ["negative_calibration", "negative_test"]:
            rs = groups[group]
            n = sum(r["top_score"] > threshold for r in rs)
            report += [f"- {group}：N={len(rs)}，错误接受={n}，正确拒绝={len(rs)-n}。"]
        report += [""]
        for t in sorted(
            set(
                [
                    0.0,
                    0.2,
                    0.25,
                    0.3,
                    0.35,
                    0.4,
                    0.45,
                    0.5,
                    threshold,
                    0.55,
                    0.6,
                    0.65,
                    0.7,
                    0.75,
                ]
            )
        ):
            for group, rs in groups.items():
                sweeps.append(matrix(mode, group, "all", rs, t))
    save_csv("decision_matrix.csv", matrices)
    save_csv("score_quantiles.csv", quantiles)
    save_csv("threshold_sweep.csv", sweeps)
    report += [
        "## 剩余20%时的相似度分布",
        "",
        "以下为原图对应的相似度分位数，不是错误候选的相似度。",
        "",
        "| 模式 | 最小 | P05 | P25 | 中位数 | P75 | P95 | 最大 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for q in quantiles:
        if (
            q["group"] == "synthetic_keep_0.2"
            and q["crop_kind"] == "all"
            and q["field"] == "gt_score"
        ):
            report += [
                "| "
                + q["mode"]
                + " | "
                + " | ".join(
                    f"{q[k]:.4f}"
                    for k in ["min", "p05", "p25", "p50", "p75", "p95", "max"]
                )
                + " |"
            ]
    report += [
        "",
        "## raw 剩余20%：降低阈值的影响",
        "",
        "这是同一批数据的事后敏感性分析，不是新的独立验证，也没有据此重新选择默认阈值。",
        "",
        "| 阈值 | 正确接受/300 | 错误接受/300 | 校准负样本误接受/371 | 测试负样本误接受/374 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in sweeps:
        if row["mode"] == "raw" and row["group"] == "synthetic_keep_0.2":
            t = row["threshold"]
            cal = next(
                r
                for r in sweeps
                if r["mode"] == "raw"
                and r["group"] == "negative_calibration"
                and r["threshold"] == t
            )
            test = next(
                r
                for r in sweeps
                if r["mode"] == "raw"
                and r["group"] == "negative_test"
                and r["threshold"] == t
            )
            report += [
                f'| {t:.4f} | {row["correct_accepted"]} | {row["wrong_accepted"]} | {cal["negative_accepted"]} | {test["negative_accepted"]} |'
            ]
    report += [
        "",
        "## 完整可复核文件",
        "",
        "- `decision_matrix.csv`：上述所有条件，并分别细分中心、角落、随机位置；含互斥排名区间和接受样本中的准确率。",
        "- `score_quantiles.csv`：每个条件的最高分/真值分数分布，包括 min/P05/P25/P50/P75/P95/max。",
        "- `threshold_sweep.csv`：两个模式、所有条件、多个阈值下的完整计数矩阵。",
        "- `raw_predictions.jsonl` / `centered_predictions.jsonl`：逐查询预测和真值，可复核全部结果。",
        "",
    ]
    (OUT / "STATISTICS_MATRIX.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
