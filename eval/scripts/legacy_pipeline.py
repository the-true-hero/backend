"""Append the 0041 gallery and test independently transformed new sources."""

import argparse
import csv
import hashlib
import json
import os
import random
import tarfile
import time
from pathlib import Path

import numpy as np
import robustness as rb
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from torchvision import transforms

BASE = Path(__file__).resolve().parents[2]
EVAL_ROOT = Path(__file__).resolve().parents[1]
OUT = EVAL_ROOT / "results" / "unified"
SOURCE = Path("/mnt/e/Pixiv/danbooru2026-data-0041")
SEED = 20261116
EXTRA = [
    "watermark_corner",
    "watermark_center",
    "watermark_tiled",
    "brightness_contrast",
    "saturation50",
    "crop50_mirror_jpeg",
]
TF = transforms.Compose(
    [
        transforms.Resize(288),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def open_rgb(path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        return Image.alpha_composite(bg, im).convert("RGB")


def render(r):
    if r["condition"] not in EXTRA:
        return rb.render(dict(r, suite="supplemental"))
    im = open_rgb(r["path"])
    cond = r["condition"]
    if cond.startswith("watermark"):
        # Resolution-scaled repeated text, with an opaque label for center/corner.
        scale = max(1, round(min(im.size) / 300))
        label = Image.new("RGBA", (112, 24), (20, 20, 20, 160))
        ImageDraw.Draw(label).text(
            (5, 6), "@repost / example", fill=(255, 255, 255, 220)
        )
        label = label.resize((112 * scale, 24 * scale))
        layer = Image.new("RGBA", im.size)
        if cond == "watermark_tiled":
            for y in range(0, im.height, 80 * scale):
                for x in range(0, im.width, 160 * scale):
                    layer.alpha_composite(label, (x, y))
        else:
            x, y = (
                ((im.width - label.width) // 2, (im.height - label.height) // 2)
                if cond.endswith("center")
                else (
                    max(0, im.width - label.width - 5),
                    max(0, im.height - label.height - 5),
                )
            )
            layer.alpha_composite(label, (x, y))
        im = Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")
    elif cond == "brightness_contrast":
        im = ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.15)).enhance(
            0.85
        )
    elif cond == "saturation50":
        im = ImageEnhance.Color(im).enhance(0.5)
    else:
        im, _ = rb.crop(im, 0.5, random.Random(r["seed"]))
        im = rb.jpeg(rb.resize_long(ImageOps.mirror(im), 384), 45)
    return im, dict(condition=cond, final_size=im.size)


class Inputs(torch.utils.data.Dataset):
    def __init__(self, records, queries=False):
        self.records, self.queries = records, queries

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        try:
            im = (
                render(self.records[i])[0]
                if self.queries
                else open_rgb(self.records[i]["path"])
            )
            return i, TF(im), ""
        except Exception as e:
            return i, torch.empty(0), repr(e)


def embed(records, model, prefix, queries=False):
    target = OUT / (prefix + ".npy")
    if target.exists():
        a = np.load(target)
        assert len(a) == len(records)
        return a
    # Per-row checkpoint permits resuming interrupted extraction.
    checkpoint = OUT / (prefix + "_partial.npy")
    a = np.lib.format.open_memmap(
        checkpoint,
        mode="r+" if checkpoint.exists() else "w+",
        dtype="float32",
        shape=(len(records), 512),
    )
    donefile = OUT / (prefix + "_done.json")
    state = (
        json.loads(donefile.read_text())
        if donefile.exists()
        else dict(done=0, errors=[])
    )
    start = state["done"]
    tick = time.monotonic()
    loader = torch.utils.data.DataLoader(
        Inputs(records[start:], queries),
        batch_size=None,
        num_workers=4,
        pin_memory=True,
    )
    with torch.inference_mode():
        for j, tensor, error in loader:
            i = start + j
            if error:
                a[i] = np.nan
                state["errors"].append(
                    dict(index=i, path=records[i]["path"], error=error)
                )
            else:
                a[i] = model(tensor[None].cuda())[0].cpu().numpy()
            if (i + 1) % 250 == 0 or i + 1 == len(records):
                a.flush()
                state["done"] = i + 1
                donefile.write_text(json.dumps(state, indent=2))
                print(
                    prefix,
                    i + 1,
                    "/",
                    len(records),
                    "seconds",
                    round(time.monotonic() - tick, 1),
                    flush=True,
                )
    del a
    checkpoint.rename(target)
    return np.load(target)


def norm(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def main():
    global OUT
    parser = argparse.ArgumentParser(
        description="统一图库、统一抽样、统一处理、Top-K评估"
    )
    parser.add_argument(
        "--import-dir", action="append", default=[], help="额外图库目录，可重复指定"
    )
    parser.add_argument(
        "--sources", type=int, default=500, help="全图库均匀抽样数量；0表示全部"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
    model_path = (
        Path(os.environ["TRUEHERO_MODEL"])
        if "TRUEHERO_MODEL" in os.environ
        else BASE.parent / "embed" / "embed" / "sscd_disc_mixup.torchscript.pt"
    )
    model = torch.jit.load(str(model_path)).cuda().eval()
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    entries = []
    parts = []
    # Storage adapters only: every registered image is a gallery and query-source candidate.
    for r in csv.DictReader(open(rb.ROOT / "gallery_index.csv")):
        entries.append(
            dict(id=r["id"], path=str(rb.ROOT / "gallery" / (r["id"] + ".png")))
        )
    parts.append(norm(np.load(EVAL_ROOT / "results/baseline/gallery.npy")))
    for file in sorted((rb.ROOT / "scale/emb").glob("*.npz")):
        with np.load(file) as z:
            ok = z["ok"] & np.isfinite(z["emb"]).all(axis=1)
            parts.append(norm(z["emb"][ok].astype(np.float32)))
            entries.extend(
                dict(
                    id=file.stem + "/" + str(n),
                    archive=str(
                        rb.ROOT / "scale/shards" / ("data-" + file.stem + ".tar")
                    ),
                    member=str(n),
                )
                for n in z["names"][ok]
            )
    cached = EVAL_ROOT / "results" / "expanded_0041"
    import_dirs = [Path(p).resolve() for p in args.import_dir] or [SOURCE]
    errors = []
    for source in sorted(set(import_dirs)):
        token = hashlib.sha256(str(source).encode()).hexdigest()[:12]
        scanned = []
        for p in sorted(source.rglob("*")):
            if p.is_file() and p.suffix.lower() in {
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
                ".gif",
                ".bmp",
                ".tif",
                ".tiff",
            }:
                stat = p.stat()
                scanned.append(
                    dict(
                        id=(
                            (
                                "danbooru2026-data-0041/"
                                + p.relative_to(source).as_posix()
                            )
                            if source == SOURCE
                            else "import:" + str(p)
                        ),
                        path=str(p),
                        bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                    )
                )
        can_reuse = (
            source == SOURCE
            and (cached / "new_gallery.json").exists()
            and json.loads((cached / "new_gallery.json").read_text()) == scanned
        )
        if can_reuse:
            imported = json.loads((cached / "new_gallery.json").read_text())
            # Reuse the interrupted job's feature checkpoints, not its sampling/evaluation.
            oldout = OUT
            OUT = cached
            features = embed(imported, model, "new_gallery")
            OUT = oldout
        else:
            imported = scanned
            print("import", source, len(imported), flush=True)
            manifest = OUT / ("import_" + token + ".json")
            text = json.dumps(imported)
            if manifest.exists() and manifest.read_text() != text:
                raise RuntimeError("Import changed; use a fresh output directory")
            manifest.write_text(text)
            features = embed(imported, model, "import_" + token)
        valid = np.isfinite(features).all(axis=1) & (
            np.linalg.norm(features, axis=1) > 0
        )
        errors.extend(r for r, ok in zip(imported, valid) if not ok)
        entries.extend(r for r, ok in zip(imported, valid) if ok)
        parts.append(norm(features[valid]))
    gallery = np.concatenate(parts)
    assert len(entries) == len(gallery)
    gallery_mean = gallery.mean(axis=0)
    ids = [r["id"] for r in entries]
    assert len(ids) == len(set(ids))
    (OUT / "gallery.json").write_text(json.dumps(entries, indent=2))
    np.save(OUT / "gallery.npy", gallery)
    # Sampling is independent of image source, directory, and legacy role labels.
    selected = random.Random(args.seed).sample(
        range(len(entries)), min(args.sources or len(entries), len(entries))
    )
    conditions = rb.CONDITIONS + EXTRA
    fingerprint = hashlib.sha256(
        json.dumps(
            dict(ids=ids, selected=selected, conditions=conditions, model=model_hash)
        ).encode()
    ).hexdigest()
    lock = OUT / "run_fingerprint.txt"
    if lock.exists() and lock.read_text() != fingerprint:
        raise RuntimeError("Configuration changed; use a fresh --output")
    lock.write_text(fingerprint)
    sources = OUT / "sources"
    sources.mkdir(exist_ok=True)
    records = []
    source_errors = []
    archives = {}
    try:
        for j, index in enumerate(selected):
            r = entries[index]
            path = sources / f"{j:05d}.png"
            if not path.exists():
                try:
                    if "archive" in r:
                        archive = archives.get(r["archive"])
                        if archive is None:
                            archive = archives.setdefault(
                                r["archive"], tarfile.open(r["archive"])
                            )
                        with archive.extractfile(r["member"]) as f:
                            im = open_rgb(f)
                    else:
                        im = open_rgb(r["path"])
                    rb.resize_long(im, 1024).save(path)
                except Exception as e:
                    source_errors.append(dict(id=r["id"], error=repr(e)))
                    continue
            for k, condition in enumerate(conditions):
                seed = int.from_bytes(
                    hashlib.sha256(
                        (str(args.seed) + "/" + r["id"] + "/" + condition).encode()
                    ).digest()[:4],
                    "big",
                )
                records.append(
                    dict(
                        path=str(path),
                        gt=r["id"],
                        source=r["id"],
                        suite="unified",
                        condition=condition,
                        seed=seed,
                    )
                )
            if (j + 1) % 100 == 0:
                print("prepare sources", j + 1, len(selected), flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    (OUT / "queries.json").write_text(json.dumps(records, indent=2))
    print(
        "unified gallery",
        len(entries),
        "sources",
        len(records) // len(conditions),
        "queries",
        len(records),
        flush=True,
    )
    queries = norm(embed(records, model, "queries", True))
    assert np.isfinite(queries).all()
    del model
    torch.cuda.empty_cache()
    lookup = {r["id"]: i for i, r in enumerate(entries)}
    gt = np.array([lookup[r["gt"]] for r in records])
    predictions = []
    summary = []
    for mode in ["raw", "centered"]:
        mean = gallery_mean if mode == "centered" else np.zeros(512, dtype=np.float32)
        gpu = torch.from_numpy(norm(gallery - mean)).cuda()
        q = norm(queries - mean)
        with torch.inference_mode():
            for start in range(0, len(q), 64):
                scores = (
                    (torch.from_numpy(q[start : start + 64]).cuda() @ gpu.T)
                    .cpu()
                    .numpy()
                )
                for j, s in enumerate(scores):
                    i = start + j
                    r = records[i]
                    true = float(s[gt[i]])
                    rank = int(np.count_nonzero(s >= true))
                    top = np.argpartition(s, -20)[-20:]
                    top = top[np.argsort(s[top])[::-1]]
                    predictions.append(
                        dict(
                            index=i,
                            mode=mode,
                            condition=r["condition"],
                            gt=r["gt"],
                            path=r["path"],
                            rank=rank,
                            true_similarity=true,
                            top20=[ids[k] for k in top],
                        )
                    )
                if start % 2048 == 0:
                    print("rank", mode, start, len(q), flush=True)
        del gpu
        for condition in ["ALL"] + conditions:
            ps = [
                p
                for p in predictions
                if p["mode"] == mode
                and (condition == "ALL" or p["condition"] == condition)
            ]
            row = dict(mode=mode, condition=condition, n=len(ps))
            for k in [1, 3, 5, 10, 20, 50, 100]:
                hits = sum(p["rank"] <= k for p in ps)
                row["hits_at_" + str(k)] = hits
                row["recall_at_" + str(k)] = hits / len(ps)
            summary.append(row)
    with open(OUT / "predictions.jsonl", "w") as f:
        for p in predictions:
            f.write(json.dumps(p) + "\n")
    with open(OUT / "summary.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (OUT / "failures_top10.json").write_text(
        json.dumps([p for p in predictions if p["rank"] > 10], indent=2)
    )
    config = dict(
        seed=args.seed,
        model_sha256=model_hash,
        gallery=len(entries),
        sampled_sources=len(selected),
        evaluated_sources=len(records) // len(conditions),
        queries=len(records),
        conditions=conditions,
        imports=[str(p) for p in import_dirs],
        invalid_gallery=errors,
        source_errors=source_errors,
        fingerprint=fingerprint,
        sampling="Uniform sample without replacement across the entire registered gallery; legacy role labels ignored",
        preprocessing="RGB/white alpha composite, EXIF transpose, first frame; query canonical max edge 1024; model short edge 288 ImageNet normalization",
        reuse="Original 2841 float32 and 73918 normalized historical float16 embeddings reused; same model and resize, historical shard loader did not explicitly transpose EXIF",
        scoring="Exact float32 cosine; ties conservative; no rejection threshold; centered mean from the entire gallery",
    )
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    examples = OUT / "examples"
    examples.mkdir(exist_ok=True)
    for r in records[: len(conditions)]:
        im, trace = render(r)
        im.save(examples / (r["condition"] + ".jpg"), quality=90)
        (examples / (r["condition"] + ".json")).write_text(json.dumps(trace, indent=2))
    lines = [
        "# 统一图片处理检索测试",
        "",
        f'图库 {len(entries):,} 张；从全图库等概率无放回抽取 {config["evaluated_sources"]} 张，每张应用同样 {len(conditions)} 种处理，共 {len(records):,} 个查询。所有查询检索同一完整图库，无拒绝阈值。',
        "",
        "旧图库与新导入图使用相同抽样和评估规则，统计仅按处理方式分组。旧结果保留，但查询抽样已改变，不能将本轮与上一轮百分比直接归因于图库增长。",
        "",
        "| 模式 / 处理 | 数量 | Top1 | Top5 | Top10 | Top20 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| "
            + row["mode"]
            + " / "
            + row["condition"]
            + " | "
            + str(row["n"])
            + " | "
            + " | ".join(
                f'{row["hits_at_"+str(k)]}/{row["n"]} ({100*row["recall_at_"+str(k)]:.2f}%)'
                for k in [1, 5, 10, 20]
            )
            + " |"
        )
    lines += [
        "",
        "## 测试范围与限制",
        "",
        "crop50 保留原图约50%面积；share3 连续三次保留80%，累计约51.2%（像素取整略有差异）。截图为合成界面，水印为模拟覆盖。保留准确来源文件作为GT，同作品其他版本不计正确。来源按文件抽样，未做作品级去重，查询间存在相关性。无二次创作、透视拍屏或拼贴。",
        "",
        f"图库解码失败 {len(errors)} 张；抽中来源读取失败 {len(source_errors)} 张（详见 config.json，不静默补抽）。",
        "",
        "特征缓存复用同一SSCD模型；历史分片以FP16存储，历史EXIF处理与新读取存在差别。来源PNG统一最长边1024，再执行处理；图库向量按各原始输入提取。",
        "",
        "完整矩阵：summary.csv；逐条排名和候选：predictions.jsonl；Top10漏检：failures_top10.json；来源映射：gallery.json；可视处理示例：examples/。",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)


if __name__ == "__main__":
    main()
