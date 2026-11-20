"""SSCD crop retrieval benchmark. Source images are read only."""

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Images(torch.utils.data.Dataset):
    def __init__(self, records, root):
        self.records, self.root = records, root
        self.tf = transforms.Compose(
            [
                transforms.Resize(288),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(self.root / r["path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if r.get("box"):
                im = im.crop(r["box"])
            return self.tf(im)


@torch.inference_mode()
def embed(model, records, root, device, workers, label):
    loader = torch.utils.data.DataLoader(
        Images(records, root),
        batch_size=None,
        num_workers=workers,
        pin_memory=device == "cuda",
    )
    values = []
    started = time.monotonic()
    for i, tensor in enumerate(loader):
        feature = model(tensor.unsqueeze(0).to(device))
        values.append(torch.nn.functional.normalize(feature, dim=1)[0].cpu().numpy())
        if (i + 1) % 250 == 0 or i + 1 == len(records):
            print(
                f"{label}: {i+1}/{len(records)}, {time.monotonic()-started:.1f}s",
                flush=True,
            )
    return np.stack(values), time.monotonic() - started


def make_queries(root, gallery, source_count, seed):
    manifest = list(csv.DictReader(open(root / "manifest.csv")))
    originals = {r["id"]: r for r in gallery}
    records = []
    # Evaluate every existing pure-crop positive, across all 500 source images.
    for r in manifest:
        if r["gt_id"] and r["ops"] == "C":
            if r["gt_id"] not in originals:
                raise ValueError("Unknown source image: " + r["gt_id"])
            with Image.open(root / "gallery" / (r["gt_id"] + ".png")) as im:
                area = im.width * im.height
            records.append(
                dict(
                    path=r["query"],
                    gt=r["gt_id"],
                    source=r["src_id"],
                    group="existing_C" + r["lvl_C"],
                    crop_kind="existing",
                    nominal_keep={"1": 0.8, "2": 0.55, "3": 0.3}[r["lvl_C"]],
                    actual_keep=int(r["w"]) * int(r["h"]) / area,
                    box=None,
                )
            )
    sources = sorted(r["id"] for r in gallery if r["is_query_source"] == "1")
    rng = random.Random(seed)
    selected = sorted(rng.sample(sources, min(source_count, len(sources))))
    # Same selected sources at every severity; preserve aspect ratio and original pixels.
    for gid in selected:
        path = "gallery/" + gid + ".png"
        with Image.open(root / path) as im:
            w, h = im.size
        for keep in [1.0, 0.8, 0.55, 0.3, 0.2, 0.1, 0.05, 0.02]:
            cw, ch = max(1, round(w * math.sqrt(keep))), max(
                1, round(h * math.sqrt(keep))
            )
            kinds = ["identity"] if keep == 1 else ["center", "corner", "random"]
            for kind in kinds:
                if kind == "center":
                    x, y = (w - cw) // 2, (h - ch) // 2
                elif kind == "corner":
                    x, y = rng.choice(
                        [(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)]
                    )
                else:
                    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
                records.append(
                    dict(
                        path=path,
                        gt=gid,
                        source=gid,
                        group=f"synthetic_keep_{keep:g}",
                        crop_kind=kind,
                        nominal_keep=keep,
                        actual_keep=cw * ch / (w * h),
                        box=[x, y, x + cw, y + ch],
                    )
                )
    # All transformed queries of one negative source stay in the same partition.
    negatives = [r for r in manifest if not r["gt_id"]]
    neg_sources = sorted({r["src_id"] for r in negatives})
    rng = random.Random(seed + 1)
    rng.shuffle(neg_sources)
    calibration = set(neg_sources[: len(neg_sources) // 2])
    for r in negatives:
        # A previous benchmark audit flagged this source as having a gallery variant.
        if r["src_id"] == "n02853":
            continue
        records.append(
            dict(
                path=r["query"],
                gt="",
                source=r["src_id"],
                group=(
                    "negative_calibration"
                    if r["src_id"] in calibration
                    else "negative_test"
                ),
                crop_kind="existing",
                nominal_keep="",
                actual_keep="",
                box=None,
            )
        )
    return records, selected


def evaluate(gallery_features, query_features, gids, records, output, mode):
    G, Q = gallery_features.copy(), query_features.copy()
    if mode == "centered":
        mean = G.mean(axis=0)
        G -= mean
        Q -= mean
        G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
        Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    lookup = {g: i for i, g in enumerate(gids)}
    predictions = []
    for start in range(0, len(Q), 128):
        scores = Q[start : start + 128] @ G.T
        for r, s in zip(records[start : start + 128], scores):
            best = int(np.argmax(s))
            gt_index = lookup.get(r["gt"])
            true_score = float(s[gt_index]) if gt_index is not None else None
            # Conservative ties: every equal-scoring impostor ranks ahead of the true image.
            rank = (
                int(np.count_nonzero(s >= s[gt_index]))
                if gt_index is not None
                else None
            )
            predictions.append(
                dict(
                    **r,
                    top1=gids[best],
                    top_score=float(s[best]),
                    gt_score=true_score,
                    rank=rank,
                    top5=[gids[int(i)] for i in np.argsort(s)[-5:][::-1]],
                )
            )
    cal = np.array(
        [r["top_score"] for r in predictions if r["group"] == "negative_calibration"]
    )
    # Strict '>' acceptance keeps empirical calibration FPR <= 1%.
    threshold = float(np.sort(cal)[math.ceil(0.99 * len(cal)) - 1])
    negtest = [r for r in predictions if r["group"] == "negative_test"]
    groups = collections.defaultdict(list)
    for r in predictions:
        if r["gt"]:
            groups[r["group"]].append(r)
    rows = []
    for group, members in groups.items():
        for kind in ["all"] + sorted({r["crop_kind"] for r in members}):
            subset = (
                members
                if kind == "all"
                else [r for r in members if r["crop_kind"] == kind]
            )
            rows.append(
                dict(
                    mode=mode,
                    group=group,
                    crop_kind=kind,
                    n=len(subset),
                    nominal_keep=subset[0]["nominal_keep"],
                    actual_keep_mean=float(np.mean([r["actual_keep"] for r in subset])),
                    recall_at_1=float(np.mean([r["rank"] == 1 for r in subset])),
                    recall_at_10=float(np.mean([r["rank"] <= 10 for r in subset])),
                    recall_at_50=float(np.mean([r["rank"] <= 50 for r in subset])),
                    correct_accepted_rate=float(
                        np.mean(
                            [
                                r["rank"] == 1 and r["top_score"] > threshold
                                for r in subset
                            ]
                        )
                    ),
                    median_true_similarity=float(
                        np.median([r["gt_score"] for r in subset])
                    ),
                    threshold=threshold,
                )
            )
    write_csv(output / f"{mode}_summary.csv", rows)
    with open(output / f"{mode}_predictions.jsonl", "w") as f:
        for r in predictions:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dict(
        threshold=threshold,
        calibration_n=len(cal),
        calibration_fpr=float(np.mean(cal > threshold)),
        test_n=len(negtest),
        test_false_positives=sum(r["top_score"] > threshold for r in negtest),
        test_fpr=float(np.mean([r["top_score"] > threshold for r in negtest])),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/e/PixivBench"))
    parser.add_argument(
        "--output", type=Path, default=EVAL_ROOT / "results" / "baseline"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=(
            Path(os.environ["TRUEHERO_MODEL"])
            if "TRUEHERO_MODEL" in os.environ
            else PROJECT_ROOT.parent
            / "embed"
            / "embed"
            / "sscd_disc_mixup.torchscript.pt"
        ),
    )
    parser.add_argument("--sources", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gallery = list(csv.DictReader(open(args.root / "gallery_index.csv")))
    gids = [r["id"] for r in gallery]
    records, selected = make_queries(args.root, gallery, args.sources, args.seed)
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    config = dict(
        model=str(args.model),
        model_sha256=digest,
        root=str(args.root),
        seed=args.seed,
        selected_sources=selected,
        gallery_n=len(gids),
        query_n=len(records),
        preprocessing="EXIF transpose; RGB; PIL bilinear Resize(short_edge=288); ImageNet normalization; no center crop",
        device=device,
        torch=torch.__version__,
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        excluded_negative_source="n02853 (flagged by existing benchmark audit; not independently relabeled)",
        protocol="Exact source ID; no fine tuning; gallery-only mean for centered variant; negatives split by source",
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    (args.output / "queries.json").write_text(json.dumps(records, ensure_ascii=False))
    print(json.dumps(config), flush=True)
    model = torch.jit.load(str(args.model), map_location=device).eval()
    g_records = [dict(path="gallery/" + g + ".png") for g in gids]
    G, gt = embed(model, g_records, args.root, device, args.workers, "gallery")
    np.save(args.output / "gallery.npy", G)
    Q, qt = embed(model, records, args.root, device, args.workers, "queries")
    np.save(args.output / "queries.npy", Q)
    metrics = {
        mode: evaluate(G, Q, gids, records, args.output, mode)
        for mode in ["raw", "centered"]
    }
    metrics["timing"] = dict(
        gallery_seconds=gt, query_seconds=qt, query_ms=1000 * qt / len(records)
    )
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
