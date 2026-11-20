"""Top-K robustness for normal repost processing. No confidence rejection."""

import collections
import csv
import hashlib
import io
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from scipy.fftpack import dct
from torchvision import transforms

BASE = Path(__file__).resolve().parents[2]
ROOT = Path("/mnt/e/PixivBench/legacy/initial")
OUT = Path(__file__).resolve().parents[1] / "results" / "robustness"
SEED = 20261115
CONDITIONS = [
    "crop50_center",
    "crop50_random",
    "rotate90",
    "rotate180",
    "rotate270",
    "rotate15",
    "rotate45",
    "mirror",
    "resize256",
    "grayscale",
    "screenshot65_light",
    "screenshot30_dark",
    "border30",
    "jpeg5rounds",
    "share3_keep51",
    "share3_keep51_rot90",
    "share3_keep51_screen30",
    "crop50_rot15_jpeg",
    "aspect_stretch15",
    "blur1_sharpen",
]


def csv_out(name, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def jpeg(im, quality):
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def resize_long(im, size):
    ratio = min(1.0, size / max(im.size))
    return im.resize(
        (max(1, round(im.width * ratio)), max(1, round(im.height * ratio))),
        Image.Resampling.LANCZOS,
    )


def crop(im, keep, rng, center=False):
    w, h = im.size
    cw, ch = round(w * math.sqrt(keep)), round(h * math.sqrt(keep))
    x, y = (
        ((w - cw) // 2, (h - ch) // 2)
        if center
        else (rng.randint(0, w - cw), rng.randint(0, h - ch))
    )
    return im.crop((x, y, x + cw, y + ch)), [x, y, x + cw, y + ch]


def screenshot(im, fraction, dark=False):
    # Synthetic UI screenshot: image remains intact, padded canvas occupies the rest.
    w = round(im.width * 1.12)
    h = max(im.height + 80, round(im.width * im.height / (w * fraction)))
    bg = (24, 24, 28) if dark else (245, 245, 245)
    canvas = Image.new("RGB", (w, h), bg)
    x, y = (w - im.width) // 2, (h - im.height) // 2
    canvas.paste(im, (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, w, 32), fill=(50, 50, 55) if dark else (220, 220, 225))
    draw.text((10, 10), "12:34    Image viewer", fill="white" if dark else "black")
    draw.text(
        (10, h - 25), "Share    Save    Comments", fill="white" if dark else "black"
    )
    return canvas, dict(
        canvas=[w, h],
        image_box=[x, y, x + im.width, y + im.height],
        image_area=im.width * im.height / (w * h),
    )


def render(record):
    with Image.open(ROOT / record["path"]) as image:
        im = ImageOps.exif_transpose(image).convert("RGB")
    if record["suite"] != "supplemental":
        return im, {"existing_params": record["params"]}
    rng = random.Random(record["seed"])
    cond = record["condition"]
    trace = []
    if cond.startswith("crop50"):
        im, box = crop(im, 0.5, rng, center=cond == "crop50_center")
        trace.append(dict(crop_keep=0.5, box=box))
    if cond.startswith("rotate"):
        angle = int(cond[6:])
        im = im.rotate(
            angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white"
        )
        trace.append(dict(rotation=angle, expand=True))
    if cond == "mirror":
        im = ImageOps.mirror(im)
    if cond == "resize256":
        im = resize_long(im, 256)
    if cond == "grayscale":
        im = ImageOps.grayscale(im).convert("RGB")
    if cond.startswith("screenshot"):
        im, info = screenshot(im, 0.65 if "65" in cond else 0.30, dark="dark" in cond)
        trace.append(info)
    if cond == "border30":
        im = ImageOps.expand(im, border=round(min(im.size) * 0.3), fill="white")
    if cond == "jpeg5rounds":
        for quality, edge in [(85, 1024), (70, 900), (50, 768), (65, 640), (45, 512)]:
            im = jpeg(resize_long(im, edge), quality)
            trace.append(dict(jpeg=quality, max_edge=edge))
    if cond.startswith("share3"):
        for quality, edge in [(80, 768), (60, 512), (45, 384)]:
            im, box = crop(im, 0.8, rng)
            im = ImageEnhance.Contrast(
                ImageEnhance.Brightness(im).enhance(1.04)
            ).enhance(0.97)
            im = jpeg(resize_long(im, edge), quality)
            trace.append(dict(crop_keep=0.8, box=box, jpeg=quality, max_edge=edge))
        draw = ImageDraw.Draw(im)
        draw.text(
            (5, im.height - 14),
            "@repost",
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
        if cond.endswith("rot90"):
            im = im.transpose(Image.Transpose.ROTATE_90)
        if cond.endswith("screen30"):
            im, info = screenshot(im, 0.3, dark=True)
            trace.append(info)
    if cond == "crop50_rot15_jpeg":
        im = jpeg(
            resize_long(
                im.rotate(
                    15,
                    resample=Image.Resampling.BICUBIC,
                    expand=True,
                    fillcolor="white",
                ),
                384,
            ),
            45,
        )
        trace.append(dict(rotation=15, max_edge=384, jpeg=45))
    if cond == "aspect_stretch15":
        im = im.resize((round(im.width * 1.15), im.height), Image.Resampling.BICUBIC)
    if cond == "blur1_sharpen":
        im = im.filter(ImageFilter.GaussianBlur(1)).filter(
            ImageFilter.UnsharpMask(radius=2, percent=120)
        )
    return im, dict(steps=trace, final_size=im.size)


def phash(im):
    px = np.asarray(
        im.convert("L").resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float64
    )
    coefficients = dct(dct(px, axis=0), axis=1)[:16, :16]
    return np.packbits((coefficients > np.median(coefficients)).ravel())


class Dataset(torch.utils.data.Dataset):
    def __init__(self, records):
        self.records = records
        self.tf = transforms.Compose(
            [
                transforms.Resize(288),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        im, _ = render(self.records[i])
        return self.tf(im), phash(im)


def select():
    rows = list(csv.DictReader(open(ROOT / "manifest.csv")))
    chosen = set(
        json.loads(
            (
                Path(__file__).resolve().parents[1] / "results/baseline/config.json"
            ).read_text()
        )["selected_sources"]
    )
    eligible = [
        r
        for r in rows
        if r["gt_id"]
        and r["tier"] in ["core", "extended", "order_test"]
        and r["lvl_C"] != "3"
        and (r["lvl_L"] != "3" or json.loads(r["params"]).get("L") == "gray")
    ]
    selected = [r for r in eligible if r["n_ops"] == "1" or r["tier"] == "order_test"]
    pools = collections.defaultdict(list)
    for r in eligible:
        if r["src_id"] in chosen and int(r["n_ops"]) >= 2 and r["tier"] != "order_test":
            pools[r["src_id"], r["n_ops"]].append(r)
    rng = random.Random(SEED)
    for key, pool in sorted(pools.items()):
        selected += rng.sample(
            sorted(pool, key=lambda r: r["query"]), min(3, len(pool))
        )
    records = []
    for r in selected:
        suite = (
            "existing_single"
            if r["n_ops"] == "1"
            else ("existing_order" if r["tier"] == "order_test" else "existing_combo")
        )
        cond = (
            r["ops"] + r["lvl_" + r["ops"]]
            if suite == "existing_single"
            else "ops" + r["n_ops"]
        )
        records.append(
            dict(
                path=r["query"],
                gt=r["gt_id"],
                source=r["src_id"],
                suite=suite,
                condition=cond,
                params=json.loads(r["params"]),
                n_ops=int(r["n_ops"]),
                lvl_C=int(r["lvl_C"]),
                lvl_G=int(r["lvl_G"]),
                lvl_Q=int(r["lvl_Q"]),
                lvl_L=int(r["lvl_L"]),
            )
        )
    for gid in sorted(chosen):
        for condition in CONDITIONS:
            records.append(
                dict(
                    path="gallery/" + gid + ".png",
                    gt=gid,
                    source=gid,
                    suite="supplemental",
                    condition=condition,
                    params={},
                    seed=rng.getrandbits(32),
                )
            )
    return records


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
    records = select()
    (OUT / "queries.json").write_text(json.dumps(records, ensure_ascii=False))
    print(
        "queries",
        len(records),
        dict(collections.Counter(r["suite"] for r in records)),
        flush=True,
    )
    gallery_rows = list(csv.DictReader(open(ROOT / "gallery_index.csv")))
    gids = [r["id"] for r in gallery_rows]
    G = np.load(Path(__file__).resolve().parents[1] / "results/baseline/gallery.npy")
    config = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results/baseline/config.json"
        ).read_text()
    )
    model_path = (
        Path(os.environ["TRUEHERO_MODEL"])
        if "TRUEHERO_MODEL" in os.environ
        else BASE.parent / "embed" / "embed" / "sscd_disc_mixup.torchscript.pt"
    )
    assert config["gallery_n"] == len(G) == len(gids)
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == config["model_sha256"]
    model = torch.jit.load(str(model_path)).cuda().eval()
    if (OUT / "queries.npy").exists():
        Q = np.load(OUT / "queries.npy")
        H = np.load(OUT / "query_phash.npy")
        assert len(Q) == len(records)
        feature_seconds = None
    else:
        loader = torch.utils.data.DataLoader(
            Dataset(records), batch_size=None, num_workers=4, pin_memory=True
        )
        features = []
        hashes = []
        started = time.monotonic()
        with torch.inference_mode():
            for i, (tensor, h) in enumerate(loader):
                features.append(model(tensor[None].cuda())[0].cpu().numpy())
                hashes.append(h.numpy())
                if (i + 1) % 500 == 0:
                    print(
                        "embed",
                        i + 1,
                        len(records),
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
        Q = np.stack(features)
        H = np.stack(hashes)
        feature_seconds = time.monotonic() - started
        np.save(OUT / "queries.npy", Q)
        np.save(OUT / "query_phash.npy", H)
    Hgallery = []
    for gid in gids:
        with Image.open(ROOT / "gallery" / f"{gid}.png") as im:
            Hgallery.append(phash(im.convert("RGB")))
    Hgallery = np.stack(Hgallery)
    np.save(OUT / "gallery_phash.npy", Hgallery)
    # Reuse prior same-model, same-short-edge embeddings; keep every valid distractor,
    # including possible duplicates. No similarity-based removal that could favor recall.
    extended = []
    extra_ids = []
    files = sorted((ROOT / "scale/emb").glob("*.npz"))
    for file in files:
        z = np.load(file)
        ok = z["ok"] & np.isfinite(z["emb"]).all(axis=1)
        extended.append(z["emb"][ok].astype(np.float32))
        extra_ids.extend(file.stem + "/" + str(n) for n in z["names"][ok])
    E = np.concatenate(extended)
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    ids = gids + extra_ids
    gt = np.array([gids.index(r["gt"]) for r in records])
    allG = np.concatenate([G, E])
    np.save(OUT / "gallery_ids.npy", np.array(ids))
    settings = dict(
        seed=SEED,
        model_sha256=config["model_sha256"],
        queries=len(records),
        base_gallery=len(G),
        extended_gallery=len(allG),
        extra_embeddings=len(E),
        extra_origin="Previously generated SSCD embeddings of Danbooru2023 shards in PixivBench/scale/emb",
        extra_preprocessing="Prior script: same model and short-edge288; alpha composited on white; stored FP16",
        extra_duplicate_policy="All valid embeddings retained, no similarity-based removal",
        normal_processing_filter="C level <=2; L level<=2 or grayscale; excludes inversion/tint/noise",
        crop_note="Existing C levels nominally keep .8/.55 of the image at crop step; rotation-before-crop may alter true original overlap. Supplemental crop50 is from original, share3 keeps .8^3=.512 before rounding.",
        feature_seconds=feature_seconds,
        feature_ms=1000 * feature_seconds / len(records) if feature_seconds else None,
        retrieval="No acceptance threshold; exact float32 cosine; conservative handling of ties",
        historical_features_reused=True,
    )
    (OUT / "config.json").write_text(json.dumps(settings, indent=2))
    print("galleries", len(G), len(allG), flush=True)
    summaries = []
    predictions = []
    popcount = np.array(
        [
            i.bit_count() if hasattr(i, "bit_count") else bin(i).count("1")
            for i in range(256)
        ],
        dtype=np.uint8,
    )
    mean = G.mean(axis=0)
    for mode in ["raw", "centered"]:
        gallery = allG.copy()
        queries = Q.copy()
        if mode == "centered":
            gallery -= mean
            queries -= mean
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        gpu = torch.from_numpy(gallery).cuda()
        started = time.monotonic()
        ranking_seconds = 0.0
        for start in range(0, len(records), 64):
            block = queries[start : start + 64]
            torch.cuda.synchronize()
            tick = time.monotonic()
            scores = (torch.from_numpy(block).cuda() @ gpu.T).cpu().numpy()
            ranking_seconds += time.monotonic() - tick
            for j, s in enumerate(scores):
                i = start + j
                r = records[i]
                true = float(s[gt[i]])
                base_rank = int(np.count_nonzero(s[: len(G)] >= true))
                full_rank = int(np.count_nonzero(s >= true))
                top = np.argpartition(s, -20)[-20:]
                top = top[np.argsort(s[top])[::-1]]
                hdist = popcount[np.bitwise_xor(H[i], Hgallery)].sum(axis=1)
                hash_rank = int(np.count_nonzero(hdist <= hdist[gt[i]]))
                shortlist = np.argpartition(hdist, 99)[:100]
                coarse_rank = (
                    int(np.count_nonzero(s[shortlist] >= true))
                    if gt[i] in shortlist
                    else None
                )
                predictions.append(
                    dict(
                        index=i,
                        mode=mode,
                        suite=r["suite"],
                        condition=r["condition"],
                        gt=r["gt"],
                        path=r["path"],
                        base_rank=base_rank,
                        extended_rank=full_rank,
                        top20=[ids[k] for k in top],
                        true_similarity=true,
                        phash_rank=hash_rank,
                        phash100_rerank=coarse_rank,
                    )
                )
        settings[mode + "_retrieval_seconds"] = ranking_seconds
        print(
            "retrieval",
            mode,
            "wall",
            round(time.monotonic() - started, 1),
            "matrix_seconds",
            round(ranking_seconds, 2),
            flush=True,
        )
        del gpu
        bygroup = collections.defaultdict(list)
        for p in predictions:
            if p["mode"] != mode:
                continue
            bygroup[(p["suite"], p["condition"])].append(p)
            bygroup[(p["suite"], "ALL")].append(p)
        for (suite, condition), ps in bygroup.items():
            for scope in ["base", "extended"]:
                row = dict(
                    mode=mode,
                    suite=suite,
                    condition=condition,
                    gallery=scope,
                    n=len(ps),
                )
                for k in [1, 3, 5, 10, 20, 50, 100]:
                    row["recall_at_" + str(k)] = float(
                        np.mean([p[scope + "_rank"] <= k for p in ps])
                    )
                    row["hits_at_" + str(k)] = sum(p[scope + "_rank"] <= k for p in ps)
                summaries.append(row)
    csv_out("summary.csv", summaries)
    with open(OUT / "predictions.jsonl", "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    settings["phash_filter"] = {}
    raw = [p for p in predictions if p["mode"] == "raw"]
    for suite in sorted({p["suite"] for p in raw}):
        ps = [p for p in raw if p["suite"] == suite]
        settings["phash_filter"][suite] = dict(
            n=len(ps),
            coarse100_recall=float(np.mean([p["phash_rank"] <= 100 for p in ps])),
            coarse500_recall=float(np.mean([p["phash_rank"] <= 500 for p in ps])),
            coarse100_then_sscd_top10=float(
                np.mean(
                    [
                        p["phash100_rerank"] is not None and p["phash100_rerank"] <= 10
                        for p in ps
                    ]
                )
            ),
        )
    (OUT / "config.json").write_text(json.dumps(settings, indent=2))
    # Save concrete supplemented samples and exact traces for visual audit.
    samples = OUT / "examples"
    samples.mkdir(exist_ok=True)
    first = next(r["source"] for r in records if r["suite"] == "supplemental")
    for r in records:
        if r["suite"] == "supplemental" and r["source"] == first:
            im, trace = render(r)
            im.save(samples / (r["condition"] + ".png"))
            (samples / (r["condition"] + ".json")).write_text(
                json.dumps(trace, indent=2)
            )
    print(json.dumps(settings, indent=2), flush=True)


if __name__ == "__main__":
    main()
