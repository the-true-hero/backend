"""Measure warm single-query exact retrieval, including GPU transfer and Top-K."""

import json
import time
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results" / "robustness"


def main():
    torch.set_num_threads(4)
    arrays = [
        np.load(Path(__file__).resolve().parents[1] / "results/baseline/gallery.npy")
    ]
    for f in sorted(Path("/mnt/e/PixivBench/scale/emb").glob("*.npz")):
        z = np.load(f)
        ok = z["ok"] & np.isfinite(z["emb"]).all(axis=1)
        arrays.append(z["emb"][ok].astype(np.float32))
    gallery = np.concatenate(arrays)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    G = torch.from_numpy(gallery).cuda()
    queries = np.load(OUT / "queries.npy")
    elapsed = []
    for i in range(120):
        q = queries[i % len(queries)]
        q = q / np.linalg.norm(q)
        torch.cuda.synchronize()
        start = time.perf_counter()
        scores = G @ torch.from_numpy(q).cuda()
        values, ids = torch.topk(scores, 20)
        values.cpu().numpy()
        ids.cpu().numpy()
        torch.cuda.synchronize()
        if i >= 20:
            elapsed.append((time.perf_counter() - start) * 1000)
    result = dict(
        gallery_n=len(gallery),
        dtype="float32",
        topk=20,
        warmup=20,
        measured_queries=100,
        median_ms=float(np.median(elapsed)),
        p95_ms=float(np.quantile(elapsed, 0.95)),
        mean_ms=float(np.mean(elapsed)),
        gpu=torch.cuda.get_device_name(0),
        includes="single query H2D, exact full gallery cosine, Top20, scores/indices D2H, synchronization",
        excludes="query image decoding and SSCD model inference; gallery load/startup; service overhead",
    )
    (OUT / "retrieval_cost.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
