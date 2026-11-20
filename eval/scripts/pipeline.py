"""Scan originals, generate a uniform benchmark, extract and rank."""

import argparse
import collections
import csv
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
EVAL_SCRIPTS = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
if str(EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS))
from eval.scripts.catalog import read_image, scan

VERSION = "originals-v1-26-conditions"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def prefetch(function, records, workers=4):
    """Bounded, ordered CPU preparation; model inference remains on one thread."""
    iterator = iter(records)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = collections.deque(
            pool.submit(function, r) for r in islice(iterator, 2 * workers)
        )
        while pending:
            result = pending.popleft().result()
            record = next(iterator, None)
            if record is not None:
                pending.append(pool.submit(function, record))
            yield result


def main(argv=None):
    started = time.perf_counter()
    timings = {}
    parser = argparse.ArgumentParser(
        description="从 originals 自动构建统一图片匹配测试"
    )
    parser.add_argument("--bench", type=Path, default=Path("/mnt/e/PixivBench"))
    parser.add_argument(
        "--sources", type=int, default=500, help="全图库均匀抽样数量，0为全部"
    )
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument(
        "--prepare-only", action="store_true", help="仅扫描原图并建立内容清单"
    )
    parser.add_argument(
        "--gallery-limit", type=int, default=0, help="仅用于小规模流程验证"
    )
    parser.add_argument(
        "--source-catalog", type=Path, help="固定来源候选清单，用于扩库前后使用相同查询"
    )
    args = parser.parse_args(argv)
    if args.sources < 0 or args.gallery_limit < 0:
        parser.error("sources/gallery-limit must be nonnegative")
    root = args.bench.resolve()
    for folder in ["originals", "generated", "cache", "runs", "legacy"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    phase = time.perf_counter()
    catalog = scan(root)
    timings["catalog_scan_seconds"] = time.perf_counter() - phase
    print(
        "catalog",
        json.dumps({k: v for k, v in catalog.items() if k != "items"}),
        flush=True,
    )
    if catalog["errors"]:
        raise RuntimeError("Scan failed; inspect cache/catalog.json")
    if args.prepare_only:
        return
    import numpy as np
    import processing as ops
    import torch

    items = (
        catalog["items"][: args.gallery_limit]
        if args.gallery_limit
        else catalog["items"]
    )
    if not items:
        raise RuntimeError("No originals found")
    model_path = (
        Path(os.environ["TRUEHERO_MODEL"])
        if "TRUEHERO_MODEL" in os.environ
        else BASE.parent / "embed" / "embed" / "sscd_disc_mixup.torchscript.pt"
    )
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    code_files = ["pipeline.py", "catalog.py", "processing.py"]

    def source_file(name):
        if name == "pipeline.py":
            return Path(__file__).resolve()
        if name in {"processing.py", "catalog.py"}:
            return EVAL_SCRIPTS / name
        return BASE / name

    code_sha = {
        f: hashlib.sha256(source_file(f).read_bytes()).hexdigest() for f in code_files
    }
    source_ids = None
    if args.source_catalog:
        source_ids = sorted(
            r["id"] for r in json.loads(args.source_catalog.read_text())["items"]
        )
    tf_version = "exif-white-firstframe-short288-imagenet-v1"
    fingerprint = hashlib.sha256(
        json.dumps(
            dict(
                ids=[r["id"] for r in items],
                source_ids=source_ids,
                seed=args.seed,
                sources=args.sources,
                version=VERSION,
                code=code_sha,
                model=model_sha,
            )
        ).encode()
    ).hexdigest()[:20]
    generated = None
    run = root / "runs" / fingerprint
    run.mkdir(parents=True, exist_ok=True)
    config = dict(
        schema=1,
        version=VERSION,
        seed=args.seed,
        model_sha256=model_sha,
        code_sha256=code_sha,
        preprocessing=tf_version,
        gallery_candidates=len(items),
        gallery_limit=args.gallery_limit,
        requested_sources=args.sources,
        catalog_images=catalog["images"],
        exact_duplicates=catalog["exact_duplicates"],
        generated=None,
        run=str(run),
        sampling="Uniform without replacement from all decodable byte-unique originals; all sources receive identical conditions",
        scoring="Exact float32 cosine; conservative ties; exact content-ID ground truth; no rejection threshold",
        crop_note="Direct crop retains about 50% original area; share3 retains .8^3 before integer rounding. Synthetic screenshots and watermarks; no derivative artwork.",
    )
    if source_ids is not None:
        config["sampling"] = (
            "Uniform without replacement from decodable originals in fixed source catalog; identical queries across gallery sizes"
        )
        config["source_catalog"] = str(args.source_catalog.resolve())
    if (run / "complete.json").exists():
        print("Already complete:", run, flush=True)
        return run
    save(run / "config.json", config)

    def write_timing(phase_name, elapsed, **extra):
        timings[phase_name] = elapsed
        payload = dict(
            schema=1,
            run=str(run),
            generated=str(generated),
            gallery_candidates=len(items),
            requested_sources=args.sources,
            conditions_per_source=26,
            updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            phases=dict(timings),
            **extra,
        )
        save(run / "performance.json", payload)

    for f in code_files:
        source = source_file(f)
        dest = run / "scripts" / f
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(source, dest)
    torch.set_num_threads(4)
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
    model = torch.jit.load(str(model_path)).cuda().eval()
    db = sqlite3.connect(str(root / "cache/features.sqlite3"))
    db.execute(
        "CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, embedding BLOB, error TEXT)"
    )
    gallery_started = time.perf_counter()
    good = []
    features = []
    errors = []
    new_count = 0
    cache_count = 0
    prefix = model_sha + "/" + tf_version + "/"
    cached = {
        key[len(prefix) :]: blob
        for key, blob in db.execute(
            "SELECT key,embedding FROM features WHERE key LIKE ? AND embedding IS NOT NULL",
            (prefix + "%",),
        )
    }

    def prepare(r):
        if r["id"] in cached:
            return r, None, None
        try:
            return r, ops.TF(read_image(root, r)), None
        except Exception as exc:
            return r, None, repr(exc)

    with torch.inference_mode():
        for i, (r, tensor, error) in enumerate(prefetch(prepare, items)):
            key = prefix + r["id"]
            if error:
                errors.append(
                    dict(
                        id=r["id"], locators=r["locators"], error=error, stage="decode"
                    )
                )
                db.execute(
                    "INSERT OR REPLACE INTO features VALUES (?,NULL,?)", (key, error)
                )
                continue
            if r["id"] in cached:
                vector = np.frombuffer(cached[r["id"]], dtype=np.float32).copy()
                cache_count += 1
            else:
                vector = model(tensor[None].cuda())[0].cpu().numpy()
                if not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
                    raise ValueError("Invalid embedding: " + r["id"])
                db.execute(
                    "INSERT OR REPLACE INTO features VALUES (?,?,NULL)",
                    (key, vector.astype(np.float32).tobytes()),
                )
                new_count += 1
            good.append(r)
            features.append(vector)
            if (i + 1) % 250 == 0:
                db.commit()
                print(
                    "gallery",
                    i + 1,
                    len(items),
                    "new",
                    new_count,
                    "failed",
                    len(errors),
                    flush=True,
                )
    db.commit()
    db.close()
    cached.clear()
    write_timing(
        "gallery_embedding_seconds",
        time.perf_counter() - gallery_started,
        gallery_cached=cache_count,
        gallery_new=new_count,
        gallery_decode_errors=len(errors),
        gallery_images_per_second=len(items)
        / max(time.perf_counter() - gallery_started, 1e-9),
    )
    if not good:
        raise RuntimeError("No decodable originals")
    gallery = np.stack(features)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    np.save(run / "gallery.npy", gallery)
    save(run / "gallery.json", good)
    save(run / "gallery_errors.json", errors)
    ids = [r["id"] for r in good]
    allowed = set(source_ids) if source_ids is not None else None
    pool = [i for i, r in enumerate(good) if allowed is None or r["id"] in allowed]
    if not pool:
        raise RuntimeError("No decodable originals in source catalog")
    selected = random.Random(args.seed).sample(
        pool, min(args.sources or len(pool), len(pool))
    )
    query_fingerprint = hashlib.sha256(
        json.dumps(
            dict(
                ids=[good[i]["id"] for i in selected],
                seed=args.seed,
                version=VERSION,
                code=code_sha,
                model=model_sha,
                preprocessing=tf_version,
            )
        ).encode()
    ).hexdigest()[:20]
    generated = root / "generated" / query_fingerprint
    generated.mkdir(parents=True, exist_ok=True)
    config.update(generated=str(generated), query_fingerprint=query_fingerprint)
    save(run / "config.json", config)
    conditions = ops.CONDITIONS + ops.EXTRA
    generation_started = time.perf_counter()
    records = []
    sources = generated / "sources"
    sources.mkdir(exist_ok=True)
    queries_dir = generated / "queries"
    queries_dir.mkdir(exist_ok=True)
    traces = []

    def generate(index):
        local_records = []
        local_traces = []
        r = good[index]
        source = sources / (r["id"] + ".png")
        if not source.exists():
            ops.resize_long(read_image(root, r), 1024).save(source)
        for cond in conditions:
            seed = int.from_bytes(
                hashlib.sha256(
                    (str(args.seed) + "/" + r["id"] + "/" + cond).encode()
                ).digest()[:4],
                "big",
            )
            record = dict(
                path=str(source),
                gt=r["id"],
                source=r["id"],
                suite="unified",
                condition=cond,
                seed=seed,
            )
            target = queries_dir / r["id"] / (cond + ".png")
            tracefile = target.with_suffix(".json")
            if not target.exists() or not tracefile.exists():
                target.parent.mkdir(exist_ok=True)
                im, trace = ops.render(record)
                im.save(target)
                save(tracefile, trace)
            else:
                trace = json.loads(tracefile.read_text(encoding="utf-8"))
            local_records.append(
                dict(record, path=str(target), source_path=str(source))
            )
            local_traces.append(dict(gt=r["id"], condition=cond, trace=trace))
        return local_records, local_traces

    for j, (local_records, local_traces) in enumerate(prefetch(generate, selected)):
        records.extend(local_records)
        traces.extend(local_traces)
        if (j + 1) % 50 == 0:
            print("generate", j + 1, len(selected), flush=True)
    save(generated / "queries.json", records)
    save(generated / "traces.json", traces)
    write_timing(
        "query_generation_seconds",
        time.perf_counter() - generation_started,
        queries=len(records),
        generated_images_per_second=len(records)
        / max(time.perf_counter() - generation_started, 1e-9),
    )
    query_file = generated / "features.npy"
    if query_file.exists():
        q = np.load(query_file)
    else:
        partial = generated / "features_partial.npy"
        statefile = generated / "feature_state.json"
        exists = partial.exists()
        q = np.lib.format.open_memmap(
            partial,
            mode="r+" if exists else "w+",
            dtype=np.float32,
            shape=(len(records), 512),
        )
        start = (
            json.loads(statefile.read_text())["done"]
            if exists and statefile.exists()
            else 0
        )
        query_embedding_started = time.perf_counter()

        def prepare_query(r):
            return ops.TF(ops.open_rgb(r["path"]))

        with torch.inference_mode():
            for i, tensor in enumerate(prefetch(prepare_query, records[start:]), start):
                q[i] = model(tensor[None].cuda())[0].cpu().numpy()
                if (i + 1) % 250 == 0 or i + 1 == len(records):
                    q.flush()
                    save(statefile, dict(done=i + 1))
                    print("queries", i + 1, len(records), flush=True)
        del q
        partial.replace(query_file)
        q = np.load(query_file)
        write_timing(
            "query_embedding_seconds",
            time.perf_counter() - query_embedding_started,
            queries=len(records),
            queries_per_second=len(records)
            / max(time.perf_counter() - query_embedding_started, 1e-9),
        )
    assert q.shape == (len(records), 512) and np.isfinite(q).all()
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    del model
    torch.cuda.empty_cache()
    lookup = {gid: i for i, gid in enumerate(ids)}
    gt = np.array([lookup[r["gt"]] for r in records])
    predictions = []
    summary = []
    ranking_started = time.perf_counter()
    for mode in ["raw", "centered"]:
        mean = (
            gallery.mean(axis=0)
            if mode == "centered"
            else np.zeros(512, dtype=np.float32)
        )
        g = gallery - mean
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        queries = q - mean
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        gpu = torch.from_numpy(g).cuda()
        with torch.inference_mode():
            for start in range(0, len(records), 64):
                scores = (
                    (torch.from_numpy(queries[start : start + 64]).cuda() @ gpu.T)
                    .cpu()
                    .numpy()
                )
                for j, s in enumerate(scores):
                    i = start + j
                    r = records[i]
                    true = float(s[gt[i]])
                    rank = int(np.count_nonzero(s >= true))
                    n = min(20, len(s))
                    top = np.argpartition(s, -n)[-n:]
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
                    print("rank", mode, start, len(records), flush=True)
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
    write_timing(
        "ranking_seconds",
        time.perf_counter() - ranking_started,
        queries=len(records),
        query_gallery_pairs=2 * len(records) * len(good),
        pairs_per_second=2
        * len(records)
        * len(good)
        / max(time.perf_counter() - ranking_started, 1e-9),
    )
    with (run / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p) + "\n")
    with (run / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    save(run / "failures_top10.json", [p for p in predictions if p["rank"] > 10])
    counts = collections.Counter(r["gt"] for r in records)
    assert len(counts) == len(selected) and set(counts.values()) == {len(conditions)}
    assert len(predictions) == 2 * len(records)
    for p in predictions:
        assert 1 <= p["rank"] <= len(ids)
        assert p["rank"] > min(20, len(ids)) or p["gt"] in p["top20"]
    config.update(
        gallery=len(good),
        gallery_decode_errors=len(errors),
        sources=len(selected),
        queries=len(records),
        conditions=conditions,
    )
    save(run / "config.json", config)
    lines = [
        "# 原图统一检索测试",
        "",
        f"图库 {len(good):,}；统一抽样 {len(selected)} 张；每张 {len(conditions)} 种处理；共 {len(records):,} 个查询。",
        "",
        f'原图入口：{root/"originals"}。仅移除字节完全相同的副本；来源别名保留在 gallery.json。',
    ]
    if args.gallery_limit:
        lines += ["", "**这是限制图库大小的流程验证，不是全图库性能结果。**"]
    lines += [
        "",
        "| 模式 / 处理 | n | Top1 | Top5 | Top10 | Top20 |",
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
                f'{row["hits_at_"+str(k)]}/{row["n"]} ({row["recall_at_"+str(k)]:.2%})'
                for k in [1, 5, 10, 20]
            )
            + " |"
        )
    lines += [
        "",
        "统一RGB、白底透明合成、EXIF方向和SSCD预处理；查询来源先统一最长边1024，再执行变换。图库按原图提取特征。",
        "",
        "按精确内容ID判分；同作品其他文件版本仍为不同目标。模拟处理不覆盖所有真实传播，同源查询存在相关性。",
        "",
        f"解码失败 {len(errors)} 张，详见 gallery_errors.json。旧报告使用不同清单与抽样，指标不可直接比较。",
    ]
    (run / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    save(
        run / "complete.json",
        dict(
            status="complete",
            gallery=len(good),
            sources=len(selected),
            queries=len(records),
            validated=True,
        ),
    )
    save(root / "runs/latest.json", dict(run=str(run), generated=str(generated)))
    write_timing(
        "total_pipeline_seconds",
        time.perf_counter() - started,
        complete=True,
        gallery=len(good),
        sources=len(selected),
        queries=len(records),
        conditions=len(conditions),
    )
    print("COMPLETE", run, flush=True)
    return run


if __name__ == "__main__":
    main()
