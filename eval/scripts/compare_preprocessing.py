"""Read-only, Docker/GPU comparison of SSCD resize policies.

Production settings and indexed vectors are never changed. All policies use the
same model, originals, query sources, transformations and retrieval candidates.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from eval.scripts import processing as operations
from eval.scripts.catalog import read_image

POLICIES = {"small_288": 288, "square_288": (288, 288), "square_320": (320, 320)}
CONDITIONS = operations.CONDITIONS + operations.EXTRA


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def raw_bytes(root, record):
    locator = record["locators"][0]
    if "path" in locator:
        return (root / locator["path"]).read_bytes()
    with (root / locator["archive"]).open("rb") as source:
        source.seek(locator["offset"])
        value = source.read(locator["size"])
    if len(value) != locator["size"]:
        raise IOError("truncated archive member")
    return value


def select_gallery(root, count, seed):
    catalog = json.loads((root / "cache/catalog.json").read_text())
    candidates = catalog["items"]
    random.Random(seed).shuffle(candidates)

    def inspect(record):
        try:
            locator = record["locators"][0]
            source = (
                root / locator["path"]
                if "path" in locator
                else io.BytesIO(raw_bytes(root, record))
            )
            with Image.open(source) as image:
                width, height = image.size
            if width * height > 32_000_000 or max(width / height, height / width) > 4:
                return None, "safety_filter_pixels_or_aspect"
            return dict(record, width=width, height=height), None
        except Exception as exc:
            return None, type(exc).__name__

    selected, excluded = [], Counter()
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(candidates), 128):
            for record, error in pool.map(inspect, candidates[start : start + 128]):
                if len(selected) == count:
                    break
                if error:
                    excluded[error] += 1
                else:
                    selected.append(record)
            if len(selected) == count:
                break
    if len(selected) < count:
        raise RuntimeError("insufficient eligible gallery images")
    return selected, dict(excluded), catalog["unique_images"]


def build_queries(root, gallery, source_count, seed, output):
    sources = random.Random(seed + 1).sample(gallery, source_count)
    source_folder = output / "sources"
    source_folder.mkdir(exist_ok=True)

    def generate_source(record):
        path = source_folder / (record["id"] + ".png")
        operations.resize_long(read_image(root, record), 1024).save(path)
        return [
            dict(
                source=record["id"],
                gt=record["id"],
                path=str(path),
                condition=condition,
                seed=int.from_bytes(
                    hashlib.sha256(
                        f"{seed}/{record['id']}/{condition}".encode()
                    ).digest()[:4],
                    "big",
                ),
            )
            for condition in CONDITIONS
        ]

    with ThreadPoolExecutor(8) as pool:
        queries = [
            query for batch in pool.map(generate_source, sources) for query in batch
        ]
    return sources, queries


def transform(policy):
    return transforms.Compose(
        [
            transforms.Resize(POLICIES[policy]),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def retrieval(gallery_vectors, query_vectors, gallery, queries):
    id_to_index = {record["id"]: index for index, record in enumerate(gallery)}
    ranks, positive, margins = [], [], []
    for start in range(0, len(queries), 128):
        batch = queries[start : start + 128]
        scores = query_vectors[start : start + len(batch)] @ gallery_vectors.T
        targets = np.array([id_to_index[record["gt"]] for record in batch])
        truth = scores[np.arange(len(batch)), targets].copy()
        # Conservative ties, consistent across policies; exact content ID is GT.
        ranks.extend(
            np.maximum(1, (scores >= truth[:, None] - 1e-6).sum(axis=1)).tolist()
        )
        scores[np.arange(len(batch)), targets] = -np.inf
        positive.extend(truth.tolist())
        margins.extend((truth - scores.max(axis=1)).tolist())
    ranks = np.asarray(ranks)
    overall = dict(
        recall_at_1=float((ranks <= 1).mean()),
        recall_at_10=float((ranks <= 10).mean()),
        mrr=float((1.0 / ranks).mean()),
        positive_cosine_mean=float(np.mean(positive)),
        median_margin=float(np.median(margins)),
    )
    by_condition = {}
    for condition in CONDITIONS:
        indices = [
            index
            for index, query in enumerate(queries)
            if query["condition"] == condition
        ]
        condition_ranks = ranks[indices]
        by_condition[condition] = dict(
            n=len(indices),
            recall_at_1=float((condition_ranks <= 1).mean()),
            recall_at_10=float((condition_ranks <= 10).mean()),
            mrr=float((1.0 / condition_ranks).mean()),
        )
    return overall, by_condition, ranks


def paired_interval(reference, candidate, sources, seed):
    # Bootstrap whole sources, not correlated transformations of the same source.
    deltas = (
        (candidate.astype(float) - reference.astype(float))
        .reshape(sources, len(CONDITIONS))
        .mean(axis=1)
    )
    generator = np.random.default_rng(seed)
    estimates = deltas[generator.integers(0, sources, size=(2000, sources))].mean(
        axis=1
    )
    return dict(
        delta=float(deltas.mean()),
        low=float(np.quantile(estimates, 0.025)),
        high=float(np.quantile(estimates, 0.975)),
    )


def measure_performance(runtime, data, repeats, output):
    original_prepare, original_infer = runtime.prepare, runtime.infer
    measurements = {policy: [] for policy in POLICIES}
    batch_sizes = []

    def counted_infer(tensors):
        batch_sizes.append(len(tensors))
        return original_infer(tensors)

    runtime.infer = counted_infer
    try:
        for repetition in range(repeats):
            order = list(POLICIES)
            random.Random(701 + repetition).shuffle(order)
            for policy in order:
                runtime.TRANSFORM = transform(policy)
                runtime.prepare = original_prepare
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                for start in range(0, len(data), 128):
                    runtime.embedding_batch(data[start : start + 128])
                torch.cuda.synchronize()
                batch_sizes.clear()
                durations = []
                for start in range(0, len(data), 128):
                    begin = time.perf_counter()
                    runtime.embedding_batch(data[start : start + 128])
                    torch.cuda.synchronize()
                    durations.append(time.perf_counter() - begin)
                batch_result = dict(
                    seconds=sum(durations),
                    images_per_second=len(data) / sum(durations),
                    task_seconds=durations,
                    forward_calls=len(batch_sizes),
                    mean_forward_batch=statistics.mean(batch_sizes),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2,
                )
                latencies = []
                for image in data[:32]:
                    begin = time.perf_counter()
                    runtime.embedding(image)
                    torch.cuda.synchronize()
                    latencies.append(time.perf_counter() - begin)
                batch_result.update(
                    single_p50_ms=1000 * float(np.median(latencies)),
                    single_p95_ms=1000 * float(np.quantile(latencies, 0.95)),
                )
                measurements[policy].append(batch_result)
                save(output / "performance_partial.json", measurements)
                print(
                    "performance",
                    repetition,
                    policy,
                    round(batch_result["images_per_second"], 2),
                    "img/s",
                    flush=True,
                )
    finally:
        runtime.prepare, runtime.infer = original_prepare, original_infer
    return {
        policy: dict(
            rounds=values,
            **{
                key: statistics.median(value[key] for value in values)
                for key in (
                    "images_per_second",
                    "mean_forward_batch",
                    "forward_calls",
                    "peak_allocated_mib",
                    "peak_reserved_mib",
                    "single_p50_ms",
                    "single_p95_ms",
                )
            },
        )
        for policy, values in measurements.items()
    }


def extract(runtime, prepare, records, label):
    runtime.prepare = prepare
    values = []
    started = time.perf_counter()
    for start in range(0, len(records), 128):
        values.extend(runtime.embedding_batch(records[start : start + 128]))
        if start % 512 == 0:
            print(label, min(start + 128, len(records)), "/", len(records), flush=True)
    torch.cuda.synchronize()
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.shape != (len(records), 512) or not np.isfinite(vectors).all():
        raise RuntimeError("invalid evaluation embeddings")
    return vectors, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("/dataset"))
    parser.add_argument("--output", type=Path, default=Path("/results"))
    parser.add_argument("--gallery", type=int, default=3000)
    parser.add_argument("--sources", type=int, default=200)
    parser.add_argument("--performance-images", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()
    if not Path("/.dockerenv").exists() or not torch.cuda.is_available():
        raise RuntimeError("Run this evaluation in a GPU-enabled Docker container")
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    gallery, excluded, catalog_count = select_gallery(
        args.dataset, args.gallery, args.seed
    )
    print("selected", len(gallery), "excluded", excluded, flush=True)
    sources, queries = build_queries(
        args.dataset, gallery, args.sources, args.seed, args.output
    )
    save(
        args.output / "manifest.json",
        dict(gallery=gallery, sources=[r["id"] for r in sources], queries=queries),
    )
    print("queries", len(queries), flush=True)
    from embed import inference as runtime
    from embed.config import settings

    metadata = dict(
        seed=args.seed,
        gallery=len(gallery),
        sources=len(sources),
        queries=len(queries),
        conditions=CONDITIONS,
        catalog_count=catalog_count,
        excluded=excluded,
        model_id=runtime.MODEL_ID,
        inference_code_sha256=hashlib.sha256(
            Path(runtime.__file__).read_bytes()
        ).hexdigest(),
        catalog_mtime_unix=(args.dataset / "cache/catalog.json").stat().st_mtime,
        torch=torch.__version__,
        torchvision=__import__("torchvision").__version__,
        gpu=torch.cuda.get_device_name(0),
        policies={key: str(value) for key, value in POLICIES.items()},
        protocol="same originals and generated queries; gallery and queries use matching policy; raw model output; exact float32 dot product with conservative 1e-6 ties",
        safety_filter="original aspect ratio <=4 and original pixels <=32 million",
        inference_concurrency=settings.inference_concurrency,
        batch_size=runtime.MAX_BATCH,
        prefetch=runtime.PREFETCH,
        decode_workers=runtime.PREPARE_WORKERS,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        transformation_sha256=hashlib.sha256(
            Path(operations.__file__).read_bytes()
        ).hexdigest(),
    )
    save(args.output / "config.json", metadata)
    with ThreadPoolExecutor(8) as pool:
        data = list(
            pool.map(
                lambda record: raw_bytes(args.dataset, record),
                gallery[: args.performance_images],
            )
        )
    performance = measure_performance(runtime, data, args.repeats, args.output)
    save(args.output / "performance.json", performance)
    del data
    results, rank_arrays = {}, {}
    lock = threading.Lock()
    for policy in POLICIES:
        policy_transform = transform(policy)
        shape_counts = Counter()

        def prepare_gallery(record):
            tensor = policy_transform(read_image(args.dataset, record))
            with lock:
                shape_counts[tuple(tensor.shape)] += 1
            return tensor

        def prepare_query(record):
            image, _ = operations.render(record)
            return policy_transform(image)

        g, g_seconds = extract(runtime, prepare_gallery, gallery, policy + " gallery")
        q, q_seconds = extract(runtime, prepare_query, queries, policy + " queries")
        np.save(args.output / (policy + "_gallery.npy"), g)
        np.save(args.output / (policy + "_queries.npy"), q)
        overall, conditions, ranks = retrieval(g, q, gallery, queries)
        rank_arrays[policy] = ranks
        results[policy] = dict(
            overall=overall,
            conditions=conditions,
            unique_gallery_shapes=len(shape_counts),
            mean_gallery_tensor_pixels=sum(
                shape[1] * shape[2] * count for shape, count in shape_counts.items()
            )
            / len(gallery),
            gallery_extraction_seconds=g_seconds,
            query_extraction_seconds=q_seconds,
            max_norm_error=float(
                max(
                    np.abs(np.linalg.norm(g, axis=1) - 1).max(),
                    np.abs(np.linalg.norm(q, axis=1) - 1).max(),
                )
            ),
        )
        save(args.output / "accuracy_partial.json", results)
        print("accuracy", policy, json.dumps(overall), flush=True)
    comparisons = {}
    for policy in ("square_288", "square_320"):
        comparisons[policy] = {
            name: paired_interval(
                convert(rank_arrays["small_288"]),
                convert(rank_arrays[policy]),
                len(sources),
                args.seed,
            )
            for name, convert in {
                "recall_at_1": lambda r: r <= 1,
                "recall_at_10": lambda r: r <= 10,
                "mrr": lambda r: 1.0 / r,
            }.items()
        }
    # Quantify mixing policies separately; never mix spaces in the primary table.
    baseline = np.load(args.output / "small_288_gallery.npy")
    mixed = {}
    for policy in ("square_288", "square_320"):
        mixed[policy] = retrieval(
            baseline, np.load(args.output / (policy + "_queries.npy")), gallery, queries
        )[0]
    save(
        args.output / "results.json",
        dict(
            config=metadata,
            performance=performance,
            accuracy=results,
            paired_source_bootstrap=comparisons,
            mixed_query_policy=mixed,
            total_seconds=time.perf_counter() - start,
        ),
    )
    with (args.output / "per_condition.csv").open("w", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=[
                "policy",
                "condition",
                "n",
                "recall_at_1",
                "recall_at_10",
                "mrr",
            ],
        )
        writer.writeheader()
        for policy in POLICIES:
            for condition, metrics in results[policy]["conditions"].items():
                writer.writerow(dict(policy=policy, condition=condition, **metrics))
    print("COMPLETE", str(args.output), flush=True)


if __name__ == "__main__":
    main()
