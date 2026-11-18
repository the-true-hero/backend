"""Supplement the resize comparison with production-style concurrent tasks.

Run after compare_preprocessing finishes, in an isolated GPU Docker container.
Uses the same manifest and first 256 originals; does not access online services.
"""

import argparse
import hashlib
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from eval.scripts.compare_preprocessing import POLICIES, raw_bytes, save, transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("/dataset"))
    parser.add_argument("--output", type=Path, default=Path("/results"))
    args = parser.parse_args()
    if not Path("/.dockerenv").exists() or not torch.cuda.is_available():
        raise RuntimeError("Use a GPU-enabled Docker container")
    if not (args.output / "results.json").exists():
        raise RuntimeError("Complete the main comparison before this supplement")
    from embed import inference as runtime

    manifest = json.loads((args.output / "manifest.json").read_text())
    with ThreadPoolExecutor(8) as pool:
        data = list(
            pool.map(
                lambda record: raw_bytes(args.dataset, record),
                manifest["gallery"][:256],
            )
        )
    chunks = [data[start : start + 64] for start in range(0, len(data), 64)]
    measurements = {
        f"{policy}/concurrency_{workers}": []
        for policy in POLICIES
        for workers in (1, 4)
    }
    for repetition in range(3):
        cases = [(policy, workers) for policy in POLICIES for workers in (1, 4)]
        random.Random(900 + repetition).shuffle(cases)
        for policy, workers in cases:
            runtime.TRANSFORM = transform(policy)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(runtime.embedding_batch, chunks))
                torch.cuda.synchronize()
                start = time.perf_counter()
                results = list(pool.map(runtime.embedding_batch, chunks))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
            assert sum(len(result) for result in results) == len(data)
            point = dict(
                images_per_second=len(data) / elapsed,
                seconds=elapsed,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2,
            )
            measurements[f"{policy}/concurrency_{workers}"].append(point)
            save(args.output / "concurrency_partial.json", measurements)
            print(
                repetition,
                policy,
                "concurrency",
                workers,
                round(point["images_per_second"], 2),
                "img/s",
                flush=True,
            )
    summary = {
        key: dict(
            rounds=points,
            **{
                metric: statistics.median(point[metric] for point in points)
                for metric in (
                    "images_per_second",
                    "peak_allocated_mib",
                    "peak_reserved_mib",
                )
            },
        )
        for key, points in measurements.items()
    }
    save(
        args.output / "concurrency.json",
        dict(
            model_id=runtime.MODEL_ID,
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            task_images=64,
            images=len(data),
            repeats=3,
            cuda_slots=runtime.settings.inference_concurrency,
            results=summary,
        ),
    )
    print("CONCURRENCY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
