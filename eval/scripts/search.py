"""Retrieve source images using the features saved by benchmark.py."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms


def main():
    eval_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--results", type=Path, default=eval_root / "results" / "baseline"
    )
    parser.add_argument("--mode", choices=["raw", "centered"], default="raw")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()
    config = json.loads((args.results / "config.json").read_text())
    metrics = json.loads((args.results / "metrics.json").read_text())
    root = Path(config["root"])
    import csv

    gids = [r["id"] for r in csv.DictReader(open(root / "gallery_index.csv"))]
    gallery = np.load(args.results / "gallery.npy")
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.jit.load(config["model"], map_location=device).eval()
    tf = transforms.Compose(
        [
            transforms.Resize(288),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    with Image.open(args.image) as im:
        tensor = tf(ImageOps.exif_transpose(im).convert("RGB"))
    with torch.inference_mode():
        query = model(tensor.unsqueeze(0).to(device))[0].cpu().numpy()
    if args.mode == "centered":
        mean = gallery.mean(axis=0)
        gallery = gallery - mean
        query = query - mean
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-12)
    query /= max(np.linalg.norm(query), 1e-12)
    scores = gallery @ query
    indices = np.argsort(scores)[::-1][: max(1, args.topk)]
    result = dict(
        image=str(args.image),
        mode=args.mode,
        threshold=metrics[args.mode]["threshold"],
        accepted=bool(scores[indices[0]] > metrics[args.mode]["threshold"]),
        note="Threshold is calibrated only for this benchmark distribution; candidates are not geometric verification.",
        candidates=[
            dict(
                id=gids[i],
                score=float(scores[i]),
                path=str(root / "gallery" / (gids[i] + ".png")),
            )
            for i in indices
        ],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
