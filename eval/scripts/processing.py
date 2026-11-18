"""Deterministic image processing shared by the unified benchmark."""

import io
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torchvision import transforms

BASE = Path(__file__).parent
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


def base_render(record):
    im = open_rgb(record["path"])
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


def render(r):
    if r["condition"] not in EXTRA:
        return base_render(dict(r, suite="supplemental"))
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
        im, _ = crop(im, 0.5, random.Random(r["seed"]))
        im = jpeg(resize_long(ImageOps.mirror(im), 384), 45)
    return im, dict(condition=cond, final_size=im.size)
