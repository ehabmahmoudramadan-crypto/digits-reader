"""
Build the photo-like test images used for the demo and for the whole-number evaluation.

Main set (`demo/images`): real handwritten digits taken from the AHDD *test* split (so the
models never saw them), each one lightly rotated, sheared and elastically warped, then
composited onto a simulated paper sheet - uneven lighting, paper fibre noise, smudges,
baseline jitter, a global tilt, sensor noise, blur and JPEG compression. This is a fair
stand-in for "a photo of a handwritten number" and every ground truth is exact.

Stress set (`demo/font_stress`, optional): the same numbers rendered from Arabic fonts. Those
are printed shapes, a different domain from handwriting, and are reported separately.

python3 -m src.make_demo_images --count 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROC, DEMO_DIR, ROOT, to_arabic  # noqa: E402

FONT_DIR = "/usr/share/fonts/truetype/noto"
FONTS = [f"{FONT_DIR}/NotoNaskhArabic-Regular.ttf", f"{FONT_DIR}/NotoNaskhArabic-Bold.ttf",
         f"{FONT_DIR}/NotoSansArabic-Regular.ttf", f"{FONT_DIR}/NotoSansArabic-SemiBold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]

NUMBERS = ["01012345678", "20251234", "01098765432", "55512", "2026", "01234567",
           "01928374655", "7774441", "20250119", "01011112222", "9081726", "3040",
           "01277777777", "8675309", "20261234567", "4444", "01555000111", "123456789",
           "01001234567", "6060"]


# ------------------------------------------------------------------ helpers
def elastic(img: np.ndarray, rng, alpha: float = 1.8, sigma: float = 4.0) -> np.ndarray:
    h, w = img.shape
    dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    return cv2.remap(img, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def transform_glyph(img: np.ndarray, rng, angle: float, scale: float, shear: float) -> np.ndarray:
    h, w = img.shape
    pad = int(max(h, w) * 0.4)
    canvas = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    canvas[pad:pad + h, pad:pad + w] = img
    H, W = canvas.shape
    m = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
    m[0, 1] += shear
    out = cv2.warpAffine(canvas, m, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(out > 20)
    if len(ys) == 0:
        return out
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def paper_sheet(w: int, h: int, rng, tint=(250, 249, 244)) -> np.ndarray:
    base = np.zeros((h, w, 3), np.float32)
    shade = np.linspace(0.90, 1.0, w)[None, :] * np.linspace(0.93, 1.0, h)[:, None]
    for c in range(3):
        base[:, :, c] = tint[c] * shade
    base += rng.normal(0, 3.0, (h, w, 3))
    for _ in range(int(rng.integers(0, 3))):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        rr = int(rng.integers(w // 12, w // 5))
        overlay = np.zeros((h, w), np.float32)
        cv2.circle(overlay, (cx, cy), rr, 1.0, -1)
        overlay = cv2.GaussianBlur(overlay, (0, 0), rr / 2.2)
        base -= overlay[:, :, None] * rng.uniform(4, 9)
    return np.clip(base, 0, 255)


def compose(glyphs: list[np.ndarray], rng, style: str) -> np.ndarray:
    base_px = max(g.shape[0] for g in glyphs)
    gap = int(base_px * rng.uniform(0.08, 0.20))
    margin = int(base_px * 0.8)
    total_w = sum(g.shape[1] for g in glyphs) + gap * (len(glyphs) - 1) + 2 * margin
    total_h = base_px + 2 * margin
    page = paper_sheet(total_w, total_h, rng)
    ink_rgb = np.array([rng.uniform(15, 50), rng.uniform(18, 50), rng.uniform(30, 80)], np.float32)
    x = margin
    baseline = margin + base_px
    for g in glyphs:
        y = baseline - g.shape[0] + int(rng.integers(-6, 7))
        y = max(0, min(total_h - g.shape[0], y))
        m = (g.astype(np.float32) / 255.0)[:, :, None] * rng.uniform(0.82, 1.0)
        roi = page[y:y + g.shape[0], x:x + g.shape[1]]
        roi[:] = roi * (1 - m) + ink_rgb * m
        x += g.shape[1] + gap + int(rng.integers(-3, 4))

    angle = (float(rng.choice([-1, 1]) * rng.uniform(5.5, 9.0)) if style == "tilted"
             else float(rng.uniform(-2.5, 2.5)))
    m = cv2.getRotationMatrix2D((total_w / 2, total_h / 2), angle, 1.0)
    page = cv2.warpAffine(page, m, (total_w, total_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    if style == "noisy":
        page += rng.normal(0, 14, page.shape)
        for _ in range(int(rng.integers(25, 70))):
            cx, cy = int(rng.integers(0, total_w)), int(rng.integers(0, total_h))
            cv2.circle(page, (cx, cy), int(rng.integers(1, 3)),
                       tuple(float(v) for v in rng.uniform(30, 90, 3)), -1)
        page = cv2.GaussianBlur(page, (3, 3), 0)
    page = np.clip(page, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", page, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(72, 92))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ------------------------------------------------------------------ generators
def make_handwritten(number: str, pool: dict, seed: int, style: str) -> tuple[np.ndarray, dict]:
    """Real AHDD handwriting, composited on paper."""
    rng = np.random.default_rng(seed)
    glyphs = []
    for ch in number:
        candidates = pool[int(ch)]
        idx = int(rng.integers(0, len(candidates)))
        src = candidates[idx]
        px = int(rng.integers(64, 96))
        g = cv2.resize(src, (px, px), interpolation=cv2.INTER_LINEAR)
        g = transform_glyph(g, rng, angle=float(rng.uniform(-9, 9)),
                            scale=float(rng.uniform(0.85, 1.1)), shear=float(rng.uniform(-0.12, 0.12)))
        g = elastic(g, rng, alpha=float(rng.uniform(1.2, 2.4)))
        if style == "thin" or rng.random() < 0.12:
            g = cv2.erode(g, np.ones((2, 2), np.uint8), iterations=1)
        elif rng.random() < 0.25:
            g = cv2.dilate(g, np.ones((2, 2), np.uint8), iterations=1)
        glyphs.append(g)
    img = compose(glyphs, rng, style)
    return img, {"number": number, "arabic": to_arabic(number), "style": style,
                 "source": "AHDD test-split handwriting", "seed": seed}


def render_glyph(ch: str, font_path: str, px: int) -> np.ndarray:
    font = ImageFont.truetype(font_path, px)
    W = H = px * 3
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    bbox = d.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text((W / 2 - tw / 2 - bbox[0], H / 2 - th / 2 - bbox[1]), ch, font=font, fill=255)
    arr = np.array(img)
    ys, xs = np.nonzero(arr)
    if len(ys) == 0:
        return np.full((px, px), 0, np.uint8)
    return arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()


def make_font(number: str, seed: int, style: str) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    font_path = FONTS[int(rng.integers(0, len(FONTS)))]
    base_px = int(rng.integers(70, 105))
    glyphs = []
    for ch in to_arabic(number):
        g = render_glyph(ch, font_path, base_px + int(rng.integers(-8, 9)))
        g = transform_glyph(g, rng, angle=float(rng.uniform(-7, 7)),
                            scale=float(rng.uniform(0.9, 1.12)), shear=float(rng.uniform(-0.1, 0.1)))
        glyphs.append(elastic(g, rng, alpha=1.6))
    img = compose(glyphs, rng, style)
    return img, {"number": number, "arabic": to_arabic(number), "style": style,
                 "source": f"font {Path(font_path).stem}", "seed": seed}


def build_pool(n_per_class: int = 60) -> dict:
    te = np.load(DATA_PROC / "test.npz")
    x, y = te["x"], te["y"]
    pool = {}
    for c in range(10):
        idx = np.where(y == c)[0][:n_per_class]
        pool[c] = [x[i] for i in idx]
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--font-stress", type=int, default=12)
    args = ap.parse_args()
    styles = ["clean"] * 10 + ["tilted"] * 4 + ["noisy"] * 3 + ["thin"] * 3
    pool = build_pool()

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for f in DEMO_DIR.glob("*.jpg"):
        f.unlink()
    manifest = []
    for i in range(args.count):
        number = NUMBERS[i % len(NUMBERS)]
        style = styles[i % len(styles)]
        img, meta = make_handwritten(number, pool, seed=2000 + i, style=style)
        name = f"demo_{i + 1:02d}_{style}.jpg"
        cv2.imwrite(str(DEMO_DIR / name), img)
        meta["file"] = name
        manifest.append(meta)
    (DEMO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(f"wrote {len(manifest)} handwritten photo-like images to {DEMO_DIR}")

    if args.font_stress:
        fdir = ROOT / "demo" / "font_stress"
        fdir.mkdir(parents=True, exist_ok=True)
        for f in fdir.glob("*.jpg"):
            f.unlink()
        fman = []
        for i in range(args.font_stress):
            number = NUMBERS[i % len(NUMBERS)]
            img, meta = make_font(number, seed=5000 + i, style="clean")
            name = f"font_{i + 1:02d}.jpg"
            cv2.imwrite(str(fdir / name), img)
            meta["file"] = name
            fman.append(meta)
        (fdir / "manifest.json").write_text(json.dumps(fman, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
        print(f"wrote {len(fman)} font-rendered stress images to {fdir}")


if __name__ == "__main__":
    main()
