"""Read one handwritten line of digits: ink -> glyphs left to right -> digit string.

    python3 -m src.read_line --image /downloads/image-xxxx.jpg

Built for a photo of a single line of digits on paper, where there is no grid to rely on:
every glyph-sized connected component is one digit, sorted left to right, scaled against the
line's median glyph height (so a ٠ dot stays a dot), and classified by the fine-tuned writer
model. Each digit is printed with its confidence and its runner-up so a close call is visible.

The reader does not train, save or modify anything.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src import harvest2 as h2
from src.config import MODELS_DIR
from src.ft2 import load_ckpt, predict_row
from src.models import CustomCNN
from src.realdata2 import normalize_ref

MODES = ("flatten", "flat", "sat", "grey")


def flatten_ink(path, thr=0.80):
    """Ink darker than its own local paper: a photo with a grey cast and uneven light still
    separates here, where a global threshold swallows the paper texture."""
    g = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.float32)
    ratio = g / np.maximum(bg, 1)
    return ((ratio < thr).astype(np.uint8)) * 255


def drop_specks(mask, min_area=8):
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if st[i][4] >= min_area:
            out[lab == i] = 255
    return out


def glyphs(path, mode, min_area=60, min_h=8):
    if mode == "flatten":
        ink = flatten_ink(path)
    else:
        ink = h2.speck_clean(h2.page_ink_mode(path, mode), min_area=8, min_h=4)
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if a < min_area or h < min_h:
            continue
        if w > 0.6 * ink.shape[1] or h > 0.6 * ink.shape[0]:
            continue
        comps.append((x, y, w, h, a))
    comps.sort(key=lambda c: c[0])
    if not comps:
        return [], ink
    # A glyph on one line cannot be several times the line's median height: anything that is
    # is two glyphs bridged by a rule or a shadow, so it is dropped before the reference is set.
    ref = float(np.median([c[3] for c in comps]))
    for _ in range(2):
        comps = [c for c in comps if c[3] <= 2.2 * ref]
        if not comps:
            return [], ink
        ref = float(np.median([c[3] for c in comps]))
    crops = []
    for x, y, w, h, a in comps:
        sub = ink[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        ys, xs = np.nonzero(sub)
        if len(ys) < 20:
            continue
        cut = drop_specks(sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        crops.append({"crop": normalize_ref(cut, ref), "box": (x, y, w, h, a),
                      "h_frac": round(h / ref, 2)})
    return crops, ink


def load_net(ckpt):
    net = CustomCNN(num_classes=10)
    load_ckpt(ckpt, net)
    net.eval()
    return net


def read(net, crops):
    probs, pred = predict_row(net, [c["crop"] for c in crops], tta=True)
    out = []
    for i, (p, ch) in enumerate(zip(probs, pred)):
        order = p.argsort()[::-1]
        first, second = int(order[0]), int(order[1])
        out.append({"pos": i + 1, "digit": int(ch), "p": round(float(p[first]), 3),
                    "runner": second, "p_runner": round(float(p[second]), 3),
                    "margin": round(float(p[first] - p[second]), 3),
                    "h_frac": crops[i]["h_frac"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", default=str(MODELS_DIR / "ft2_page_04.jpg.pt"))
    ap.add_argument("--second", default=str(MODELS_DIR / "ft2_page_03.jpg.pt"))
    ap.add_argument("--mode", default=None, help="force one ink mode")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if not Path(args.image).exists():
        raise SystemExit(f"no such image: {args.image}")

    net = load_net(args.ckpt)
    cands = []
    for mode in ([args.mode] if args.mode else MODES):
        crops, ink = glyphs(args.image, mode)
        if len(crops) < 2:
            continue
        ink_frac = float((ink > 0).mean())
        if ink_frac > 0.06:                     # the mask caught the paper, not the ink
            continue
        digits = read(net, crops)
        conf = float(np.mean([d["p"] for d in digits]))
        hs = [d["h_frac"] for d in digits]
        # one line of digits is written at roughly one height: a set with pieces two or three
        # times the median is a broken mask, not a reading
        outliers = sum(1 for h in hs if h > 1.90)
        cands.append({"mode": mode, "digits": digits, "conf": conf, "crops": crops,
                      "ink": ink, "ink_frac": round(ink_frac, 4),
                      "n": len(digits), "outliers": outliers})
    if not cands:
        print("no glyphs found in this image")
        return
    clean = [c for c in cands if c["outliers"] == 0 and c["n"] <= 20]
    pool = clean or cands
    best = max(pool, key=lambda c: (c["conf"], -c["outliers"]))
    if not clean:
        print("warning: no ink mode gave a clean single line; reading the least broken one")

    second = None
    if Path(args.second).exists():
        net2 = load_net(args.second)
        second = read(net2, best["crops"])

    string = "".join(str(d["digit"]) for d in best["digits"])
    out = {"image": str(args.image), "mode": best["mode"],
           "n_glyphs": len(best["digits"]), "string": string,
           "digits": best["digits"]}
    if second:
        out["second_model"] = "".join(str(d["digit"]) for d in second)
        out["second_digits"] = second
    if args.json:
        print(json.dumps(out, indent=1))
        return

    print(f"image {Path(args.image).name}   ink mode {best['mode']}   "
          f"glyphs found {len(best['digits'])}   ink fraction {best['ink_frac']}")
    for c in cands:
        print(f"  candidate {c['mode']:<8} glyphs {c['n']:>3}  height outliers {c['outliers']}"
              f"  mean p {c['conf']:.2f}  ink {c['ink_frac']}")
    print(f"\nread (left to right): {string}\n")
    for d in best["digits"]:
        flag = "   <- unsure" if d["margin"] < 0.35 or d["p"] < 0.70 else ""
        print(f"  pos {d['pos']:>2}  {d['digit']}  p={d['p']:.2f}   "
              f"next {d['runner']} p={d['p_runner']:.2f}   margin {d['margin']:.2f}"
              f"   height x{d['h_frac']:.2f}{flag}")
    if second:
        print(f"\nsecond fine-tuned model: {out['second_model']}")
        diff = [i + 1 for i, (a, b) in enumerate(zip(best["digits"], second))
                if a["digit"] != b["digit"]]
        print(f"  positions where the two models disagree: {diff or 'none'}")


if __name__ == "__main__":
    main()
