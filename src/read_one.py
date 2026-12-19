"""Read a photographed number end to end: photo -> ink -> rows -> cells -> digit string.

    python3 -m src.read_one --image /downloads/image-xxxx.jpg

The model is the fine-tuned writer model (trained on his own pages), not the shipped
AHDD-only CNN. Every digit is printed with its confidence and its runner-up, so a wrong
read can be seen as a close call instead of a mystery. Nothing here writes to disk or
changes the model: it is a reader, not a training step.
"""
from __future__ import annotations

import argparse
import tempfile
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src import harvest2 as h2
from src.config import MODELS_DIR
from src.ft2 import load_ckpt, predict_row
from src.models import CustomCNN
from src.realdata2 import _grid_fallback, _window_crops, row_crops

MODES = ("flat", "sat", "grey", "clahe", "adapt")
ROTS = ("0", "90_ccw", "90_cw", "180")


def rotate(path, rot):
    if rot == "0":
        return str(path)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if rot == "90_ccw":
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rot == "90_cw":
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    else:
        img = cv2.rotate(img, cv2.ROTATE_180)
    out = Path(tempfile.gettempdir()) / f"read_{Path(path).stem}_{rot}.jpg"
    cv2.imwrite(str(out), img)
    return str(out)


def rows_for_mode(path, mode, expected=10):
    """Every row this ink mode can cut into cells, whether or not it yields `expected`."""
    ink = h2.speck_clean(h2.page_ink_mode(path, mode))
    rot, rs = h2.rows_of_ink(ink, expected=expected, gap_frac=0.28)
    rs = rs or []
    good = [r for r in rs if r.get("kept")]
    centres = spacing = None
    if good:
        centres = np.median(np.array([[b[0] + b[2] / 2.0 for b in r["groups"]]
                                      for r in good]), axis=0)
        spacing = float(np.median(np.diff(centres))) if len(centres) > 1 else 1.0
    rows = []
    for r in rs:
        cs = row_crops(rot, r, min_ink=18)
        if not cs and centres is not None:
            cs = _grid_fallback(rot, r, centres, spacing, expected=expected)
            if cs is None:
                cs = _window_crops(rot, r, centres, spacing, expected=expected)
        if cs:
            rows.append({"crops": cs, "kept": bool(r.get("kept"))})
    return rows


def score(net, rows):
    """Mean top-1 probability over every digit the row produced."""
    out, confs = [], []
    for r in rows:
        probs, pred = predict_row(net, r["crops"], tta=True)
        out.append({"pred": "".join(map(str, pred)), "probs": probs})
        confs.extend(probs.max(1))
    return out, (float(np.mean(confs)) if confs else 0.0)


def load_net(ckpt):
    net = CustomCNN(num_classes=10)
    load_ckpt(ckpt, net)
    net.eval()
    return net


def read_image(path, ckpt, expected=10):
    net = load_net(ckpt)
    best = None
    for rot, mode in itertools.product(ROTS, MODES):
        p = rotate(path, rot)
        try:
            rows = rows_for_mode(p, mode, expected=expected)
        except Exception:
            continue
        if not rows:
            continue
        tens = [r for r in rows if len(r["crops"]) == expected]
        cand_rows = tens or rows
        read, conf = score(net, cand_rows)
        key = (len(tens), conf)
        if best is None or key > best["key"]:
            best = {"key": key, "rot": rot, "mode": mode, "rows": cand_rows,
                    "read": read, "conf": conf}
        if len(tens) and conf > 0.90:
            break
    return best


def describe(read, top=2):
    lines = []
    for r in read:
        digits = []
        for i, (probs, ch) in enumerate(zip(r["probs"], r["pred"])):
            order = probs.argsort()[::-1]
            first, second = int(order[0]), int(order[1])
            digits.append({"pos": i + 1, "digit": int(ch),
                           "p": round(float(probs[first]), 3),
                           "runner": second, "p_runner": round(float(probs[second]), 3),
                           "margin": round(float(probs[first] - probs[second]), 3)})
        lines.append(digits)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", default=str(MODELS_DIR / "ft2_page_04.jpg.pt"),
                    help="fine-tuned writer model")
    ap.add_argument("--second", default=str(MODELS_DIR / "ft2_page_03.jpg.pt"),
                    help="second fine-tuned model, for agreement only")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    path = args.image
    if not Path(path).exists():
        raise SystemExit(f"no such image: {path}")

    main_run = read_image(path, args.ckpt)
    if main_run is None:
        print("could not find any row of digits in this image")
        return

    second = None
    if Path(args.second).exists():
        second = read_image(path, args.second)

    out = {"image": str(path), "mode": main_run["mode"], "rotation": main_run["rot"],
           "rows": []}
    for idx, digits in enumerate(describe(main_run["read"])):
        row = {"row": idx + 1, "digits": digits,
               "string": "".join(str(d["digit"]) for d in digits)}
        if second and idx < len(second["read"]):
            row["second_model"] = second["read"][idx]["pred"]
            row["agree"] = row["string"] == "".join(map(str, row["second_model"]))
        out["rows"].append(row)

    if args.json:
        print(json.dumps(out, indent=1))
        return

    print(f"image {Path(path).name}   ink mode {main_run['mode']}   rotation {main_run['rot']}")
    for row in out["rows"]:
        print(f"\nrow {row['row']}:  {row['string']}")
        for d in row["digits"]:
            flag = "  <- unsure" if d["margin"] < 0.35 or d["p"] < 0.70 else ""
            print(f"  pos {d['pos']:>2}  {d['digit']}  p={d['p']:.2f}   "
                  f"next {d['runner']} p={d['p_runner']:.2f}   margin {d['margin']:.2f}{flag}")
        if "second_model" in row:
            print(f"  second model: {''.join(map(str, row['second_model']))}   "
                  f"agree: {row['agree']}")


if __name__ == "__main__":
    main()
