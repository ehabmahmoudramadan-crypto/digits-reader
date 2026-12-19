"""
A model of ONE writer's hand, built from his own strokes.

1. every line of both labelled sheets is forced to the known number of cells and labelled;
2. each crop is expanded into hundreds of variants (rotation, scale, shear, elastic, stroke
   width, blur, noise, brightness) so a handful of real strokes becomes a training set;
3. a small CNN is trained from scratch on that set plus a slice of AHDD (so it keeps the general
   shapes), with one whole line held out and never used as a source;
4. the held-out line is scored before and after.

python3 -m src.train_writer_model --epochs 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROC, MODELS_DIR, REPORT_DIR, SAMPLES_DIR, SEED  # noqa: E402
from src.finetune_real import classify  # noqa: E402
from src.models import CustomCNN  # noqa: E402
from src.page import (filter_ink_components, remove_border_blobs, remove_ruling_lines,  # noqa: E402
                      split_cells, split_lines)
from src.preprocess import calibrate_stroke, normalize_digit, preprocess_page  # noqa: E402

ROTS = {"90_cw": cv2.ROTATE_90_CLOCKWISE, "90_ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "0": None, "180": cv2.ROTATE_180}


def page_ink(photo: Path, ink_mode: str = "colour") -> np.ndarray:
    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    st = preprocess_page(img, ink_mode=ink_mode)
    return filter_ink_components(remove_border_blobs(remove_ruling_lines(st["deskewed"])))


def cells_forced(band: np.ndarray, n: int) -> list[tuple[int, int]]:
    cells = list(split_cells(band, rel_threshold=0.06, merge_gap_frac=0.05))
    while len(cells) > n and len(cells) > 1:
        gaps = [cells[i + 1][0] - cells[i][1] for i in range(len(cells) - 1)]
        i = int(np.argmin(gaps))
        cells[i] = (cells[i][0], cells[i + 1][1])
        del cells[i + 1]
    return cells


def line_crops(ink: np.ndarray, rotation: str, n_lines: int, digits_per_line: int):
    rot = ink if ROTS[rotation] is None else cv2.rotate(ink, ROTS[rotation])
    bands = [b for b in split_lines(rot) if (b[1] - b[0] + 1) > 30]
    if len(bands) > n_lines:                      # keep the tallest bands (the real lines)
        bands = sorted(sorted(bands, key=lambda b: -(b[1] - b[0]))[:n_lines])
    out = []
    for y0, y1 in bands:
        band = rot[y0:y1 + 1]
        crops = []
        for s, e in cells_forced(band, digits_per_line):
            sub = band[:, max(0, s - 2):e + 3]
            ys, xs = np.nonzero(sub)
            if len(ys) < 6:
                continue
            crop = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            crops.append(calibrate_stroke(normalize_digit(crop)))
        out.append(crops)
    return out


def augment_one(norm: np.ndarray, rng) -> np.ndarray:
    h = w = norm.shape[0]
    angle = rng.uniform(-20, 20)
    scale = rng.uniform(0.7, 1.4)
    shear = rng.uniform(-0.25, 0.25)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[0, 1] += shear
    m[0, 2] += rng.uniform(-3, 3)
    m[1, 2] += rng.uniform(-3, 3)
    out = cv2.warpAffine(norm, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if rng.random() < 0.35:                       # elastic wobble
        dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.5) * 1.4
        dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.5) * 1.4
        xx, yy = np.meshgrid(np.arange(w), np.arange(h))
        out = cv2.remap(out, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32),
                        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0)
    r = rng.random()
    if r < 0.30:
        out = cv2.erode(out, np.ones((2, 2), np.uint8))
    elif r < 0.45:
        out = cv2.erode(cv2.erode(out, np.ones((2, 2), np.uint8)), np.ones((2, 2), np.uint8))
    elif r < 0.75:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8))
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.4:
        out = np.clip(out.astype(np.float32) + rng.normal(0, 12, out.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        out = np.clip(out.astype(np.float32) * rng.uniform(0.7, 1.3), 0, 255).astype(np.uint8)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=3, help="line of photo 1 held out (1-based)")
    ap.add_argument("--variants", type=int, default=250, help="augmented variants per source crop")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--ahdd", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default=str(MODELS_DIR / "custom_cnn_writer.pt"))
    args = ap.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)

    gt = json.loads((SAMPLES_DIR / "real_ground_truth.json").read_text(encoding="utf-8"))
    p1 = next(p for p in gt["photos"] if p["file"].startswith("photo_01"))
    p2 = next((p for p in gt["photos"] if p["file"].startswith("photo_02")), None)

    ink1 = page_ink(SAMPLES_DIR / "real" / p1["file"])
    lines1 = line_crops(ink1, p1.get("rotation", "90_ccw"), len(p1["numbers"]), 10)
    print(f"photo 1: {len(lines1)} lines, cells {[len(l) for l in lines1]}")

    sources, hold = [], None
    for i, crops in enumerate(lines1):
        truth = [int(c) for c in p1["numbers"][i]]
        if len(crops) != len(truth):
            print(f"  line {i + 1}: {len(crops)} cells vs {len(truth)} digits -> skipped")
            continue
        if i + 1 == args.holdout:
            hold = {"line": i + 1, "truth": p1["numbers"][i], "crops": crops}
            continue
        sources.extend(zip(crops, truth))

    if p2:
        ink2 = page_ink(SAMPLES_DIR / "real" / p2["file"], ink_mode="gray")
        best = None
        for rot in ("90_ccw", "90_cw", "0", "180"):
            lines2 = line_crops(ink2, rot, len(p2["numbers"]), 10)
            ok = sum(1 for l in lines2 if len(l) == 10)
            if ok and (best is None or ok > best[0]):
                best = (ok, rot, lines2)
        if best:
            ok, rot, lines2 = best
            print(f"photo 2: rotation {rot}, {ok} lines with 10 cells")
            for crops in lines2:
                if len(crops) == 10:
                    sources.extend(zip(crops, [int(c) for c in "0123456789"]))
        else:
            print("photo 2: no usable lines")

    print(f"source crops: {len(sources)} "
          f"(classes {sorted({l for _, l in sources})})")
    if hold is None or not sources:
        print("nothing to train on")
        return

    net_before = CustomCNN(num_classes=10)
    ck = torch.load(MODELS_DIR / "custom_cnn.pt", map_location="cpu", weights_only=False)
    net_before.load_state_dict(ck["model_state"])
    net_before.eval()
    before_pred, _ = classify(net_before, hold["crops"])
    truth = [int(c) for c in hold["truth"]]
    before_digit = float(np.mean([a == b for a, b in zip(before_pred, truth)])) \
        if len(before_pred) == len(truth) else 0.0
    print(f"BEFORE held-out line {hold['line']}: {''.join(map(str, before_pred))} vs "
          f"{hold['truth']} (digit {before_digit:.0%})", flush=True)

    t0 = time.time()
    xs, ys = [], []
    for crop, label in sources:
        xs.append(crop)
        ys.append(label)
        for _ in range(args.variants):
            xs.append(augment_one(crop, rng))
            ys.append(label)
    x_aug = np.stack(xs)
    y_aug = np.array(ys)
    print(f"augmented writer set: {len(y_aug)} images in {time.time() - t0:.0f}s", flush=True)

    ahdd = np.load(DATA_PROC / "train.npz")
    idx = rng.permutation(len(ahdd["y"]))[: args.ahdd]
    x_all = np.concatenate([x_aug, ahdd["x"][idx]])
    y_all = np.concatenate([y_aug, ahdd["y"][idx]])
    print(f"training set: {len(y_all)} images (writer {len(y_aug)} + AHDD {args.ahdd})", flush=True)

    net = CustomCNN(num_classes=10)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss()
    xb_all = ((x_all.astype(np.float32) / 255.0) - 0.1307) / 0.3081
    loader = DataLoader(TensorDataset(torch.from_numpy(xb_all)[:, None],
                                      torch.from_numpy(y_all).long()),
                        batch_size=128, shuffle=True)
    for ep in range(1, args.epochs + 1):
        net.train()
        tot, cor, n = 0.0, 0, 0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            out = net(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            cor += (out.argmax(1) == yb).sum().item()
            n += len(yb)
        sched.step()
        print(f"  epoch {ep}/{args.epochs}: loss {tot / n:.3f} acc {cor / n:.3f}", flush=True)

    net.eval()
    after_pred, after_conf = classify(net, hold["crops"])
    after_digit = float(np.mean([a == b for a, b in zip(after_pred, truth)])) \
        if len(after_pred) == len(truth) else 0.0
    print(f"AFTER  held-out line {hold['line']}: {''.join(map(str, after_pred))} vs "
          f"{hold['truth']} (digit {after_digit:.0%})")

    torch.save({"model_state": net.state_dict(), "arch": "custom_cnn", "num_classes": 10,
                "input_size": 28, "val_acc": 0.0, "epoch": 0,
                "finetuned_on": f"writer model from {len(sources)} strokes"}, args.out)
    result = {"output": args.out, "source_crops": len(sources), "variants": args.variants,
              "augmented_images": int(len(y_aug)), "ahdd_images": args.ahdd,
              "epochs": args.epochs, "lr": args.lr,
              "holdout": {"line": hold["line"], "truth": hold["truth"],
                          "before": "".join(map(str, before_pred)),
                          "before_digit_accuracy": round(before_digit, 4),
                          "after": "".join(map(str, after_pred)),
                          "after_digit_accuracy": round(after_digit, 4),
                          "after_confidences": after_conf,
                          "exact": bool(after_pred == truth)},
              "note": ("A per-writer model: his own strokes, expanded by augmentation, plus a "
                       "slice of AHDD, with one whole line held out and never used as a source.")}
    (REPORT_DIR / "writer_model.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    print("wrote report/writer_model.json")


if __name__ == "__main__":
    main()
