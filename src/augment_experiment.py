"""Augmentation study for the writer model.

Compares, on the same held-out-page protocol:
  aug : real harvested digits + AHDD, each expanded with geometric augmentation
        (rotation +-15, shear, scale, stroke thickness, small elastic + perspective)
  dup : exactly the same number of samples, produced by plain duplication (no geometry),
        which isolates "more samples" from "more variety"

    python3 -m src.augment_experiment --folds 3,4,5 --variants 15 --epochs 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.config import DATA_PROC, SAMPLES_DIR, SEED
from src.harvest_rows import harvest, label_rows, load_ink
from src.models import CustomCNN
from src.page import split_cells  # noqa: F401  (kept for parity with the harvester)

REPORT = Path("report") / "aug_experiment.json"


# ---------------------------------------------------------------- augmentation
def _elastic(img: np.ndarray, rng, alpha: float = 2.0) -> np.ndarray:
    h, w = img.shape[:2]
    small = (4, 4)
    dx = rng.uniform(-1, 1, small).astype(np.float32) * alpha
    dy = rng.uniform(-1, 1, small).astype(np.float32) * alpha
    dx = cv2.resize(dx, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(dy, (w, h), interpolation=cv2.INTER_CUBIC)
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    mapx = (xx + dx).astype(np.float32)
    mapy = (yy + dy).astype(np.float32)
    return cv2.remap(img, mapx, mapy, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _perspective(img: np.ndarray, rng, jitter: float = 0.08) -> np.ndarray:
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src + rng.uniform(-jitter, jitter, src.shape).astype(np.float32) * np.float32([w, h])).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def augment(img: np.ndarray, rng, max_rot: float = 15.0) -> np.ndarray:
    """One augmented copy of a 28x28 ink-on-black crop."""
    out = img.copy()
    h, w = out.shape[:2]
    angle = rng.uniform(-max_rot, max_rot)
    scale = rng.uniform(0.75, 1.35)
    shear = rng.uniform(-0.2, 0.2)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[0, 1] += shear
    m[0, 2] += rng.uniform(-2.5, 2.5)
    m[1, 2] += rng.uniform(-2.5, 2.5)
    out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if rng.random() < 0.5:
        out = _elastic(out, rng, alpha=rng.uniform(0.5, 2.0))
    if rng.random() < 0.4:
        out = _perspective(out, rng, jitter=rng.uniform(0.02, 0.08))
    # stroke thickness
    p = rng.random()
    if p < 0.35:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8), iterations=1)
    elif p < 0.7:
        out = cv2.erode(out, np.ones((2, 2), np.uint8), iterations=1)
    return out


def duplicate(img: np.ndarray, rng) -> np.ndarray:
    """Control: no geometric change at all."""
    return img.copy()


# ---------------------------------------------------------------- data
def load_pages():
    specs = []
    for p in sorted((SAMPLES_DIR / "pages").glob("*.jpg")):
        if p.stem in ("page_06", "page_07", "page_08", "page_09"):   # 06 rows merge; 07 collected later; 08/09 zero/one pages
            continue
        specs.append((p, "desc" if p.stem == "page_05" else "pattern"))
    gt = json.loads((SAMPLES_DIR / "real_ground_truth.json").read_text(encoding="utf-8"))
    for item in gt["photos"]:
        p = SAMPLES_DIR / "real" / item["file"]
        if p.exists():
            specs.append((p, item["numbers"]))
    pages = []
    for spec in specs:
        p = spec[0]
        rots = ("0",) if p.parent.name == "pages" else ("0", "90_ccw", "90_cw")
        res = harvest(p, "9876543210", rots)
        if isinstance(spec[1], str):
            label_rows(res["rows"], spec[1], None)
        else:
            label_rows(res["rows"], "list", spec[1])
        pages.append(res)
    return pages


def load_extras(photo: Path):
    """page_08: columns of 1s and columns of 0s. Classify per column (every glyph in a column is
    the same digit), then crop every component. Returns [(crop, label)] plus counts."""
    from src.preprocess import calibrate_stroke, normalize_digit
    ink = load_ink(photo, "colour")
    n, _, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    comps = [[int(v) for v in st[i]] for i in range(1, n) if st[i, 4] >= 6]
    if not comps:
        return [], {}
    comps.sort(key=lambda c: c[0])
    cols, cur = [], [comps[0]]
    for c in comps[1:]:
        if c[0] - cur[-1][0] > 45:
            cols.append(cur)
            cur = [c]
        else:
            cur.append(c)
    cols.append(cur)
    out, rejected, n_one, n_zero = [], 0, 0, 0
    for col in cols:
        med = float(np.median([c[4] for c in col]))
        is_one = med >= 150
        for x, y, w, h, a in col:
            if is_one and (h < 24 or a < 100):
                rejected += 1
                continue
            if (not is_one) and (a < 10 or h > 22):
                rejected += 1
                continue
            sub = ink[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3]
            ys, xs = np.nonzero(sub)
            if len(ys) < 6:
                rejected += 1
                continue
            crop = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            out.append((calibrate_stroke(normalize_digit(crop)), 1 if is_one else 0))
            n_one += 1 if is_one else 0
            n_zero += 0 if is_one else 1
    return out, {"ones": n_one, "zeros": n_zero, "rejected": rejected, "columns": len(cols)}


def load_zero_page(photo: Path):
    """A page of nothing but zeros: every ink component is one zero."""
    from src.preprocess import calibrate_stroke, normalize_digit
    ink = load_ink(photo, "colour")
    n, _, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out, rejected = [], 0
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if a < 12 or h > 45 or h < 6:
            rejected += 1
            continue
        sub = ink[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3]
        ys, xs = np.nonzero(sub)
        if len(ys) < 8:
            rejected += 1
            continue
        crop = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out.append((calibrate_stroke(normalize_digit(crop)), 0))
    return out, {"zeros": len(out), "rejected": rejected, "components": n - 1}


def build(rows, variant, rng, n_aug, ahdd_n, ahdd_aug, kind, extras=None):
    xs, ys = [], []
    for row in rows:
        for crop, lab in zip(row["crops"], row["label"]):
            xs.append(crop)
            ys.append(lab)
            for _ in range(n_aug):
                xs.append(variant(crop, rng))
                ys.append(lab)
    for crop, lab in (extras or []):
        xs.append(crop)
        ys.append(lab)
        for _ in range(n_aug):
            xs.append(variant(crop, rng))
            ys.append(lab)
    data = np.load(DATA_PROC / "train.npz")
    idx = rng.permutation(len(data["y"]))[:ahdd_n]
    for x, y in zip(data["x"][idx], data["y"][idx]):
        xs.append(x)
        ys.append(int(y))
        for _ in range(ahdd_aug):
            xs.append(variant(x, rng))
            ys.append(int(y))
    return np.stack(xs), np.array(ys)


def train(x_all, y_all, epochs, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    xb = torch.from_numpy(((x_all.astype(np.float32) / 255.0) - 0.1307) / 0.3081).unsqueeze(1)
    yb = torch.from_numpy(y_all.astype(np.int64))
    net = CustomCNN(num_classes=10)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.CrossEntropyLoss()
    n = len(yb)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = crit(net(xb[b]), yb[b])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net


def evaluate(net, page):
    per_class = {d: [0, 0] for d in range(10)}
    rows_out = []
    with torch.no_grad():
        for row in page["rows"]:
            if len(row["crops"]) != 10:
                continue
            t = torch.from_numpy(
                ((np.stack(row["crops"]).astype(np.float32) / 255.0) - 0.1307) / 0.3081
            ).unsqueeze(1)
            pred = net(t).argmax(1).tolist()
            truth = row["label"]
            for p, tr in zip(pred, truth):
                per_class[tr][1] += 1
                per_class[tr][0] += int(p == tr)
            rows_out.append({"pred": "".join(map(str, pred)), "truth": "".join(map(str, truth)),
                             "correct": sum(int(p == t_) for p, t_ in zip(pred, truth))})
    total = sum(v[1] for v in per_class.values())
    acc = sum(v[0] for v in per_class.values()) / max(1, total)
    exact = sum(r["pred"] == r["truth"] for r in rows_out)
    return {"digit_accuracy": round(acc, 4), "lines_correct": exact, "lines_total": len(rows_out),
            "per_class": {str(d): {"correct": v[0], "total": v[1]} for d, v in per_class.items()},
            "rows": rows_out}


def evaluate_crops(net, extras):
    """Per-class accuracy on the zero/one page (crops never used for training)."""
    stats = {0: [0, 0], 1: [0, 0]}
    with torch.no_grad():
        for crop, lab in extras:
            t = torch.from_numpy(
                ((crop.astype(np.float32)[None, :, :] / 255.0) - 0.1307) / 0.3081
            ).unsqueeze(0)
            pred = int(net(t).argmax(1).item())
            stats[lab][1] += 1
            stats[lab][0] += int(pred == lab)
    return {("zero" if k == 0 else "one"): {"correct": v[0], "total": v[1]} for k, v in stats.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="3,4,5,1,2")
    ap.add_argument("--variants", type=int, default=15)
    ap.add_argument("--ahdd", type=int, default=2000)
    ap.add_argument("--ahdd-aug", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=100.0)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    pages = load_pages()
    counts = {d: 0 for d in range(10)}
    for page in pages:
        for row in page["rows"]:
            for lab in row["label"]:
                counts[lab] += 1
    print("real digits per class:", counts, "total", sum(counts.values()), flush=True)

    zero_pages = {}
    for name, loader in (("page_08", load_extras), ("page_09", load_zero_page)):
        ph = SAMPLES_DIR / "pages" / f"{name}.jpg"
        if ph.exists():
            zero_pages[name] = loader(ph)
    extras = [c for ex, _ in zero_pages.values() for c in ex]
    print("zero pages:", {k: v[1] for k, v in zero_pages.items()}, flush=True)

    out = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    out["zero_pages"] = {k: v[1] for k, v in zero_pages.items()}
    out["real_per_class"] = counts
    out["real_total"] = int(sum(counts.values()))
    out["pages"] = [{"file": pg["file"], "rows": len(pg["rows"]), **pg["meta"]} for pg in pages]
    out["variants"] = args.variants
    out["ahdd"] = args.ahdd
    out["ahdd_aug"] = args.ahdd_aug
    out.setdefault("folds", {})

    for fold in [int(x) for x in args.folds.split(",") if x.strip()]:
        if time.time() - t0 > args.seconds:
            print("time budget reached, stopping", flush=True)
            break
        idx = fold - 1
        if idx < 0 or idx >= len(pages):
            continue
        hold = pages[idx]
        train_rows = [r for i, p in enumerate(pages) if i != idx for r in p["rows"]]
        name = hold["file"]
        out["folds"].setdefault(name, {})
        for cond, fn, n_aug, a_aug in (("aug", augment, args.variants, args.ahdd_aug),
                                       ("dup", duplicate, args.variants, args.ahdd_aug)):
            if cond in out["folds"][name]:
                continue
            if time.time() - t0 > args.seconds:
                break
            x, y = build(train_rows, fn, rng, n_aug, args.ahdd, a_aug, cond, extras)
            net = train(x, y, args.epochs, SEED)
            res = evaluate(net, hold)
            res["train_images"] = int(len(y))
            out["folds"][name][cond] = res
            print(f"{name} [{cond}] n={len(y):,} acc={res['digit_accuracy']*100:.1f}% "
                  f"lines {res['lines_correct']}/{res['lines_total']} "
                  f"zero {res['per_class']['0']}", flush=True)
            REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for zname, (zcrops, _) in zero_pages.items():
        for cond, fn in (("aug", augment), ("dup", duplicate)):
            if time.time() - t0 > args.seconds + 70:
                break
            key = f"zeroeval_{zname}"
            if cond in out.get(key, {}):
                continue
            x, y = build([r for p in pages for r in p["rows"]], fn, rng,
                         args.variants, args.ahdd, args.ahdd_aug, cond, None)
            net = train(x, y, args.epochs, SEED)
            res = evaluate_crops(net, zcrops)
            out.setdefault(key, {})[cond] = {"train_images": int(len(y)), **res}
            print(f"{zname} [{cond}] n={len(y):,} {res}", flush=True)
            REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("saved", REPORT, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
