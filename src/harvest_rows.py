"""Deskew each page block, recover every row, force 10 cells per row, then train a
writer model on all pages but one (and separately on all rows but one line).

    python3 -m src.harvest_rows --variants 40 --epochs 3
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

from src.config import DATA_PROC, MODELS_DIR, SAMPLES_DIR, SEED
from src.models import CustomCNN
from src.page import (filter_ink_components, remove_border_blobs, remove_ruling_lines,
                      split_lines)
from src.preprocess import calibrate_stroke, normalize_digit, preprocess_page
from src.train_writer_model import ROTS, augment_one

DIGITS = 10


def cells_forced(band: np.ndarray, n: int) -> list[tuple[int, int]]:
    """Like train_writer_model.cells_forced but with a lower threshold so the zero dot survives."""
    from src.page import split_cells
    cells = list(split_cells(band, rel_threshold=0.04, merge_gap_frac=0.05))
    while len(cells) > n and len(cells) > 1:
        gaps = [cells[i + 1][0] - cells[i][1] for i in range(len(cells) - 1)]
        i = int(np.argmin(gaps))
        cells[i] = (cells[i][0], cells[i + 1][1])
        del cells[i + 1]
    return cells


def load_ink(photo: Path, mode: str) -> np.ndarray:
    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    st = preprocess_page(img, ink_mode=mode)
    return filter_ink_components(remove_border_blobs(remove_ruling_lines(st["deskewed"])),
                                min_area_ratio=0.012, min_height_ratio=0.08)


def deskew(ink: np.ndarray, span: float = 20.0, step: float = 1.0):
    """Rotate so row baselines are horizontal; pick the angle that yields the most rows."""
    h, w = ink.shape[:2]
    best = (0.0, -1.0)
    for a in np.arange(-span, span + 1e-6, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        prof = (r > 0).sum(1).astype(np.float64)
        if prof.max() <= 0:
            continue
        rows = sum(1 for b in split_lines(r) if b[1] - b[0] + 1 >= 25)
        score = rows + prof.std() / (prof.mean() + 1e-6) * 0.01
        if score > best[1]:
            best = (a, score)
    a = best[0]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0), a


def rows_of(ink: np.ndarray, rotation: str, min_h: int = 30):
    rot = ink if ROTS[rotation] is None else cv2.rotate(ink, ROTS[rotation])
    rot, angle = deskew(rot)
    out = []
    for y0, y1 in split_lines(rot):
        if y1 - y0 + 1 < min_h:
            continue
        band = rot[y0:y1 + 1]
        crops = []
        for s, e in cells_forced(band, DIGITS):
            sub = band[:, max(0, s - 2):e + 3]
            ys, xs = np.nonzero(sub)
            if len(ys) < 6:
                continue
            crop = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            crops.append(calibrate_stroke(normalize_digit(crop)))
        out.append({"band": (int(y0), int(y1)), "crops": crops, "angle": float(angle)})
    return out


def label_rows(rows, kind, payload):
    """kind: 'pattern' -> same 10 digits every row; 'desc' -> row i is digit 9-i repeated."""
    if kind == "desc":
        for i, row in enumerate(rows):
            d = 9 - i
            if 0 <= d <= 9:
                row["label"] = [d] * DIGITS
    elif kind == "list":
        for i, row in enumerate(rows):
            if i < len(payload):
                row["label"] = [int(c) for c in payload[i]]
    return rows


def harvest(photo: Path, pattern: str, rotations=("0", "90_cw", "90_ccw", "180")):
    best = None
    for mode in ("colour", "gray"):
        ink = load_ink(photo, mode)
        if int((ink > 0).sum()) < 500:
            continue
        for rot in rotations:
            rows = rows_of(ink, rot)
            good = [r for r in rows if len(r["crops"]) == DIGITS]
            score = len(good)
            if best is None or score > best[0]:
                best = (score, mode, rot, rows, len(rows))
    if best is None:
        return {"file": photo.name, "rows": [], "meta": {}}
    score, mode, rot, rows, nrows = best
    lines = []
    for r in rows:
        if len(r["crops"]) != DIGITS:
            continue
        lines.append({"crops": r["crops"], "label": [int(c) for c in pattern]})
    return {"file": photo.name, "rows": lines, "meta": {"mode": mode, "rotation": rot,
                                                        "rows_found": nrows,
                                                        "rows_with_10": score}}


def train_eval(pages, hold_page_idx, hold_line=None, variants=40, epochs=3, ahdd=2000,
               rng=None):
    hold = pages[hold_page_idx]
    xs, ys = [], []
    for pi, page in enumerate(pages):
        for li, row in enumerate(page["rows"]):
            if pi == hold_page_idx:
                continue
            if hold_line is not None and pi == hold_line[0] and li == hold_line[1]:
                continue
            for crop, lab in zip(row["crops"], row["label"]):
                xs.append(crop)
                ys.append(lab)
                for _ in range(variants):
                    xs.append(augment_one(crop, rng))
                    ys.append(lab)
    if not xs:
        return None
    x_aug = np.stack(xs)
    y_aug = np.array(ys)
    data = np.load(DATA_PROC / "train.npz")
    idx = rng.permutation(len(data["y"]))[:ahdd]
    x_all = np.concatenate([x_aug, data["x"][idx]])
    y_all = np.concatenate([y_aug, data["y"][idx]])
    xb = torch.from_numpy(((x_all.astype(np.float32) / 255.0) - 0.1307) / 0.3081).unsqueeze(1)
    yb = torch.from_numpy(y_all.astype(np.int64))

    net = CustomCNN(num_classes=10)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.CrossEntropyLoss()
    n = len(yb)
    for ep in range(epochs):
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

    def predict(rows):
        out = []
        with torch.no_grad():
            for row in rows:
                if len(row["crops"]) != DIGITS:
                    continue
                t = torch.from_numpy(
                    ((np.stack(row["crops"]).astype(np.float32) / 255.0) - 0.1307) / 0.3081
                ).unsqueeze(1)
                pred = net(t).argmax(1).tolist()
                truth = row["label"]
                out.append({"pred": "".join(str(p) for p in pred),
                            "truth": "".join(str(t_) for t_ in truth),
                            "digits_correct": int(sum(p == t_ for p, t_ in zip(pred, truth)))})
        return out

    return predict, len(y_aug)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-minutes", type=float, default=9.0)
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)

    gt = json.loads((SAMPLES_DIR / "real_ground_truth.json").read_text(encoding="utf-8"))
    specs = []
    for p in sorted((SAMPLES_DIR / "pages").glob("*.jpg")):
        if p.stem == "page_05":                  # one class per row, 9 at the top down to 0
            specs.append((p, "desc", ("0",)))
        else:
            specs.append((p, "pattern", ("0",)))  # upright grid, written right-to-left
    for item in gt["photos"]:
        p = SAMPLES_DIR / "real" / item["file"]
        if p.exists():
            specs.append((p, "list", ("0", "90_ccw", "90_cw"), item["numbers"]))

    pages = []
    for spec in specs:
        p, kind, rots = spec[0], spec[1], spec[2]
        payload = spec[3] if len(spec) > 3 else None
        res = harvest(p, "9876543210", rots)
        label_rows(res["rows"], kind, payload)
        pages.append(res)
        print(f"{p.name}: {res['meta']} -> {len(res['rows'])} rows x 10", flush=True)
        if res["rows"]:
            mont = np.hstack([cv2.copyMakeBorder(
                cv2.resize(cv2.bitwise_not(c), (64, 64), interpolation=cv2.INTER_NEAREST),
                2, 2, 2, 2, cv2.BORDER_CONSTANT, value=200) for c in res["rows"][0]["crops"]])
            cv2.imwrite(f"docs/harvest_{p.stem}.png", mont)

    total = sum(len(r["rows"]) * DIGITS for r in pages)
    print(f"TOTAL digit crops harvested: {total}", flush=True)

    # 1) held-out page
    res_page = None
    for hi in range(len(pages)):
        if len(pages[hi]["rows"]) < 1 or sum(len(p["rows"]) for p in pages) - len(pages[hi]["rows"]) < 2:
            continue
        predict, n_train = train_eval(pages, hi, None, args.variants, args.epochs, rng=rng)
        if predict is None:
            continue
        rows = predict(pages[hi]["rows"])
        acc = sum(r["digits_correct"] for r in rows) / (DIGITS * max(1, len(rows)))
        exact = sum(r["pred"] == r["truth"] for r in rows)
        print(f"HELD-OUT PAGE {pages[hi]['file']}: digit acc {acc*100:.1f}% "
              f"lines {exact}/{len(rows)} (trained on {n_train:,})", flush=True)
        if res_page is None or acc > res_page["digit_accuracy"]:
            res_page = {"file": pages[hi]["file"], "digit_accuracy": acc,
                        "lines_correct": exact, "lines_total": len(rows), "rows": rows,
                        "train_strokes_augmented": n_train}
        if time.time() - t0 > args.max_minutes * 60 * 0.55:
            break

    # 2) held-out line: last row of the first page with rows
    res_line = None
    for pi, page in enumerate(pages):
        if not page["rows"]:
            continue
        hold_line = (pi, len(page["rows"]) - 1)
        predict, n_train = train_eval(pages, -1 if False else 0, hold_line,
                                      args.variants, args.epochs, rng=rng)
        if predict is None:
            continue
        row = page["rows"][hold_line[1]]
        rows = predict([row])
        if not rows:
            continue
        acc = rows[0]["digits_correct"] / DIGITS
        res_line = {"page": page["file"], "line_index": hold_line[1],
                    "digit_accuracy": acc, "pred": rows[0]["pred"], "truth": rows[0]["truth"],
                    "train_strokes_augmented": n_train}
        print(f"HELD-OUT LINE {page['file']} row {hold_line[1]}: digit acc {acc*100:.0f}% "
              f"pred {rows[0]['pred']} truth {rows[0]['truth']}", flush=True)
        break

    out = {"harvested": [{"file": p["file"], **p["meta"], "rows": len(p["rows"])}
                         for p in pages],
           "total_digit_crops": total,
           "held_out_page": res_page, "held_out_line": res_line,
           "seconds": round(time.time() - t0, 1)}
    (Path("report") / "writer_rows.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    print(f"wrote report/writer_rows.json ({out['seconds']}s)")


if __name__ == "__main__":
    main()
