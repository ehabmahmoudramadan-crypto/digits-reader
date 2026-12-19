"""
A model of one writer's hand from many photographed pages, with a whole page held out.

Convention (no manual labelling): every line of every page is the pattern 0123456789.
Pages come from `samples/pages/*.jpg` plus the sheets already described in
`samples/real_ground_truth.json` (those may carry explicit numbers).

    python3 -m src.train_writer_pages --holdout-page 2 --variants 120 --epochs 4

The held-out page is never used as a training source; it is the honest test.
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
from src.models import CustomCNN  # noqa: E402
from src.preprocess import preprocess_page  # noqa: E402
from src.train_writer_model import (augment_one, cells_forced, page_ink,  # noqa: E402
                                    ROTS)
from src.page import (filter_ink_components, remove_border_blobs, remove_ruling_lines,  # noqa: E402
                      split_lines)
from src.preprocess import calibrate_stroke, normalize_digit  # noqa: E402

PATTERN = "0123456789"


def page_images() -> list[tuple[Path, list[str] | None]]:
    """(path, explicit line numbers or None -> use the fixed pattern)."""
    pages = [(p, None) for p in sorted((SAMPLES_DIR / "pages").glob("*"))
             if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    gt_path = SAMPLES_DIR / "real_ground_truth.json"
    if gt_path.exists():
        for item in json.loads(gt_path.read_text(encoding="utf-8"))["photos"]:
            p = SAMPLES_DIR / "real" / item["file"]
            if p.exists():
                pages.append((p, item.get("numbers")))
    return pages


def read_page(photo: Path, digits_per_line: int = 10, min_line_height: int = 30,
              forced_rotation: str = "auto"):
    """Return (lines, meta): each line is a list of normalised digit crops."""
    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    best = None
    for mode in ("colour", "gray"):
        st = preprocess_page(img, ink_mode=mode)
        ink = filter_ink_components(remove_border_blobs(remove_ruling_lines(st["deskewed"])))
        if int((ink > 0).sum()) < 500:
            continue
        for rot_name, code in ROTS.items():
            if forced_rotation != "auto" and rot_name != forced_rotation:
                continue
            rot = ink if code is None else cv2.rotate(ink, code)
            bands = [b for b in split_lines(rot) if (b[1] - b[0] + 1) > min_line_height]
            if not bands:
                continue
            good, lines, skews = 0, [], []
            for y0, y1 in bands:
                band = rot[y0:y1 + 1]
                cells = cells_forced(band, digits_per_line)
                crops = []
                for s, e in cells:
                    sub = band[:, max(0, s - 2):e + 3]
                    ys, xs = np.nonzero(sub)
                    if len(ys) < 6:
                        continue
                    crops.append(calibrate_stroke(
                        normalize_digit(sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1])))
                if len(crops) == digits_per_line:
                    good += 1
                    lines.append(crops)
            for y0, y1 in bands:
                band = (rot[y0:y1 + 1] > 0).astype(np.float32)
                tot = float(band.sum())
                if tot < 50:
                    continue
                ys = np.arange(band.shape[0])[:, None]
                skews.append(float((band * ys).sum() / tot) / band.shape[0] - 0.5)
            # digits sit ON the ruled line, so the ink centroid falls below the band centre in
            # the correct orientation; this breaks the tie between 90 cw and 90 ccw
            skew = float(np.mean(skews)) if skews else 0.0
            score = (good, round(skew, 4))
            if good and (best is None or score > best[0]):
                best = (score, mode, rot_name, lines, len(bands))
    if best is None:
        return [], {"ink_mode": None, "rotation": None, "lines_found": 0}
    score, mode, rot_name, lines, n_bands = best
    return lines, {"ink_mode": mode, "rotation": rot_name, "lines_found": n_bands,
                   "usable_lines": len(lines), "baseline_skew": score[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-page", type=int, default=0,
                    help="1-based page index to hold out (0 = last page)")
    ap.add_argument("--variants", type=int, default=120, help="augmented copies per stroke")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--ahdd", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-minutes", type=float, default=13.0, help="wall-clock budget")
    ap.add_argument("--rotation", default="auto",
                    help="auto, or force 0 / 90_cw / 90_ccw / 180 (use 0 when pages are upright)")
    ap.add_argument("--reversed-labels", action="store_true",
                    help="pattern written right-to-left: leftmost cell is 9")
    ap.add_argument("--out", default=str(MODELS_DIR / "custom_cnn_writer_pages.pt"))
    args = ap.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    t_start = time.time()

    pages = page_images()
    if not pages:
        print("no pages found: put photos in samples/pages/")
        return
    parsed = []
    for p, numbers in pages:
        lines, meta = read_page(p, forced_rotation=args.rotation)
        print(f"{p.name}: {meta['lines_found']} lines detected, {len(lines)} usable "
              f"({meta['ink_mode']}, {meta['rotation']})", flush=True)
        parsed.append({"file": p.name, "lines": lines, "meta": meta, "numbers": numbers})
    usable = [p for p in parsed if p["lines"]]
    if len(usable) < 2:
        print("need at least two pages with usable lines to hold one out")
        return
    hold_idx = (args.holdout_page - 1) if args.holdout_page else (len(usable) - 1)
    hold_idx = max(0, min(hold_idx, len(usable) - 1))
    hold = usable[hold_idx]
    print(f"held-out page: {hold['file']} ({len(hold['lines'])} lines) - never used for training")

    def truth_for(page: dict, index: int) -> list[int]:
        nums = page.get("numbers")
        if nums and index < len(nums):
            return [int(c) for c in nums[index]]
        pat = PATTERN[::-1] if args.reversed_labels else PATTERN
        return [int(c) for c in pat]

    sources = []
    for page in usable:
        if page is hold:
            continue
        for i, line in enumerate(page["lines"]):
            sources.extend(zip(line, truth_for(page, i)))
    print(f"training strokes: {len(sources)} from {len(usable) - 1} pages", flush=True)

    xs, ys = [], []
    for crop, label in sources:
        xs.append(crop)
        ys.append(label)
        for _ in range(args.variants):
            xs.append(augment_one(crop, rng))
            ys.append(label)
    x_aug = np.stack(xs)
    y_aug = np.array(ys)
    print(f"augmented set: {len(y_aug):,} images ({time.time() - t_start:.0f}s)", flush=True)

    ahdd = np.load(DATA_PROC / "train.npz")
    idx = rng.permutation(len(ahdd["y"]))[: args.ahdd]
    x_all = np.concatenate([x_aug, ahdd["x"][idx]])
    y_all = np.concatenate([y_aug, ahdd["y"][idx]])

    net = CustomCNN(num_classes=10)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss()
    xb_all = ((x_all.astype(np.float32) / 255.0) - 0.1307) / 0.3081
    loader = DataLoader(TensorDataset(torch.from_numpy(xb_all)[:, None],
                                      torch.from_numpy(y_all).long()),
                        batch_size=128, shuffle=True)
    deadline = t_start + args.max_minutes * 60
    for ep in range(1, args.epochs + 1):
        if time.time() > deadline:
            print(f"  stopping before epoch {ep}: wall-clock budget reached")
            break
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
        print(f"  epoch {ep}/{args.epochs}: loss {tot / n:.3f} acc {cor / n:.3f} "
              f"({time.time() - t_start:.0f}s)", flush=True)

    net.eval()
    from src.finetune_real import classify
    rows, digits_ok, digits_n, exact = [], 0, 0, 0
    for i, line in enumerate(hold["lines"]):
        pred, conf = classify(net, line)
        truth = truth_for(hold, i)
        hit = sum(int(a == b) for a, b in zip(pred, truth))
        digits_ok += hit
        digits_n += len(truth)
        exact += int(pred == truth)
        rows.append({"line": i + 1, "truth": "".join(map(str, truth)),
                     "pred": "".join(map(str, pred)),
                     "digits_correct": hit, "exact": pred == truth,
                     "mean_confidence": round(float(np.mean(conf)), 4)})
        print(f"  held-out line {i + 1}: {''.join(map(str, pred))} vs "
              f"{''.join(map(str, truth))} ({hit}/{len(truth)})")

    acc = digits_ok / max(1, digits_n)
    print(f"HELD-OUT PAGE {hold['file']}: digit accuracy {acc:.1%}, "
          f"full lines correct {exact}/{len(hold['lines'])}")
    torch.save({"model_state": net.state_dict(), "arch": "custom_cnn", "num_classes": 10,
                "input_size": 28, "val_acc": 0.0, "epoch": 0,
                "finetuned_on": f"writer pages, {len(sources)} strokes"}, args.out)
    result = {"output": args.out, "pages": [p["file"] for p in usable],
              "held_out_page": hold["file"], "training_strokes": len(sources),
              "variants": args.variants, "augmented_images": int(len(y_aug)),
              "ahdd_images": args.ahdd, "epochs_run": ep,
              "seconds": round(time.time() - t_start, 1),
              "held_out": {"digit_accuracy": round(acc, 4),
                           "lines_correct": exact, "lines_total": len(hold["lines"]),
                           "rows": rows},
              "note": ("Every page follows the fixed pattern 0123456789 per line, so labels are "
                       "automatic. One whole page was never used as a training source; the "
                       "numbers above are on that unseen page.")}
    (REPORT_DIR / "writer_pages.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    print("wrote report/writer_pages.json")


if __name__ == "__main__":
    main()
