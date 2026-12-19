"""
Harvest labelled crops from the student's own photographed sheets, fine-tune the custom CNN on
them while holding one line out completely, and report the held-out line before and after.

python3 -m src.finetune_real --photo photo_01_notebook_rox.jpg --holdout 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROC, MODELS_DIR, REPORT_DIR, SAMPLES_DIR, SEED  # noqa: E402
from src.dataset import DigitDataset  # noqa: E402
from src.models import CustomCNN  # noqa: E402
from src.page import (filter_ink_components, remove_border_blobs, remove_ruling_lines,  # noqa: E402
                      split_cells, split_lines)
from src.preprocess import calibrate_stroke, normalize_digit, preprocess_page  # noqa: E402


def page_lines(photo: Path, rotation: str = "auto", ink_mode: str = "colour") -> tuple[np.ndarray, list[dict]]:
    """Orient the page and return its lines with one crop per detected digit cell."""
    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    stages = preprocess_page(img, ink_mode=ink_mode)
    ink = filter_ink_components(remove_border_blobs(remove_ruling_lines(stages["deskewed"])))
    best = None
    options = {"90_cw": [(cv2.ROTATE_90_CLOCKWISE, "90_cw")],
               "90_ccw": [(cv2.ROTATE_90_COUNTERCLOCKWISE, "90_ccw")],
               "0": [(None, "0")], "180": [(cv2.ROTATE_180, "180")]}.get(
        rotation, [(cv2.ROTATE_90_CLOCKWISE, "90_cw"), (cv2.ROTATE_90_COUNTERCLOCKWISE, "90_ccw"),
                   (None, "0"), (cv2.ROTATE_180, "180")])
    for code, name in options:
        rot = ink if code is None else cv2.rotate(ink, code)
        bands = [b for b in split_lines(rot) if len(split_cells(rot[b[0]:b[1] + 1])) >= 5]
        if not bands:
            continue
        votes = 0
        for y0, y1 in bands:
            band = rot[y0:y1 + 1]
            cells = split_cells(band)
            areas = [int((band[:, max(0, s - 2):e + 3] > 0).sum()) for s, e in cells]
            if areas and areas[0] < areas[-1]:
                votes += 1
        score = (votes, len(bands))
        if best is None or score > best[0]:
            best = (score, rot, name, bands)
    if best is None:
        return ink, []
    _, rot, name, bands = best
    lines = []
    for y0, y1 in bands:
        band = rot[y0:y1 + 1, :]
        crops = []
        for s, e in split_cells(band):
            sub = band[:, max(0, s - 2):e + 3]
            ys, xs = np.nonzero(sub)
            if len(ys) == 0:
                continue
            crop = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            crops.append(calibrate_stroke(normalize_digit(crop)))
        lines.append({"y": (int(y0), int(y1)), "crops": crops})
    return rot, lines


def classify(net, crops):
    if not crops:
        return [], []
    tensors = [torch.from_numpy(((c.astype(np.float32) / 255.0) - 0.1307) / 0.3081)[None]
               for c in crops]
    xb = torch.stack(tensors)
    with torch.no_grad():
        p = torch.softmax(net(xb), dim=1)
    conf, pred = p.max(dim=1)
    return pred.tolist(), [round(float(c), 4) for c in conf]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", default="photo_01_notebook_rox.jpg")
    ap.add_argument("--gt", default=str(SAMPLES_DIR / "real_ground_truth.json"))
    ap.add_argument("--holdout", type=int, default=3, help="1-based line held out for testing")
    ap.add_argument("--base", default=str(MODELS_DIR / "custom_cnn_v2_stroke_aug.pt"))
    ap.add_argument("--out", default=str(MODELS_DIR / "custom_cnn_real.pt"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ahdd-per-epoch", type=int, default=400)
    ap.add_argument("--rotation", default="90_ccw",
                    help="page rotation: 90_ccw / 90_cw / 0 / 180 / auto")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    entry = next(p for p in gt["photos"] if p["file"] == args.photo)
    numbers = entry["numbers"]

    rot, lines = page_lines(SAMPLES_DIR / "real" / args.photo, args.rotation)
    print(f"{args.photo}: {len(lines)} lines, expected {len(numbers)}")
    for i, ln in enumerate(lines):
        truth = numbers[i] if i < len(numbers) else ""
        print(f"  line {i + 1}: {len(ln['crops'])} cells, truth {truth} "
              f"({'match' if len(ln['crops']) == len(truth) else 'count mismatch'})")

    net = CustomCNN(num_classes=10)
    ck = torch.load(args.base, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_state"])
    net.eval()

    hold = args.holdout - 1
    if hold >= len(lines) or len(lines[hold]["crops"]) != len(numbers[hold]):
        print("hold-out line cannot be scored (cell count mismatch) - aborting")
        return
    hold_crops = lines[hold]["crops"]
    hold_truth = [int(c) for c in numbers[hold]]
    before_pred, before_conf = classify(net, hold_crops)
    print(f"BEFORE line {hold + 1}: {''.join(map(str, before_pred))} vs {numbers[hold]} "
          f"-> {'correct' if before_pred == hold_truth else 'wrong'}")

    tx, ty = [], []
    for i, ln in enumerate(lines):
        if i == hold:
            continue
        truth = numbers[i] if i < len(numbers) else ""
        if len(ln["crops"]) != len(truth):
            continue
        for crop, ch in zip(ln["crops"], truth):
            tx.append(crop)
            ty.append(int(ch))
    print(f"training crops harvested: {len(tx)}")
    if not tx:
        return

    ahdd = np.load(DATA_PROC / "train.npz")
    rng = np.random.default_rng(SEED)
    tx = np.stack(tx)
    ty = np.array(ty)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss()
    net.train()
    for ep in range(1, args.epochs + 1):
        if args.ahdd_per_epoch > 0:
            idx = rng.permutation(len(ahdd["y"]))[: args.ahdd_per_epoch]
            mix_x = np.concatenate([tx, ahdd["x"][idx]])
            mix_y = np.concatenate([ty, ahdd["y"][idx]])
        else:
            mix_x, mix_y = tx, ty
        loader = DataLoader(DigitDataset(mix_x, mix_y, size=28, augment=True, seed=SEED + ep),
                            batch_size=64, shuffle=True)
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
        if ep % max(1, args.epochs // 6) == 0:
            print(f"  epoch {ep}: loss {tot / n:.3f} acc {cor / n:.3f}", flush=True)

    net.eval()
    after_pred, after_conf = classify(net, hold_crops)

    def digit_acc(pred, truth):
        return round(float(np.mean([a == b for a, b in zip(pred, truth)])), 4) \
            if len(pred) == len(truth) else 0.0

    before_digit = digit_acc(before_pred, hold_truth)
    after_digit = digit_acc(after_pred, hold_truth)
    print(f"AFTER  line {hold + 1}: {''.join(map(str, after_pred))} vs {numbers[hold]} "
          f"-> {'correct' if after_pred == hold_truth else 'wrong'} "
          f"(digit accuracy {before_digit:.0%} -> {after_digit:.0%})")
    train_correct = 0
    for i, ln in enumerate(lines):
        if i == hold or len(ln["crops"]) != len(numbers[i]):
            continue
        p, _ = classify(net, ln["crops"])
        train_correct += int(p == [int(c) for c in numbers[i]])
    print(f"lines seen in training read correctly: {train_correct}")

    torch.save({"model_state": net.state_dict(), "arch": "custom_cnn", "num_classes": 10,
                "input_size": 28, "val_acc": ck.get("val_acc", 0.0), "epoch": 0,
                "finetuned_on": f"{len(tx)} crops from {args.photo}"}, args.out)
    report = {
        "photo": args.photo, "base": args.base, "output": args.out,
        "lines_found": len(lines),
        "holdout": {"line": hold + 1, "truth": numbers[hold],
                    "before": "".join(map(str, before_pred)), "before_correct": before_pred == hold_truth,
                    "before_confidences": before_conf,
                    "after": "".join(map(str, after_pred)), "after_correct": after_pred == hold_truth,
                    "after_confidences": after_conf,
                    "before_digit_accuracy": before_digit, "after_digit_accuracy": after_digit},
        "train_crops": int(len(tx)), "epochs": args.epochs, "lr": args.lr,
        "ahdd_per_epoch": args.ahdd_per_epoch,
        "lines_seen_read_correctly": train_correct,
        "note": ("Fine-tuned only on the student's own labelled crops from the other lines plus a "
                 "small AHDD slice; the held-out line was never trained on. With this few samples "
                 "the result is a demonstration on one writer, not a general accuracy figure."),
    }
    (REPORT_DIR / "finetune_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    print("wrote report/finetune_report.json")


if __name__ == "__main__":
    main()
