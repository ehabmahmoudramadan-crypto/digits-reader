"""
Phase 1 done properly: the writer's own digits are added to the training set.

Every correctly segmented cell from the labelled sheets is labelled from the ground truth and
added to AHDD. One line is kept completely out of training and used as the unseen test. The
writer's crops are repeated (with fresh random augmentation each time) so a few dozen samples
carry real weight against 54,000, then the existing CNN is fine-tuned on the combined set.

python3 -m src.train_with_real --epochs 3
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
from src.finetune_real import classify, page_lines  # noqa: E402
from src.models import CustomCNN  # noqa: E402


def harvest(photo: str, rotation: str, numbers: list[str], keep_out: int | None,
            ink_mode: str = "colour"):
    _, lines = page_lines(SAMPLES_DIR / "real" / photo, rotation, ink_mode)
    train, hold = [], None
    for i, ln in enumerate(lines):
        if i >= len(numbers) or len(ln["crops"]) != len(numbers[i]):
            continue
        labelled = [(c, int(ch)) for c, ch in zip(ln["crops"], numbers[i])]
        if keep_out is not None and i == keep_out:
            hold = {"photo": photo, "line": i + 1, "truth": numbers[i], "crops": ln["crops"]}
        else:
            train.extend(labelled)
    return train, hold, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(MODELS_DIR / "custom_cnn_v2_stroke_aug.pt"))
    ap.add_argument("--out", default=str(MODELS_DIR / "custom_cnn_with_real.pt"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ahdd-per-epoch", type=int, default=2000)
    ap.add_argument("--repeat", type=int, default=25, help="copies of each real crop per epoch")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    gt = json.loads((SAMPLES_DIR / "real_ground_truth.json").read_text(encoding="utf-8"))
    p1 = next(p for p in gt["photos"] if p["file"].startswith("photo_01"))
    p2 = next((p for p in gt["photos"] if p["file"].startswith("photo_02")), None)

    train1, hold, lines1 = harvest("photo_01_notebook_rox.jpg", "90_ccw", p1["numbers"], keep_out=2)
    print(f"photo 1: {len(lines1)} lines, {len(train1)} training crops, hold-out line "
          f"{hold['line'] if hold else None} ({hold['truth'] if hold else '-'})")
    train2 = []
    if p2:
        # the dim photo merges lines when the ink is separated by colour, so line detection
        # runs on the illumination-corrected grayscale image instead
        train2, _, lines2 = harvest("photo_02_notebook_dim.jpg", "90_ccw", p2["numbers"],
                                    keep_out=None, ink_mode="gray")
        print(f"photo 2 (grayscale line detection): {len(lines2)} lines, "
              f"{len(train2)} training crops")

    samples = train1 + train2
    print(f"real training crops: {len(samples)} across classes "
          f"{sorted({lab for _, lab in samples})}")
    if hold is None or not samples:
        print("nothing to do")
        return

    net = CustomCNN(num_classes=10)
    ck = torch.load(args.base, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_state"])
    net.eval()
    before_pred, _ = classify(net, hold["crops"])
    truth = [int(c) for c in hold["truth"]]
    before_digit = float(np.mean([a == b for a, b in zip(before_pred, truth)]))
    print(f"BEFORE held-out line: {''.join(map(str, before_pred))} vs {hold['truth']} "
          f"(digit {before_digit:.0%})")

    ahdd = np.load(DATA_PROC / "train.npz")
    rx = np.stack([c for c, _ in samples] * args.repeat)
    ry = np.array([lab for _, lab in samples] * args.repeat)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss()
    net.train()
    for ep in range(1, args.epochs + 1):
        idx = rng.permutation(len(ahdd["y"]))[: args.ahdd_per_epoch]
        mix_x = np.concatenate([rx, ahdd["x"][idx]])
        mix_y = np.concatenate([ry, ahdd["y"][idx]])
        loader = DataLoader(DigitDataset(mix_x, mix_y, size=28, augment=True, seed=SEED + ep),
                            batch_size=128, shuffle=True)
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
    after_digit = float(np.mean([a == b for a, b in zip(after_pred, truth)]))
    print(f"AFTER  held-out line: {''.join(map(str, after_pred))} vs {hold['truth']} "
          f"(digit {after_digit:.0%})")

    torch.save({"model_state": net.state_dict(), "arch": "custom_cnn", "num_classes": 10,
                "input_size": 28, "val_acc": ck.get("val_acc", 0.0), "epoch": 0,
                "finetuned_on": f"{len(samples)} real crops from two sheets"},
               args.out)
    result = {"base": args.base, "output": args.out, "real_crops": len(samples),
              "repeat": args.repeat, "epochs": args.epochs, "lr": args.lr,
              "ahdd_per_epoch": args.ahdd_per_epoch,
              "holdout": {"photo": hold["photo"], "line": hold["line"], "truth": hold["truth"],
                          "before": "".join(map(str, before_pred)),
                          "before_digit_accuracy": round(before_digit, 4),
                          "after": "".join(map(str, after_pred)),
                          "after_digit_accuracy": round(after_digit, 4),
                          "after_confidences": after_conf,
                          "exact": bool(after_pred == truth)},
              "note": ("The writer's own digits were added to AHDD (Phase 1 of the assignment). "
                       "One line was never trained on and is the unseen test. With a few dozen "
                       "samples this is a per-writer result, not a general accuracy figure.")}
    (REPORT_DIR / "train_with_real.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    print("wrote report/train_with_real.json")


if __name__ == "__main__":
    main()
