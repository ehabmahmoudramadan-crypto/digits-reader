"""
Per-writer prototype classifier: a few labelled samples of one person's handwriting are stored
as references, and a new digit is assigned to the class of the closest reference.

Why this exists: a CNN trained on 54,000 marker digits does not transfer to a fast thin pen, and
30-40 crops are far too few to fine-tune 110k parameters honestly. Nearest-neighbour over the
writer's own samples needs no training and cannot overfit a class it never saw.

python3 -m src.prototypes --holdout 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARABIC_DIGITS, REPORT_DIR, SAMPLES_DIR  # noqa: E402
from src.finetune_real import page_lines  # noqa: E402


def features(norm: np.ndarray) -> np.ndarray:
    """Blurred, downscaled, L2-normalised ink map: robust to a few pixels of stroke jitter."""
    small = cv2.resize(norm.astype(np.float32), (14, 14), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0).ravel()
    n = np.linalg.norm(small)
    return small / n if n else small


def build(samples: list[dict]) -> dict:
    bank: dict[int, list[np.ndarray]] = {}
    for s in samples:
        bank.setdefault(s["label"], []).append(features(s["norm"]))
    return bank


def predict(bank: dict, norm: np.ndarray, k: int = 1) -> tuple[int, float]:
    f = features(norm)
    scored = []
    for label, vecs in bank.items():
        sims = sorted((float(np.dot(f, v)) for v in vecs), reverse=True)[:k]
        scored.append((float(np.mean(sims)), label))
    scored.sort(reverse=True)
    best_sim, best_label = scored[0]
    return best_label, best_sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", default="photo_01_notebook_rox.jpg")
    ap.add_argument("--rotation", default="90_ccw")
    ap.add_argument("--holdout", type=int, default=3)
    ap.add_argument("--k", type=int, default=1)
    args = ap.parse_args()
    gt = json.loads((SAMPLES_DIR / "real_ground_truth.json").read_text(encoding="utf-8"))
    entry = next(p for p in gt["photos"] if p["file"] == args.photo)
    numbers = entry["numbers"]
    _, lines = page_lines(SAMPLES_DIR / "real" / args.photo, args.rotation)

    usable = [(i, ln) for i, ln in enumerate(lines)
              if i < len(numbers) and len(ln["crops"]) == len(numbers[i])]
    print(f"{len(usable)} of {len(lines)} lines usable: {[(i + 1, len(ln['crops'])) for i, ln in usable]}")
    hold = args.holdout - 1
    train = [(i, ln) for i, ln in usable if i != hold]
    test = [(i, ln) for i, ln in usable if i == hold]
    if not test:
        print("hold-out line not usable")
        return

    samples = [{"norm": c, "label": int(ch)} for i, ln in train for c, ch in zip(ln["crops"], numbers[i])]
    bank = build(samples)
    print(f"prototype bank: {len(samples)} samples, classes {sorted(bank)}")

    # training lines (sanity) and the held-out line
    for name, group in (("train", train), ("hold-out", test)):
        tot_d, ok_d, n_d, exact, lines_n = 0, 0, 0, 0, 0
        for i, ln in group:
            truth = [int(c) for c in numbers[i]]
            pred = [predict(bank, c, args.k)[0] for c in ln["crops"]]
            hit = sum(int(a == b) for a, b in zip(pred, truth))
            tot_d += hit
            n_d += len(truth)
            exact += int(pred == truth)
            lines_n += 1
            print(f"  {name} line {i + 1}: {''.join(map(str, pred))} vs {numbers[i]} "
                  f"({hit}/{len(truth)})")
        if n_d:
            print(f"  {name}: digit accuracy {tot_d / n_d:.0%}, whole numbers {exact}/{lines_n}")
            if name == "hold-out":
                result = {"photo": args.photo, "rotation": args.rotation,
                          "train_samples": len(samples), "k": args.k,
                          "holdout_line": hold + 1, "truth": numbers[hold],
                          "predicted": "".join(str(predict(bank, c, args.k)[0])
                                               for c in test[0][1]["crops"]),
                          "digit_accuracy": round(tot_d / n_d, 4),
                          "exact": bool(exact)}
                (REPORT_DIR / "prototype_report.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                print("wrote report/prototype_report.json")


if __name__ == "__main__":
    main()
