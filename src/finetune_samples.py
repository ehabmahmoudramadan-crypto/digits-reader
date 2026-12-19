"""
Fine-tune the custom CNN on the student's own photographed numbers, and measure it honestly.

samples/labels.csv supports two forms:

    file,number                 one number per photo
    file,line,number            several numbers on one sheet (line = row number, 1-based)

One labelled row is held out completely (default: the last one) and is used only for the
before/after comparison - it is never trained on. Everything else is mixed with a small slice
of AHDD so the model does not forget the dataset, then the held-out number is read again.

python3 -m src.finetune_samples --holdout 1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARABIC_DIGITS, DATA_PROC, MODELS_DIR, REPORT_DIR, SAMPLES_DIR, SEED, to_latin  # noqa: E402
from src.dataset import DigitDataset  # noqa: E402
from src.models import CustomCNN  # noqa: E402
from src.page import read_page  # noqa: E402
from src.predict import Predictor  # noqa: E402

BASE = MODELS_DIR / "custom_cnn.pt"


def load_rows(predictor) -> list[dict]:
    """Turn labels.csv + the photos into labelled digit crops."""
    path = SAMPLES_DIR / "labels.csv"
    if not path.exists():
        print(f"no {path}")
        return []
    cache: dict[str, dict] = {}
    out = []
    with path.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("file") or "").strip()
            number = to_latin((row.get("number") or "").strip())
            line = (row.get("line") or "").strip()
            if not name or not number:
                continue
            img_path = SAMPLES_DIR / "raw" / name
            if not img_path.exists():
                img_path = SAMPLES_DIR / "real" / name
            if not img_path.exists():
                print(f"  missing file: {name}")
                continue
            if name not in cache:
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                cache[name] = read_page(img, predictor, ["custom_cnn"])
            page = cache[name]
            rows = page["rows"]
            if line:
                idx = int(line) - 1
                if not (0 <= idx < len(rows)):
                    print(f"  {name} line {line}: not found ({len(rows)} rows)")
                    continue
                target = rows[idx]
            elif len(rows) == 1:
                target = rows[0]
            else:
                print(f"  {name}: {len(rows)} rows on the page - add a 'line' column to say which "
                      f"one this number is")
                continue
            cells = target["digits"]
            if len(cells) != len(number):
                print(f"  {name} line {line or 1}: {len(cells)} cells vs {len(number)} digits "
                      f"-> skipped (segmentation does not match the label)")
                continue
            for d, ch in zip(cells, number):
                out.append({"norm": d["norm"], "label": int(ch), "file": name,
                            "line": line or "1"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=1,
                    help="index of the labelled number held out for testing (1-based)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ahdd-per-epoch", type=int, default=400)
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--out", default=str(MODELS_DIR / "custom_cnn_finetuned.pt"))
    args = ap.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    predictor = Predictor(("custom_cnn",))
    items = load_rows(predictor)
    if not items:
        print("no usable labelled rows yet - nothing to fine-tune on")
        return
    groups = []
    for it in items:
        key = (it["file"], it["line"])
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(it)
    print(f"{len(items)} labelled digit crops in {len(groups)} numbers: "
          + ", ".join(f"{k[0]}#{k[1]} ({len(v)})" for k, v in groups))

    hold_i = min(max(args.holdout, 1), len(groups)) - 1
    hold_key, hold_items = groups[hold_i]
    train_items = [it for k, v in groups if k != hold_key for it in v]
    print(f"hold-out: {hold_key[0]} line {hold_key[1]} ({len(hold_items)} digits) - never trained on")
    print(f"training crops: {len(train_items)}")

    def predict(items_subset, net):
        xb = torch.stack([torch.from_numpy(
            ((it["norm"].astype(np.float32) / 255.0) - 0.1307) / 0.3081)[None] for it in items_subset])
        with torch.no_grad():
            p = torch.softmax(net(xb), dim=1)
        conf, pred = p.max(dim=1)
        return pred.tolist(), [round(float(c), 4) for c in conf]

    net = CustomCNN(num_classes=10)
    ck = torch.load(args.base, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_state"])
    net.eval()
    before_pred, before_conf = predict(hold_items, net)
    before_truth = [it["label"] for it in hold_items]
    before_exact = before_pred == before_truth
    print(f"BEFORE: read {''.join(map(str, before_pred))} vs truth {''.join(map(str, before_truth))} "
          f"-> {'correct' if before_exact else 'wrong'}")

    ahdd = np.load(DATA_PROC / "train.npz")
    rng = np.random.default_rng(SEED)
    tx = np.stack([it["norm"] for it in train_items])
    ty = np.array([it["label"] for it in train_items])
    ds = DigitDataset(tx, ty, size=28, augment=True, seed=SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    crit = nn.CrossEntropyLoss()
    net.train()
    for ep in range(1, args.epochs + 1):
        idx = rng.permutation(len(ahdd["y"]))[: args.ahdd_per_epoch]
        mix_x = np.concatenate([tx, ahdd["x"][idx]])
        mix_y = np.concatenate([ty, ahdd["y"][idx]])
        loader = DataLoader(DigitDataset(mix_x, mix_y, size=28, augment=True, seed=SEED + ep),
                            batch_size=64, shuffle=True, drop_last=False)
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
        if ep % 5 == 0 or ep == 1:
            print(f"  epoch {ep}/{args.epochs}: loss {tot / n:.3f} acc {cor / n:.3f}", flush=True)

    net.eval()
    after_pred, after_conf = predict(hold_items, net)
    after_exact = after_pred == after_truth
    print(f"AFTER : read {''.join(map(str, after_pred))} vs truth {''.join(map(str, after_truth))} "
          f"-> {'correct' if after_exact else 'wrong'}")

    torch.save({"model_state": net.state_dict(), "arch": "custom_cnn", "num_classes": 10,
                "input_size": 28, "val_acc": ck.get("val_acc", 0.0),
                "finetuned_on": f"{len(train_items)} real crops", "epoch": 0}, args.out)
    report = {
        "base_model": args.base, "output": args.out,
        "labelled_crops": len(items), "numbers": len(groups),
        "holdout": {"file": hold_key[0], "line": hold_key[1],
                    "truth": "".join(map(str, before_truth)),
                    "before": "".join(map(str, before_pred)),
                    "before_correct": bool(before_exact),
                    "before_confidences": before_conf,
                    "after": "".join(map(str, after_pred)),
                    "after_correct": bool(after_exact),
                    "after_confidences": after_conf},
        "train_crops": len(train_items), "epochs": args.epochs, "lr": args.lr,
        "ahdd_per_epoch": args.ahdd_per_epoch,
        "note": "Fine-tuning used only the student's own labelled crops plus a small AHDD slice. "
                "The held-out number was never trained on. With this few samples the result is a "
                "demonstration on one number, not a general accuracy figure.",
    }
    (REPORT_DIR / "finetune_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    print("wrote", REPORT_DIR / "finetune_report.json")


if __name__ == "__main__":
    main()
