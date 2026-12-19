"""Fine-tune the full-AHDD CNN on the writer's own pages, then score whole numbers
with the segmenter in the loop.

  python3 -m src.finetune_pages --fold 3 --epochs 3

Protocol per fold:
  * every row of every other page is training data (augmented), plus AHDD replay
  * the held-out page is never seen; its rows are segmented from the photo and read
    as whole numbers, so a row counts only if all ten digits are right
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.augment_experiment import augment, load_extras, load_pages, load_zero_page
from src.config import DATA_PROC, MODELS_DIR, SAMPLES_DIR, SEED
from src.models import CustomCNN

OUT = Path("report") / "finetune_pages.json"


def load_ckpt(path):
    blob = torch.load(path, map_location="cpu")
    return blob["model_state"] if isinstance(blob, dict) and "model_state" in blob else blob


def per_class_report(pairs):
    """pairs: [(truth, pred)] -> precision/recall per class."""
    tp = {d: 0 for d in range(10)}
    fp = {d: 0 for d in range(10)}
    fn = {d: 0 for d in range(10)}
    for t, p in pairs:
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    out = {}
    for d in range(10):
        prec = tp[d] / max(1, tp[d] + fp[d])
        rec = tp[d] / max(1, tp[d] + fn[d])
        out[str(d)] = {"precision": round(prec, 3), "recall": round(rec, 3),
                       "support": tp[d] + fn[d], "tp": tp[d], "fp": fp[d], "fn": fn[d]}
    return out


def read_rows(net, rows):
    """Segmenter output is already in rows; score whole numbers cell by cell."""
    pairs = []
    results = []
    with torch.no_grad():
        for row in rows:
            if len(row["crops"]) != 10:
                continue
            t = torch.from_numpy(
                ((np.stack(row["crops"]).astype(np.float32) / 255.0) - 0.1307) / 0.3081
            ).unsqueeze(1)
            pred = net(t).argmax(1).tolist()
            truth = row["label"]
            pairs.extend(zip(truth, pred))
            results.append({"truth": "".join(map(str, truth)),
                            "pred": "".join(map(str, pred)),
                            "correct": pred == truth})
    exact = sum(r["correct"] for r in results)
    digit_acc = sum(int(t == p) for t, p in pairs) / max(1, len(pairs))
    return {"rows": results, "exact": exact, "rows_total": len(results),
            "digit_accuracy": round(digit_acc, 4), "per_class": per_class_report(pairs)}


def build_training(pages, hold_idx, extras, rng, aug_per_crop=25, ahdd_n=6000, ahdd_aug=1, max_rot=15.0):
    xs, ys = [], []
    for i, page in enumerate(pages):
        if i == hold_idx:
            continue
        for row in page["rows"]:
            for crop, lab in zip(row["crops"], row["label"]):
                xs.append(crop)
                ys.append(lab)
                for _ in range(aug_per_crop):
                    xs.append(augment(crop, rng, max_rot))
                    ys.append(lab)
    for crop, lab in extras:
        xs.append(crop)
        ys.append(lab)
        for _ in range(aug_per_crop):
            xs.append(augment(crop, rng, max_rot))
            ys.append(lab)
    data = np.load(DATA_PROC / "train.npz")
    idx = rng.permutation(len(data["y"]))[:ahdd_n]
    for x, y in zip(data["x"][idx], data["y"][idx]):
        xs.append(x)
        ys.append(int(y))
        for _ in range(ahdd_aug):
            xs.append(augment(x, rng, max_rot))
            ys.append(int(y))
    return np.stack(xs), np.array(ys)


def class_weights(y):
    counts = np.bincount(y, minlength=10).astype(np.float64)
    counts[counts == 0] = 1.0
    w = 1.0 / counts
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def finetune(x, y, epochs, lr, init, balance=True):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = CustomCNN(num_classes=10)
    if init and Path(init).exists():
        net.load_state_dict(load_ckpt(init))
    xb = torch.from_numpy(((x.astype(np.float32) / 255.0) - 0.1307) / 0.3081).unsqueeze(1)
    yb = torch.from_numpy(y.astype(np.int64))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.CrossEntropyLoss(weight=class_weights(y) if balance else None)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0, help="1-based page index to hold out")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--aug", type=int, default=25)
    ap.add_argument("--ahdd", type=int, default=6000)
    ap.add_argument("--init", default=str(MODELS_DIR / "custom_cnn.pt"))
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--max-rot", type=float, default=15.0)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    pages = load_pages()
    extras = []
    for name, loader in (("page_08", load_extras), ("page_09", load_zero_page)):
        ph = SAMPLES_DIR / "pages" / f"{name}.jpg"
        if ph.exists():
            ex, _ = loader(ph)
            extras.extend(ex)
    print(f"pages: {[(p['file'], len(p['rows'])) for p in pages]} extras={len(extras)}", flush=True)

    out = json.loads(OUT.read_text()) if OUT.exists() else {}

    # baseline: the untouched AHDD model on the held-out page
    idx = args.fold - 1
    hold = pages[idx]
    base = CustomCNN(num_classes=10)
    base.load_state_dict(load_ckpt(args.init))
    base.eval()
    before = read_rows(base, hold["rows"])
    print(f"BASELINE (AHDD model, no fine-tune) {hold['file']}: "
          f"digits {before['digit_accuracy']*100:.1f}% rows {before['exact']}/{before['rows_total']}",
          flush=True)

    x, y = build_training(pages, idx, extras, rng, args.aug, args.ahdd, max_rot=args.max_rot)
    print(f"training set {len(y):,} images ({time.time()-t0:.0f}s)", flush=True)
    print("class counts in training set:", np.bincount(y, minlength=10).tolist(), flush=True)
    net = finetune(x, y, args.epochs, args.lr, args.init, balance=not args.no_balance)
    after = read_rows(net, hold["rows"])
    print(f"AFTER fine-tune {hold['file']}: digits {after['digit_accuracy']*100:.1f}% "
          f"rows {after['exact']}/{after['rows_total']}  ({time.time()-t0:.0f}s)", flush=True)
    for r in after["rows"][:6]:
        print(f"   truth {r['truth']} pred {r['pred']} {'OK' if r['correct'] else ''}", flush=True)
    print("per class:", {k: (v["precision"], v["recall"]) for k, v in after["per_class"].items()},
          flush=True)

    out[hold["file"]] = {"baseline": before, "finetuned": after,
                         "train_images": int(len(y)), "epochs": args.epochs, "lr": args.lr}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
