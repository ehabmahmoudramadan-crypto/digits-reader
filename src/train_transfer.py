"""
Phase 3: transfer learning. MobileNetV2 (ImageNet weights) with a new 10-class head,
trained on the SAME preprocessed 28x28 representation, upscaled to the model's input size.

Two stages:
  1. backbone frozen, classifier head trained
  2. last feature block unfrozen, whole head + block fine-tuned at a lower learning rate

python3 -m src.train_transfer --limit 12000 --epochs-head 2 --epochs-ft 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROC, MODELS_DIR, SEED, TRANSFER_SIZE  # noqa: E402
from src.dataset import DigitDataset  # noqa: E402
from src.models import build_transfer, count_parameters, trainable_parameters, unfreeze_last_block  # noqa: E402


def stratified_subset(x, y, n_total: int, seed: int):
    if n_total <= 0 or n_total >= len(y):
        return x, y
    rng = np.random.default_rng(seed)
    per_class = max(1, n_total // 10)
    idx = []
    for c in range(10):
        cls_idx = np.where(y == c)[0]
        idx.extend(rng.permutation(cls_idx)[:per_class].tolist())
    idx = np.array(sorted(idx))
    return x[idx], y[idx]


def run_epoch(model, loader, criterion, optimizer, train: bool, log_every: int = 0):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    t0 = time.time()
    for i, (xb, yb) in enumerate(loader):
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            out = model(xb)
            loss = criterion(out, yb)
            if train:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
        n += len(yb)
        if log_every and (i + 1) % log_every == 0:
            print(f"    batch {i + 1}/{len(loader)}  loss={total_loss / n:.4f} "
                  f"acc={correct / n:.4f}  {time.time() - t0:.0f}s", flush=True)
    return total_loss / max(1, n), correct / max(1, n), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v2", choices=["mobilenet_v2", "resnet18"])
    ap.add_argument("--limit", type=int, default=12000, help="stratified training subset (0 = all)")
    ap.add_argument("--epochs-head", type=int, default=2)
    ap.add_argument("--epochs-ft", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=TRANSFER_SIZE)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=str(MODELS_DIR / "transfer_mobilenetv2.pt"))
    ap.add_argument("--bench-batches", type=int, default=0)
    ap.add_argument("--init", default="", help="continue from this checkpoint (bounded runs)")
    ap.add_argument("--val-limit", type=int, default=0, help="use only N validation images")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    tr = np.load(DATA_PROC / "train.npz")
    va = np.load(DATA_PROC / "val.npz")
    x, y = stratified_subset(tr["x"], tr["y"], args.limit, args.seed)
    print(f"transfer-learning training subset: {len(y):,} images "
          f"({'all' if args.limit == 0 else f'stratified {args.limit}'}), "
          f"validation {len(va['y']):,}, input {args.size}x{args.size}", flush=True)

    train_ds = DigitDataset(x, y, size=args.size, augment=True, channels=3,
                            imagenet_norm=True, seed=args.seed)
    vx, vy = va["x"], va["y"]
    if args.val_limit:
        vx, vy = vx[: args.val_limit], vy[: args.val_limit]
    val_ds = DigitDataset(vx, vy, size=args.size, augment=False, channels=3,
                          imagenet_norm=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = build_transfer(args.arch, num_classes=10, pretrained=True, freeze_backbone=True)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"continued from {args.init} (val acc {ck.get('val_acc', 0):.4f})", flush=True)
    total_params = count_parameters(model)
    print(f"{args.arch}: {total_params:,} parameters, "
          f"{trainable_parameters(model):,} trainable (head only)", flush=True)
    criterion = nn.CrossEntropyLoss()

    if args.bench_batches:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        t0 = time.time()
        run_epoch(model, train_loader, criterion, opt, True, log_every=args.bench_batches)
        dt = time.time() - t0
        print(f"benchmark: {dt / len(train_loader):.2f}s/batch of {args.batch_size} -> "
              f"{dt / 60:.1f} min/epoch on {len(train_ds)} images")
        return

    history = {"arch": args.arch, "params": total_params, "input_size": args.size,
               "train_size": len(train_ds), "batch_size": args.batch_size,
               "val_size": len(val_ds), "stages": []}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hist_path = out.with_name(out.stem + "_history.json")
    best_acc = -1.0
    if args.init and hist_path.exists():
        prev = json.loads(hist_path.read_text())
        history["stages"] = prev.get("stages", [])
        best_acc = float(prev.get("best_val_acc", -1.0))
        history["total_train_seconds"] = prev.get("total_train_seconds", 0.0)
    t_start = time.time()

    def train_stage(name: str, epochs: int, lr: float):
        nonlocal best_acc
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        for e in range(1, epochs + 1):
            tr_loss, tr_acc, tr_t = run_epoch(model, train_loader, criterion, opt, True,
                                              log_every=50)
            va_loss, va_acc, va_t = run_epoch(model, val_loader, criterion, opt, False)
            sched.step()
            rec = {"stage": name, "epoch": e, "train_loss": round(tr_loss, 4),
                   "train_acc": round(tr_acc, 4), "val_loss": round(va_loss, 4),
                   "val_acc": round(va_acc, 4), "seconds": round(tr_t + va_t, 1),
                   "lr": lr, "trainable_params": trainable_parameters(model)}
            history["stages"].append(rec)
            print(f"[{name}] epoch {e}/{epochs}: train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"val loss {va_loss:.4f} acc {va_acc:.4f} | {rec['seconds']}s", flush=True)
            if va_acc > best_acc:
                best_acc = va_acc
                torch.save({"model_state": model.state_dict(), "arch": args.arch,
                            "num_classes": 10, "input_size": args.size, "val_acc": va_acc,
                            "stage": name, "epoch": e}, out)
            history["best_val_acc"] = round(best_acc, 4)
            hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    train_stage("head", args.epochs_head, args.lr_head)
    if args.epochs_ft > 0:
        n = unfreeze_last_block(model, args.arch)
        print(f"unfroze last feature block ({n} tensors), "
              f"{trainable_parameters(model):,} trainable params", flush=True)
        train_stage("fine-tune", args.epochs_ft, args.lr_ft)

    history["total_train_seconds"] = round(history.get("total_train_seconds", 0.0)
                                           + (time.time() - t_start), 1)
    history["model_file_bytes"] = out.stat().st_size
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"done: best val acc {best_acc:.4f}, model {out} "
          f"({out.stat().st_size / 1024 / 1024:.2f} MB), {history['total_train_seconds']}s total")


if __name__ == "__main__":
    main()
