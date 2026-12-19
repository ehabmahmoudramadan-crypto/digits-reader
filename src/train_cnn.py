"""
Phase 2: train the Custom CNN from scratch on the preprocessed AHDD split.

python3 -m src.train_cnn --epochs 6 --batch-size 128 --lr 2e-3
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
from src.config import DATA_PROC, MODELS_DIR, SEED  # noqa: E402
from src.dataset import DigitDataset  # noqa: E402
from src.models import CustomCNN, count_parameters  # noqa: E402


def run_epoch(model, loader, criterion, optimizer, device, train: bool, log_every: int = 0):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    t0 = time.time()
    for i, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(device), yb.to(device)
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
            print(f"    batch {i + 1}/{len(loader)}  loss={total_loss / n:.4f}  "
                  f"acc={correct / n:.4f}  {time.time() - t0:.0f}s", flush=True)
    return total_loss / max(1, n), correct / max(1, n), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=0, help="use only N training images (0 = all)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--out", default=str(MODELS_DIR / "custom_cnn.pt"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--bench-batches", type=int, default=0, help="time N batches and exit")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--init", default="", help="continue training from this checkpoint")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    tr = np.load(DATA_PROC / "train.npz")
    va = np.load(DATA_PROC / "val.npz")
    x, y = tr["x"], tr["y"]
    if args.limit:
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(y))[: args.limit]
        x, y = x[idx], y[idx]
    train_ds = DigitDataset(x, y, size=28, augment=not args.no_augment, seed=args.seed)
    val_ds = DigitDataset(va["x"], va["y"], size=28, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = CustomCNN().to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        print(f"continued from {args.init} (val acc {ck.get('val_acc', 0):.4f})", flush=True)
    print(f"CustomCNN parameters: {count_parameters(model):,}", flush=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    if args.bench_batches:
        t0 = time.time()
        run_epoch(model, train_loader, criterion, optimizer, device, True,
                  log_every=args.bench_batches)
        dt = time.time() - t0
        per_batch = dt / len(train_loader)
        print(f"benchmark: {per_batch:.2f}s/batch of {args.batch_size} "
              f"-> {per_batch * len(train_loader) / 60:.1f} min/epoch on {len(train_ds)} images")
        return

    history = {"epochs": [], "params": count_parameters(model), "batch_size": args.batch_size,
               "lr": args.lr, "train_size": len(train_ds), "augment": not args.no_augment}
    best_acc = -1.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hist_path = out.with_name(out.stem + "_history.json")
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_time = run_epoch(model, train_loader, criterion, optimizer, device,
                                            True, log_every=50)
        va_loss, va_acc, va_time = run_epoch(model, val_loader, criterion, optimizer, device, False)
        scheduler.step()
        rec = {"epoch": epoch, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
               "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4),
               "epoch_seconds": round(tr_time + va_time, 1),
               "lr": round(float(optimizer.param_groups[0]["lr"]), 6)}
        history["epochs"].append(rec)
        print(f"epoch {epoch}/{args.epochs}: train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {rec['epoch_seconds']}s", flush=True)
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model_state": model.state_dict(), "arch": "custom_cnn",
                        "num_classes": 10, "input_size": 28, "val_acc": va_acc,
                        "epoch": epoch}, out)
        history["best_val_acc"] = round(best_acc, 4)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    history["total_train_seconds"] = round(time.time() - t_start, 1)
    history["model_file_bytes"] = out.stat().st_size
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"done: best val acc {best_acc:.4f}, model {out} "
          f"({out.stat().st_size / 1024:.1f} KB), {history['total_train_seconds']}s total")


if __name__ == "__main__":
    main()
