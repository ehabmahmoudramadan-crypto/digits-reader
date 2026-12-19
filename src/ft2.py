"""Fine-tune on the writer's clean crops and read whole rows, segmenter in the loop.

    python3 -m src.ft2 --hold page_03.jpg --epochs 3 --aug 80 --ahdd 8000

Every number reported here comes from a page the model never trained on. Rows are read as
rows: the crops go through the same normalisation as training, in left-to-right order, and a
row only counts as read when all ten digits match.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.augment_experiment import augment
from src.config import MODELS_DIR, SEED
from src.classpage import class_page_extras, page11_extras
from src.extras2 import zero_one_extras
from src.models import CustomCNN
from src.realdata2 import all_pages

DATA = Path("data/processed/train.npz")
TTA = [("id", 0.0, 1.0), ("r-8", -8.0, 1.0), ("r8", 8.0, 1.0),
       ("r-4", -4.0, 1.0), ("r4", 4.0, 1.0), ("r-12", -12.0, 1.0), ("r12", 12.0, 1.0),
       ("s90", 0.0, 0.90), ("s110", 0.0, 1.10)]


def load_ckpt(path, net):
    ck = torch.load(path, map_location="cpu")
    state = ck.get("model_state", ck) if isinstance(ck, dict) else ck
    net.load_state_dict(state)
    return net


def to_tensor(imgs):
    x = np.stack(imgs).astype(np.float32)
    return torch.from_numpy(((x / 255.0) - 0.1307) / 0.3081).unsqueeze(1)


def tta_variants(img, angle, scale):
    import cv2
    if angle == 0.0 and scale == 1.0:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def predict_row(net, crops, tta=True):
    """Average softmax over the TTA variants; return (probs per digit, argmax)."""
    variants = TTA if tta else TTA[:1]
    acc = None
    for _, a, s in variants:
        imgs = [tta_variants(c, a, s) for c in crops]
        with torch.no_grad():
            p = torch.softmax(net(to_tensor(imgs)), dim=1).numpy()
        acc = p if acc is None else acc + p
    acc /= len(variants)
    return acc, acc.argmax(1)


HARD = {2, 8}
HARD_SET = set(HARD)


def build_training(pages, hold, extras, aug_n, ahdd_n, rng, ahdd_aug=0, hard_boost=1):
    xs, ys = [], []
    for p in pages:
        if p["file"] == hold:
            continue
        for row in p["rows"]:
            for crop, lab in zip(row["crops"], row["label"]):
                xs.append(crop)
                ys.append(lab)
                n_here = aug_n * (hard_boost if lab in HARD_SET else 1)
                for _ in range(n_here):
                    xs.append(augment(crop, rng, max_rot=15))
                    ys.append(lab)
    for crop, lab in extras:
        xs.append(crop)
        ys.append(lab)
        for _ in range(aug_n):
            xs.append(augment(crop, rng, max_rot=15))
            ys.append(lab)
    d = np.load(DATA)
    idx = rng.permutation(len(d["y"]))[:ahdd_n]
    for x, y in zip(d["x"][idx], d["y"][idx]):
        xs.append(x)
        ys.append(int(y))
        for _ in range(ahdd_aug):
            xs.append(augment(x, rng, max_rot=15))
            ys.append(int(y))
    return np.stack(xs), np.array(ys)


def finetune(x, y, epochs, lr, init, balance=True, seed=SEED):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = CustomCNN(num_classes=10)
    if init:
        load_ckpt(init, net)
    xb, yb = to_tensor(x), torch.from_numpy(y.astype(np.int64))
    cnt = Counter(y.tolist())
    w = None
    if balance:
        w = torch.tensor([len(y) / (10.0 * max(1, cnt.get(c, 1))) for c in range(10)],
                         dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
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


def eval_rows(net, page, tta=True):
    rows, per_class = [], defaultdict(lambda: [0, 0, 0])   # tp, fp, fn
    n_correct = 0
    for row in page["rows"]:
        if len(row["crops"]) != 10:
            continue
        _, pred = predict_row(net, row["crops"], tta=tta)
        truth = row["label"]
        hit = sum(int(p == t) for p, t in zip(pred, truth))
        n_correct += hit
        rows.append({"pred": "".join(map(str, pred)), "truth": "".join(map(str, truth)),
                     "digits": hit})
        for p, t in zip(pred, truth):
            per_class[int(t)][0] += int(p == t)             # tp
            if p != t:
                per_class[int(t)][1] += 1                   # fn for the true class
                per_class[int(p)][2] += 1                   # fp for the predicted class
    stats = {}
    for d in range(10):
        tp, fn, fp = per_class[d] if d in per_class else (0, 0, 0)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        stats[d] = {"precision": round(prec, 3), "recall": round(rec, 3),
                    "support": tp + fn}
    n_digits = sum(r["digits"] for r in rows) + sum(
        10 - r["digits"] for r in rows)
    return {"rows": rows, "rows_total": len(rows),
            "rows_exact": sum(r["pred"] == r["truth"] for r in rows),
            "digit_accuracy": round(sum(r["digits"] for r in rows) / max(1, n_digits), 4),
            "per_class": stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", default="page_03.jpg")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aug", type=int, default=80)
    ap.add_argument("--ahdd", type=int, default=8000)
    ap.add_argument("--ahdd-aug", type=int, default=0)
    ap.add_argument("--init", default=str(MODELS_DIR / "custom_cnn.pt"))
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--no-page11", action="store_true")
    ap.add_argument("--hard-boost", type=int, default=1)
    ap.add_argument("--hard-classes", default="2,8")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--exclude-kind", default="list",
                    help="comma list of page kinds to leave out (list = the two old sheets)")
    ap.add_argument("--out", default="report/ft2.json")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    global HARD_SET
    HARD_SET = {int(v) for v in args.hard_classes.split(",") if v.strip()}
    pages = all_pages()
    drop = {k.strip() for k in args.exclude_kind.split(",") if k.strip()}
    if drop:
        pages = [p for p in pages if p["kind"] not in drop]
    extras, ex_stats = zero_one_extras()
    cls_crops, cls_info = class_page_extras()
    ex_stats["class_page"] = cls_info
    extras = extras + cls_crops
    if not args.no_page11:
        p11, p11_info = page11_extras()
        ex_stats["page11"] = p11_info
        extras = extras + p11
    hold_page = next((p for p in pages if p["file"] == args.hold), None)
    if hold_page is None:
        raise SystemExit(f"no page named {args.hold}")

    res = {"hold": args.hold, "extras": ex_stats,
           "pages": [{"file": p["file"], "rows": p["rows_kept"]} for p in pages],
           "n_extras": len(extras)}

    # baseline: the shipped model, nothing fine-tuned
    base = CustomCNN(num_classes=10)
    load_ckpt(args.init, base)
    base.eval()
    res["baseline"] = eval_rows(base, hold_page, tta=not args.no_tta)

    x, y = build_training(pages, args.hold, extras, args.aug, args.ahdd, rng,
                          ahdd_aug=args.ahdd_aug, hard_boost=args.hard_boost)
    res["train_images"] = int(len(y))
    res["train_class_counts"] = dict(sorted(Counter(y.tolist()).items()))
    net = finetune(x, y, args.epochs, args.lr, args.init, balance=not args.no_balance,
                   seed=args.seed)
    res["finetuned"] = eval_rows(net, hold_page, tta=not args.no_tta)
    torch.save({"model_state": net.state_dict()},
               str(MODELS_DIR / f"ft2_{args.hold}_{args.seed}.pt"))
    res["seconds"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")

    b, f = res["baseline"], res["finetuned"]
    print(f"hold {args.hold}: {hold_page['rows_kept']} rows, trained on {len(y):,} images")
    print(f"  baseline   digits {b['digit_accuracy']*100:.1f}%  rows {b['rows_exact']}/{b['rows_total']}")
    print(f"  fine-tuned digits {f['digit_accuracy']*100:.1f}%  rows {f['rows_exact']}/{f['rows_total']}")
    for r in f["rows"]:
        print(f"    pred {r['pred']}  truth {r['truth']}  {r['digits']}/10")
    print("  per class (fine-tuned):", {d: (v["precision"], v["recall"], v["support"])
                                        for d, v in f["per_class"].items()})
    print(f"wrote {args.out} ({res['seconds']}s)")


if __name__ == "__main__":
    main()
