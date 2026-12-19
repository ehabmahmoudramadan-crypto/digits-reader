"""
Phase 3 evaluation: both models on the SAME untouched 10,000-image AHDD test split through the
same preprocessing, plus robustness tests, complete-number tests, timing, model size and the
figures used in the report.

python3 -m src.evaluate
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARABIC_DIGITS, DATA_PROC, DEMO_DIR, FIG_DIR, REPORT_DIR  # noqa: E402
from src.predict import MODEL_LABELS, Predictor  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

PERTURBATIONS = ["rotation_10deg", "gaussian_noise", "blur", "shrink_0.6",
                 "thicker_pen", "thinner_pen"]


def batch_tensor(x: np.ndarray, size: int, channels: int, imagenet: bool) -> torch.Tensor:
    imgs = []
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    for img in x:
        if size != img.shape[0]:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        f = img.astype(np.float32) / 255.0
        if channels == 3:
            f = np.repeat(f[:, :, None], 3, axis=2)
            if imagenet:
                f = (f - mean) / std
            imgs.append(f.transpose(2, 0, 1))
        else:
            imgs.append(((f - 0.1307) / 0.3081)[None, :, :])
    return torch.from_numpy(np.stack(imgs))


def predict_all(net, x, spec, batch: int = 250):
    preds, probs = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = batch_tensor(x[i:i + batch], spec["size"], spec["channels"],
                              spec["imagenet_norm"])
            p = torch.softmax(net(xb), dim=1).numpy()
            probs.append(p)
            preds.append(p.argmax(1))
    return np.concatenate(preds), np.concatenate(probs), time.perf_counter() - t0


def single_digit_latency(net, x, spec, n: int = 100) -> dict:
    times = []
    with torch.no_grad():
        for i in range(n):
            xb = batch_tensor(x[i:i + 1], spec["size"], spec["channels"], spec["imagenet_norm"])
            t0 = time.perf_counter()
            net(xb)
            times.append((time.perf_counter() - t0) * 1000.0)
    times = np.array(times)
    return {"median_ms": round(float(np.median(times)), 2),
            "mean_ms": round(float(times.mean()), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2)}


def perturb(x: np.ndarray, kind: str, rng) -> np.ndarray:
    if kind == "rotation_10deg":
        m = cv2.getRotationMatrix2D((14, 14), 10, 1.0)
        return np.stack([cv2.warpAffine(i, m, (28, 28), flags=cv2.INTER_LINEAR) for i in x])
    if kind == "gaussian_noise":
        return np.clip(x.astype(np.float32) + rng.normal(0, 30, x.shape), 0, 255).astype(np.uint8)
    if kind == "blur":
        return np.stack([cv2.GaussianBlur(i, (3, 3), 0) for i in x])
    if kind == "shrink_0.6":
        out = np.zeros_like(x)
        for i, img in enumerate(x):
            small = cv2.resize(img, (17, 17), interpolation=cv2.INTER_AREA)
            out[i, 6:23, 6:23] = small
        return out
    if kind == "thicker_pen":
        return np.stack([cv2.dilate(i, np.ones((2, 2), np.uint8)) for i in x])
    if kind == "thinner_pen":
        return np.stack([cv2.erode(i, np.ones((2, 2), np.uint8)) for i in x])
    raise ValueError(kind)


def fig_training(cnn_hist: dict, tr_hist: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0))
    ep = [e["epoch"] for e in cnn_hist["epochs"]]
    axes[0].plot(ep, [e["train_loss"] for e in cnn_hist["epochs"]], "o-", label="train")
    axes[0].plot(ep, [e["val_loss"] for e in cnn_hist["epochs"]], "s-", label="validation")
    axes[0].set_title("Custom CNN - loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].plot(ep, [e["train_acc"] for e in cnn_hist["epochs"]], "o-", label="train")
    axes[1].plot(ep, [e["val_acc"] for e in cnn_hist["epochs"]], "s-", label="validation")
    axes[1].set_title("Custom CNN - accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "training_curves_cnn.png"); plt.close(fig)

    if tr_hist.get("stages"):
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        labels = [f"{s['stage'][:4]}-{s['epoch']}" for s in tr_hist["stages"]]
        ax.plot(labels, [s["train_acc"] for s in tr_hist["stages"]], "v--", label="train")
        ax.plot(labels, [s["val_acc"] for s in tr_hist["stages"]], "^-", label="validation")
        ax.set_title("MobileNetV2 (transfer) - accuracy"); ax.set_ylim(0.4, 1.0)
        ax.legend(); ax.tick_params(axis="x", labelrotation=30)
        fig.tight_layout(); fig.savefig(FIG_DIR / "training_curves_transfer.png"); plt.close(fig)


def fig_confusions(cms: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for ax, (name, cm) in zip(axes, cms.items()):
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(MODEL_LABELS[name]); ax.grid(False)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(list(ARABIC_DIGITS), fontsize=8)
        ax.set_yticklabels(list(ARABIC_DIGITS), fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        for i in range(10):
            for j in range(10):
                v = cmn[i, j]
                if v >= 0.005:
                    ax.text(j, i, f"{v:.2f}"[1:] if v < 1 else "1", ha="center", va="center",
                            fontsize=5.5, color="white" if v > 0.55 else "#20303f")
    fig.colorbar(im, ax=axes, fraction=0.025)
    fig.savefig(FIG_DIR / "confusion_matrices.png", bbox_inches="tight"); plt.close(fig)


def fig_per_class(per_class: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    names = list(per_class)
    idx = np.arange(10)
    width = 0.8 / len(names)
    for k, name in enumerate(names):
        ax.bar(idx + k * width, per_class[name], width, label=MODEL_LABELS[name])
    ax.set_xticks(idx + 0.4 - width / 2)
    ax.set_xticklabels(list(ARABIC_DIGITS))
    ax.set_ylim(0.85, 1.005); ax.set_ylabel("test accuracy"); ax.legend(fontsize=8)
    ax.set_title("Per-digit accuracy on the 10,000-image test split")
    fig.tight_layout(); fig.savefig(FIG_DIR / "per_class_accuracy.png"); plt.close(fig)


def fig_robustness(rob: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    names = list(rob)
    kinds = ["clean"] + PERTURBATIONS
    idx = np.arange(len(kinds))
    width = 0.8 / len(names)
    for k, name in enumerate(names):
        ax.bar(idx + k * width, [rob[name][kind] for kind in kinds], width,
               label=MODEL_LABELS[name])
    ax.set_xticks(idx + 0.4 - width / 2)
    ax.set_xticklabels(kinds, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.4, 1.0); ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
    ax.set_title("Robustness: accuracy after degrading the test digits")
    fig.tight_layout(); fig.savefig(FIG_DIR / "robustness.png"); plt.close(fig)


def main() -> None:
    torch.set_num_threads(1)
    te = np.load(DATA_PROC / "test.npz")
    x_test, y_test = te["x"], te["y"]
    predictor = Predictor(("custom_cnn", "transfer"))
    rng = np.random.default_rng(7)
    metrics: dict = {"test_set": {"n": int(len(y_test)), "source": "AHDD test split (unseen)"},
                     "models": {}}
    preds_store = {}

    for name, spec in predictor.specs.items():
        preds, probs, dt = predict_all(spec["net"], x_test, spec)
        acc = float((preds == y_test).mean())
        p, r, f1, _ = precision_recall_fscore_support(y_test, preds, labels=range(10),
                                                      zero_division=0)
        cm = confusion_matrix(y_test, preds, labels=range(10))
        metrics["models"][name] = {
            "label": MODEL_LABELS[name],
            "test_accuracy": round(acc, 4),
            "macro_precision": round(float(p.mean()), 4),
            "macro_recall": round(float(r.mean()), 4),
            "macro_f1": round(float(f1.mean()), 4),
            "per_class_accuracy": {int(c): float(cm[c, c] / cm[c].sum()) for c in range(10)},
            "confusion_matrix": cm.tolist(),
            "inference_ms_per_digit": single_digit_latency(spec["net"], x_test, spec),
            "batch_seconds_10k": round(dt, 2),
            "model_file_bytes": spec["bytes"],
            "model_file_mb": round(spec["bytes"] / 1024 / 1024, 2),
            "params": int(sum(pp.numel() for pp in spec["net"].parameters())),
            "input_size": spec["size"],
            "val_acc_at_best_checkpoint": round(float(spec["ckpt"].get("val_acc", 0)), 4),
        }
        preds_store[name] = preds
        print(f"{name}: acc {acc:.4f} f1 {f1.mean():.4f} "
              f"{metrics['models'][name]['inference_ms_per_digit']['median_ms']} ms/digit "
              f"{spec['bytes'] / 1024 / 1024:.2f} MB", flush=True)

    n_rob = min(2000, len(x_test))
    x_rob, y_rob = x_test[:n_rob], y_test[:n_rob]
    rob = {name: {} for name in predictor.specs}
    for name, spec in predictor.specs.items():
        rob[name]["clean"] = round(float((preds_store[name][:n_rob] == y_rob).mean()), 4)
        for kind in PERTURBATIONS:
            preds, _, _ = predict_all(spec["net"], perturb(x_rob, kind, rng), spec)
            rob[name][kind] = round(float((preds == y_rob).mean()), 4)
            print(f"  {name:11s} {kind:16s} {rob[name][kind]:.4f}", flush=True)
    metrics["robustness"] = rob
    metrics["robustness_n"] = int(n_rob)

    manifest_path = DEMO_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    rows = []
    for item in manifest:
        img = cv2.imread(str(DEMO_DIR / item["file"]), cv2.IMREAD_COLOR)
        out = predictor.predict(img, ["custom_cnn", "transfer"])
        row = {"file": item["file"], "truth": item["number"], "style": item["style"],
               "n_truth": len(item["number"]), "n_detected": len(out["digits"])}
        for name in ("custom_cnn", "transfer"):
            r = out["results"][name]
            row[name] = r["number_latin"]
            row[f"{name}_exact"] = r["number_latin"] == item["number"]
            row[f"{name}_digit_acc"] = round(float(np.mean(
                [a == b for a, b in zip(r["number_latin"], item["number"])]))
                if len(r["number_latin"]) == len(item["number"]) else 0.0, 4)
            row[f"{name}_ms"] = r["inference_ms"]
        rows.append(row)
        print(f"  {item['file']:24s} {item['number']:>12s} -> cnn {row['custom_cnn']:>12s} "
              f"mnet {row['transfer']:>12s}", flush=True)
    if rows:
        metrics["numbers"] = {name: {
            "images": len(rows),
            "exact_match_accuracy": round(float(np.mean([r[f"{name}_exact"] for r in rows])), 4),
            "digit_accuracy": round(float(np.mean([r[f"{name}_digit_acc"] for r in rows])), 4),
            "mean_inference_ms_per_number": round(float(np.mean([r[f"{name}_ms"] for r in rows])), 2),
        } for name in ("custom_cnn", "transfer")}
        metrics["numbers"]["by_style"] = {
            style: {**{name: round(float(np.mean([r[f"{name}_exact"] for r in rows
                                                 if r["style"] == style])), 3)
                       for name in ("custom_cnn", "transfer")},
                    "n": len([r for r in rows if r["style"] == style])}
            for style in sorted({r["style"] for r in rows})}
        metrics["numbers"]["rows"] = rows
        metrics["numbers"]["note"] = (
            "Whole-number test on 40 generated photo-like images: real AHDD test-split digits "
            "composited on simulated paper with tilt, noise, shadow and JPEG artefacts. The "
            "student's own photographed sheets are added on top when they arrive.")

    cnn_hist = json.loads((Path(predictor.specs["custom_cnn"]["path"]).with_name(
        "custom_cnn_history.json")).read_text())
    tr_path = Path(predictor.specs["transfer"]["path"]).with_name("transfer_mobilenetv2_history.json")
    tr_hist = json.loads(tr_path.read_text()) if tr_path.exists() else {}
    metrics["training"] = {
        "custom_cnn": {k: cnn_hist.get(k) for k in ("total_train_seconds", "epochs", "params",
                                                    "train_size", "model_file_bytes", "augment")},
        "transfer": {k: tr_hist.get(k) for k in ("total_train_seconds", "stages", "params",
                                                 "train_size", "val_size", "input_size",
                                                 "model_file_bytes")},
    }
    fig_training(cnn_hist, tr_hist)
    fig_confusions({n: np.array(metrics["models"][n]["confusion_matrix"]) for n in metrics["models"]})
    fig_per_class({n: list(metrics["models"][n]["per_class_accuracy"].values())
                   for n in metrics["models"]})
    fig_robustness(rob)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print("wrote", REPORT_DIR / "metrics.json")


if __name__ == "__main__":
    main()
