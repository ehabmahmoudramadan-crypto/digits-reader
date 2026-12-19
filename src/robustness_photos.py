"""
Robustness proof at the photo level.

Takes the 40 generated photo-like numbers, degrades each one the way a bad phone photo
does (low light, heavy sensor noise, motion blur, out-of-focus blur, 12 deg tilt, hard
shadow, low contrast, low JPEG quality), then reads it with three pipeline variants:

  naive      fixed threshold at 127, no illumination correction, no denoise, no deskew
  flatten    illumination flattening + Otsu only (no CLAHE, no denoise, no deskew)
  full       the project pipeline: flatten + CLAHE + unsharp + non-local-means denoise
             + automatic threshold (Otsu with a validated adaptive fallback) + deskew

Both models read the same crops, so the difference between rows is the preprocessing,
not the classifier.

python3 -m src.robustness_photos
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEMO_DIR, FIG_DIR, REPORT_DIR  # noqa: E402
from src.predict import MODEL_LABELS, Predictor  # noqa: E402
from src.preprocess import load_gray, preprocess_page  # noqa: E402
from src.segment import annotate, segment_digits  # noqa: E402

DEGRADATIONS = ["low_light", "heavy_noise", "motion_blur", "out_of_focus",
                "tilt_12deg", "hard_shadow", "low_contrast", "jpeg_q30"]
VARIANTS = ["naive", "flatten", "full"]


def degrade(img: np.ndarray, kind: str, rng) -> np.ndarray:
    out = img.astype(np.float32)
    if kind == "low_light":
        out = out * 0.30
        out = 255.0 * np.power(np.clip(out / 255.0, 0, 1), 0.75)
    elif kind == "heavy_noise":
        out = out + rng.normal(0, 34, out.shape)
        mask = rng.random(out.shape[:2])
        out[mask < 0.004] = 20
        out[mask > 0.996] = 235
    elif kind == "motion_blur":
        k = np.zeros((9, 9), np.float32)
        k[4, :] = 1.0 / 9.0
        out = cv2.filter2D(out, -1, k)
    elif kind == "out_of_focus":
        out = cv2.GaussianBlur(out, (7, 7), 2.2)
    elif kind == "tilt_12deg":
        h, w = out.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 12.0, 1.0)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    elif kind == "hard_shadow":
        h, w = out.shape[:2]
        grad = np.linspace(1.0, 0.18, w)[None, :, None]
        out = out * grad
    elif kind == "low_contrast":
        out = 150.0 + (out - 150.0) * 0.30
    elif kind == "jpeg_q30":
        ok, buf = cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8),
                               [int(cv2.IMWRITE_JPEG_QUALITY), 30])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def page_binary(img: np.ndarray, variant: str):
    if variant == "naive":
        gray = load_gray(img)
        if gray.mean() < 127:
            gray = cv2.bitwise_not(gray)
        _, th = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        return th, {"skew_angle": 0.0, "threshold_method": "fixed_127",
                    "noise_estimate": 0.0, "gray": gray, "deskewed_gray": gray}
    if variant == "flatten":
        s = preprocess_page(img, use_clahe=False, use_unsharp=False, threshold="otsu",
                            denoise_strength=0.0, do_deskew=False)
    else:
        s = preprocess_page(img)
    return s["deskewed"], s


def read_number(img: np.ndarray, variant: str, predictor: Predictor) -> dict:
    binary, stages = page_binary(img, variant)
    digits = segment_digits(binary)
    out = {"n_digits": len(digits), "skew": round(stages.get("skew_angle", 0.0), 2),
           "threshold": stages.get("threshold_method", ""), "digits": digits}
    if not digits:
        for name in predictor.specs:
            out[name] = ""
        return out
    from src.predict import _batch
    for name, spec in predictor.specs.items():
        xb = _batch(digits, spec)
        with torch.no_grad():
            pred = spec["net"](xb).argmax(1).tolist()
        out[name] = "".join(str(p) for p in pred)
    return out


def score(rows: list[dict], model: str) -> dict:
    exact = float(np.mean([r["truth"] == r[model] for r in rows]))
    digit = float(np.mean([
        np.mean([a == b for a, b in zip(r[model], r["truth"])]) if len(r[model]) == len(r["truth"])
        else 0.0 for r in rows]))
    return {"exact_number_accuracy": round(exact, 3), "digit_accuracy": round(digit, 3),
            "mean_detected_digits": round(float(np.mean([r["n_digits"] for r in rows])), 2)}


def fig_variants(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    kinds = ["clean"] + DEGRADATIONS
    idx = np.arange(len(kinds))
    width = 0.8 / len(VARIANTS)
    for ax, model in zip(axes, ("custom_cnn", "transfer")):
        for k, variant in enumerate(VARIANTS):
            vals = [results[variant][kind][model]["exact_number_accuracy"] for kind in kinds]
            ax.bar(idx + k * width, vals, width, label=variant)
        ax.set_xticks(idx + 0.4 - width / 2)
        ax.set_xticklabels(kinds, rotation=20, ha="right", fontsize=7.5)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{MODEL_LABELS[model]}: whole-number accuracy")
        ax.set_ylabel("exact match")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "photo_robustness.png")
    plt.close(fig)


def fig_visual(img: np.ndarray, degraded: np.ndarray, stages: dict, digits: list,
               truth: str, preds: dict) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(7.0, 8.4))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[0].set_title("clean input", loc="left")
    axes[1].imshow(cv2.cvtColor(degraded, cv2.COLOR_BGR2RGB))
    axes[1].set_title("degraded: low light + heavy noise + tilt", loc="left")
    axes[2].imshow(stages["denoised"], cmap="gray")
    axes[2].set_title("after flatten + CLAHE + unsharp + denoise", loc="left")
    vis = annotate(degraded, digits, [str(p) for p in digits] if digits else None,
                   stages.get("skew_angle", 0.0))
    axes[3].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    axes[3].set_title(f"detected digits and prediction (truth {truth}, "
                      f"CNN {preds.get('custom_cnn', '-')}, "
                      f"MobileNetV2 {preds.get('transfer', '-')})", loc="left", fontsize=8)
    for ax in axes:
        ax.axis("off"); ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "robustness_visual.png")
    plt.close(fig)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="naive,flatten,full")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    variants = [v for v in args.variants.split(",") if v in VARIANTS]
    torch.set_num_threads(1)
    manifest = json.loads((DEMO_DIR / "manifest.json").read_text(encoding="utf-8"))
    if args.limit:
        manifest = manifest[: args.limit]
    predictor = Predictor(("custom_cnn", "transfer"))
    rng = np.random.default_rng(11)
    results = {v: {} for v in variants}
    t0 = time.time()
    out_path = REPORT_DIR / "photo_robustness.json"

    for variant in variants:
        for kind in ["clean"] + DEGRADATIONS:
            rows = []
            for item in manifest:
                img = cv2.imread(str(DEMO_DIR / item["file"]), cv2.IMREAD_COLOR)
                if kind != "clean":
                    img_in = degrade(img, kind, rng)
                else:
                    img_in = img
                out = read_number(img_in, variant, predictor)
                row = {"file": item["file"], "truth": item["number"], "style": item["style"],
                       "n_digits": out["n_digits"]}
                for name in predictor.specs:
                    row[name] = out.get(name, "")
                rows.append(row)
                if variant == "full" and kind == "heavy_noise" and item["file"] == manifest[0]["file"]:
                    binary, stages = page_binary(degrade(img, kind, rng), variant)
                    digits = segment_digits(binary)
                    fig_visual(img, degrade(img, kind, rng), stages, digits, item["number"],
                               {n: out.get(n, "") for n in predictor.specs})
            results[variant][kind] = {name: score(rows, name) for name in predictor.specs}
            out_path.write_text(json.dumps({"images": len(manifest), "variants": variants,
                                            "degradations": DEGRADATIONS,
                                            "results": results,
                                            "seconds": round(time.time() - t0, 1)},
                                           indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{variant:8s} {kind:14s} " + "  ".join(
                f"{name} exact={results[variant][kind][name]['exact_number_accuracy']:.2f} "
                f"digit={results[variant][kind][name]['digit_accuracy']:.2f}"
                for name in predictor.specs), flush=True)

    payload = {"images": len(manifest), "variants": VARIANTS, "degradations": DEGRADATIONS,
               "results": results,
               "seconds": round(time.time() - t0, 1),
               "note": "Photo-level robustness on 40 rendered handwriting-style images; "
                       "each degradation is applied to the same images for every variant."}
    (REPORT_DIR / "photo_robustness.json").write_text(json.dumps(payload, indent=2,
                                                                ensure_ascii=False),
                                                      encoding="utf-8")
    fig_variants(results)
    print("wrote report/photo_robustness.json and figures")


if __name__ == "__main__":
    main()
