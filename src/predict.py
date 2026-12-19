"""
The end-to-end recognition pipeline: photo -> preprocess -> segment -> classify -> number.

Used by the CLI below and by the Streamlit app, so both run exactly the same code.

python3 -m src.predict --image demo/images/demo_01.png --model both
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASS_TO_ARABIC, IMG_SIZE, MODELS_DIR, to_arabic, to_latin  # noqa: E402
from src.models import CustomCNN, build_transfer  # noqa: E402
from src.preprocess import preprocess_page  # noqa: E402
from src.segment import annotate, segment_digits  # noqa: E402

MODEL_FILES = {
    "custom_cnn": MODELS_DIR / "custom_cnn.pt",
    "transfer": MODELS_DIR / "transfer_mobilenetv2.pt",
}
MODEL_LABELS = {"custom_cnn": "Custom CNN", "transfer": "MobileNetV2 (transfer learning)"}


def _load_one(name: str):
    path = MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"model not trained yet: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if name == "custom_cnn":
        net = CustomCNN(num_classes=10)
        size, channels, imagenet = IMG_SIZE, 1, False
    else:
        net = build_transfer(ckpt.get("arch", "mobilenet_v2"), num_classes=10, pretrained=False,
                             freeze_backbone=False)
        size, channels, imagenet = int(ckpt.get("input_size", 96)), 3, True
    net.load_state_dict(ckpt["model_state"])
    net.eval()
    return {"name": name, "net": net, "size": size, "channels": channels,
            "imagenet_norm": imagenet, "ckpt": ckpt, "path": path,
            "bytes": path.stat().st_size}


def _tta_variants(digits: list[dict]) -> list[list[dict]]:
    """Same digits at three stroke widths: the model should not depend on pen thickness."""
    variants = [digits]
    for op in (cv2.dilate, cv2.erode):
        variants.append([{"norm": op(d["norm"], np.ones((2, 2), np.uint8))} for d in digits])
    return variants


def _batch(digits: list[dict], spec: dict) -> torch.Tensor:
    imgs = []
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    for d in digits:
        img = d["norm"]
        if spec["size"] != img.shape[0]:
            img = cv2.resize(img, (spec["size"], spec["size"]), interpolation=cv2.INTER_LINEAR)
        f = img.astype(np.float32) / 255.0
        if spec["channels"] == 3:
            f = np.repeat(f[:, :, None], 3, axis=2)
            if spec["imagenet_norm"]:
                f = (f - mean) / std
            imgs.append(f.transpose(2, 0, 1))
        else:
            imgs.append(((f - 0.1307) / 0.3081)[None, :, :])
    return torch.from_numpy(np.stack(imgs))


class Predictor:
    """Loads the trained models once and recognises complete numbers from images."""

    def __init__(self, models=("custom_cnn", "transfer"), threads: int = 1):
        torch.set_num_threads(threads)
        self.specs = {m: _load_one(m) for m in models}

    def predict(self, image, models=None, page_kwargs=None, tta: bool = False, **seg_kwargs) -> dict:
        models = list(models or self.specs.keys())
        t0 = time.perf_counter()
        stages = preprocess_page(image, **(page_kwargs or {}))
        digits = segment_digits(stages["deskewed"], **seg_kwargs)
        t_seg = time.perf_counter() - t0
        results = {}
        for name in models:
            spec = self.specs[name]
            if not digits:
                results[name] = {"digits": [], "number_latin": "", "number_arabic": "",
                                 "confidences": [], "inference_ms": 0.0}
                continue
            t1 = time.perf_counter()
            probs = None
            for variant in (_tta_variants(digits) if tta else [digits]):
                xb = _batch(variant, spec)
                with torch.no_grad():
                    p = torch.softmax(spec["net"](xb), dim=1)
                probs = p if probs is None else probs + p
            probs = probs / (3.0 if tta else 1.0)
            dt = (time.perf_counter() - t1) * 1000.0
            conf, pred = probs.max(dim=1)
            pred = pred.tolist()
            number = "".join(str(p) for p in pred)
            results[name] = {
                "digits": pred,
                "glyphs": [CLASS_TO_ARABIC[p] for p in pred],
                "confidences": [round(float(c), 4) for c in conf],
                "number_latin": number,
                "number_arabic": to_arabic(number),
                "inference_ms": round(dt, 2),
                "per_digit_ms": round(dt / max(1, len(pred)), 2),
            }
        return {"stages": stages, "digits": digits, "results": results,
                "segment_ms": round(t_seg * 1000.0, 2)}


def load_image(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="recognise a handwritten Arabic-Indic number")
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="both", choices=["custom_cnn", "transfer", "both"])
    ap.add_argument("--out", default="", help="write an annotated image here")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    models = ["custom_cnn", "transfer"] if args.model == "both" else [args.model]
    predictor = Predictor(models)
    img = load_image(args.image)
    out = predictor.predict(img, models)
    summary = {"image": args.image, "skew_angle": round(out["stages"]["skew_angle"], 2),
               "n_digits": len(out["digits"]), "results": out["results"]}
    if args.out:
        labels = [str(r) for r in out["results"][models[0]]["digits"]]
        vis = annotate(img, out["digits"], labels, out["stages"]["skew_angle"])
        cv2.imwrite(args.out, vis)
        summary["annotated"] = args.out
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"image: {args.image}  ({len(out['digits'])} digits, "
              f"skew {out['stages']['skew_angle']:.1f} deg)")
        for name in models:
            r = out["results"][name]
            print(f"  {MODEL_LABELS[name]:34s} -> {r['number_latin']:>12s}  "
                  f"({r['number_arabic']})  {r['inference_ms']} ms  "
                  f"conf {' '.join(f'{c:.2f}' for c in r['confidences'])}")


if __name__ == "__main__":
    main()
