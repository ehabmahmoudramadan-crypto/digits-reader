"""Evaluate one custom-CNN checkpoint on the official test split and on the 40 photo-like images.

python3 -m src.eval_checkpoint --ckpt models/custom_cnn_v2_stroke_aug.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROC, DEMO_DIR  # noqa: E402
from src.models import CustomCNN  # noqa: E402
from src.predict import MODEL_FILES, Predictor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = CustomCNN(num_classes=10)
    net.load_state_dict(ck["model_state"])
    net.eval()

    te = np.load(DATA_PROC / "test.npz")
    x, y = te["x"], te["y"]
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 250):
            xb = ((x[i:i + 250].astype(np.float32) / 255.0) - 0.1307) / 0.3081
            preds.append(net(torch.from_numpy(xb)[:, None]).argmax(1).numpy())
    preds = np.concatenate(preds)
    acc = float((preds == y).mean())

    MODEL_FILES["custom_cnn"] = Path(args.ckpt)
    predictor = Predictor(("custom_cnn",))
    man = json.loads((DEMO_DIR / "manifest.json").read_text())
    ok = 0
    digit_acc = 0.0
    for item in man:
        img = cv2.imread(str(DEMO_DIR / item["file"]))
        r = predictor.predict(img, ["custom_cnn"])["results"]["custom_cnn"]
        ok += r["number_latin"] == item["number"]
        digit_acc += (float(np.mean([a == b for a, b in zip(r["number_latin"], item["number"])]))
                      if len(r["number_latin"]) == len(item["number"]) else 0.0)
    result = {"checkpoint": str(args.ckpt), "test_accuracy": round(acc, 4),
              "demo_exact": round(ok / len(man), 4),
              "demo_digit_accuracy": round(digit_acc / len(man), 4), "demo_images": len(man)}
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
