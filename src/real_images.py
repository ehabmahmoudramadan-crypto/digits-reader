"""
Run the real photographed sheets through the pipeline and record what happens,
with and without the illumination/denoising stages, so the effect of the preprocessing
can be compared on the same photo.

python3 -m src.real_images
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DOCS_DIR, REPORT_DIR, SAMPLES_DIR  # noqa: E402
from src.page import read_page  # noqa: E402
from src.predict import Predictor  # noqa: E402
from src.preprocess import preprocess_page  # noqa: E402

VARIANTS = {
    "full": {"label": "full pipeline (illumination + CLAHE + denoise + auto threshold + deskew)",
             "kwargs": {}},
    "no_illumination": {"label": "no illumination correction / CLAHE / denoise (plain Otsu)",
                        "kwargs": {"use_clahe": False, "use_unsharp": False,
                                   "denoise_strength": 0.0}},
}


def main() -> None:
    torch.set_num_threads(1)
    predictor = Predictor(("custom_cnn",))
    photos = sorted((SAMPLES_DIR / "real").glob("*.jpg")) + \
        sorted((SAMPLES_DIR / "real").glob("*.png"))
    out = {"photos": []}
    for photo in photos:
        img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
        entry = {"file": photo.name, "size": [img.shape[1], img.shape[0]], "variants": {}}
        for key, cfg in VARIANTS.items():
            res = read_page(img, predictor, ["custom_cnn"], page_kwargs=cfg["kwargs"])
            rows = []
            for r in res["rows"]:
                x = r["results"]["custom_cnn"]
                rows.append({"number": x["number"], "n_digits": len(x["digits"]),
                             "confidences": x["confidences"],
                             "mean_confidence": x["mean_confidence"],
                             "flags": r["flags"]})
            entry["variants"][key] = {
                "label": cfg["label"], "rotation": res["rotation"],
                "n_rows": res["n_rows"], "n_digits": res["n_digits"],
                "threshold_method": res["stages"]["threshold_method"],
                "noise_estimate": res["stages"]["noise_estimate"],
                "rows": rows,
            }
            vis = cv2.cvtColor(res["clean"], cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(DOCS_DIR / f"{photo.stem}_{key}_mask.png"), res["clean"])
            print(f"{photo.name} [{key}] rot={res['rotation']} rows={res['n_rows']} "
                  f"digits={res['n_digits']} method={res['stages']['threshold_method']}")
            for r in rows:
                print(f"    {r['number']}  conf {r['mean_confidence']:.2f}  n={r['n_digits']}")
        # before/after picture of the preprocessing stages
        stages = preprocess_page(img)
        tiles = [("input", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
                 ("grayscale", stages["gray"]),
                 ("illumination flattened", stages["flattened"]),
                 ("CLAHE + unsharp", stages["enhanced"]),
                 ("denoised", stages["denoised"]),
                 ("binary + deskewed", stages["deskewed"])]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(tiles), 1, figsize=(7.2, 1.5 * len(tiles)))
        for ax, (title, im) in zip(axes, tiles):
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
            ax.set_title(title, loc="left", fontsize=8)
            ax.axis("off"); ax.grid(False)
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "figures" / f"{photo.stem}_stages.png")
        plt.close(fig)
        out["photos"].append(entry)
    (REPORT_DIR / "real_images.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    print("wrote report/real_images.json")


if __name__ == "__main__":
    main()
