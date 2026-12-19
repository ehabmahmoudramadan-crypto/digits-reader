"""
Labelled real sheets: score the pipeline against the writer's own ground truth and expose the
crops with their true labels (used by finetune_samples.py).

The number of lines and digits is known from the labels, so segmentation is validated against
them instead of guessed: the line-splitting gap is chosen so the page yields exactly the known
number of lines, and a line whose cell count differs from the label is reported, not relabelled.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASS_TO_ARABIC, REPORT_DIR, SAMPLES_DIR  # noqa: E402
from src.page import (ROTATIONS, _batch, _classify, _flags, filter_ink_components,  # noqa: E402
                      remove_border_blobs, remove_ruling_lines, split_cells, split_lines)
from src.preprocess import preprocess_page  # noqa: E402

GROUND_TRUTH = SAMPLES_DIR / "real_ground_truth.json"


def split_lines_exact(binary, n: int):
    """Split into exactly n text lines: merge the closest bands until n remain."""
    bands = [list(b) for b in split_lines(binary)]
    while len(bands) > n and len(bands) > 1:
        gaps = [bands[i + 1][0] - bands[i][1] for i in range(len(bands) - 1)]
        i = int(np.argmin(gaps))
        bands[i][1] = bands[i + 1][1]
        del bands[i + 1]
    return [tuple(b) for b in bands]


def _orient(ink, expected, forced=None):
    """Pick the rotation whose bands look like horizontal lines of writing.

    The line count is then forced to the known number of lines by merging the closest bands,
    so the labels decide the structure instead of a tuned threshold.
    """
    if forced and forced != "auto":
        code = dict((n, c) for c, n in ROTATIONS)[forced]
        rot = ink if code is None else cv2.rotate(ink, code)
        return rot, forced, split_lines_exact(rot, expected)
    best = None
    for code, name in ROTATIONS:
        rot = ink if code is None else cv2.rotate(ink, code)
        cols = np.flatnonzero((rot > 0).sum(axis=0) > 0)
        width = int(cols[-1] - cols[0] + 1) if len(cols) else 0
        bands = split_lines_exact(rot, expected)
        if not bands:
            continue
        heights = [b[1] - b[0] + 1 for b in bands]
        aspect = width / float(np.median(heights)) if heights else 0.0
        if best is None or aspect > best[0]:
            best = (aspect, name, rot, bands)
    if best is None:
        return ink, "0", []
    return best[2], best[1], best[3]


def read_labelled(photo: Path, numbers: list[str], predictor, models=("custom_cnn",),
                  forced: str = "auto") -> dict:
    img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    stages = preprocess_page(img, ink_mode="colour")
    ink = filter_ink_components(remove_border_blobs(remove_ruling_lines(stages["deskewed"])))
    rot, rot_name, bands = _orient(ink, len(numbers), forced)
    rows = []
    for i, (y0, y1) in enumerate(bands):
        band = rot[y0:y1 + 1, :]
        cells = split_cells(band)
        truth = numbers[i] if i < len(numbers) else ""
        crops = []
        for s, e in cells:
            sub = band[:, max(0, s - 2):e + 3]
            ys, xs = np.nonzero(sub)
            if len(ys) == 0:
                continue
            from src.preprocess import calibrate_stroke, normalize_digit
            crops.append({"norm": calibrate_stroke(
                normalize_digit(sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]))})
        entry = {"line": i + 1, "truth": truth,
                 "cells": [[int(s), int(e)] for s, e in cells], "digits": crops,
                 "count_ok": len(crops) == len(truth)}
        if crops:
            res = _classify(crops, predictor, list(models))
            entry["results"] = res
            widths = [e - s + 1 for s, e in cells]
            entry["flags"] = _flags(cells, res[models[0]]["digits"],
                                    res[models[0]]["confidences"],
                                    float(np.median(widths)) if widths else 0.0)
            if entry["count_ok"]:
                pred = res[models[0]]["number"]
                entry["digit_accuracy"] = round(float(np.mean(
                    [a == b for a, b in zip(pred, truth)])), 4)
                entry["exact"] = pred == truth
        rows.append(entry)
    return {"photo": photo.name, "rotation": rot_name, "line_gap": None,
            "n_lines_found": len(bands), "n_lines_expected": len(numbers), "rows": rows,
            "image": rot}


def main() -> None:
    torch.set_num_threads(1)
    from src.predict import Predictor
    gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    predictor = Predictor(("custom_cnn", "transfer"))
    out = {"photos": []}
    for item in gt["photos"]:
        photo = SAMPLES_DIR / "real" / item["file"]
        if not photo.exists():
            print("missing", photo)
            continue
        res = read_labelled(photo, item["numbers"], predictor, ("custom_cnn", "transfer"),
                            forced=item.get("rotation", "auto"))
        print(f"\n{res['photo']}: {res['n_lines_found']}/{res['n_lines_expected']} lines, "
              f"rotation {res['rotation']}, line gap {res['line_gap']}")
        for row in res["rows"]:
            if not row.get("results"):
                print(f"  line {row['line']}: no cells")
                continue
            for m in ("custom_cnn", "transfer"):
                r = row["results"][m]
                ok = r["number"] == row["truth"]
                print(f"  line {row['line']} {m:11s}: {r['number']:>12s} truth {row['truth']:>12s} "
                      f"{'OK ' if ok else 'MISS'} conf {r['mean_confidence']:.2f} "
                      f"cells {len(row['digits'])}/{len(row['truth'])}")
            if row.get("flags"):
                print("      flags:", "; ".join(row["flags"][:3]))
        cv2.imwrite(str(REPORT_DIR / "figures" / f"{photo.stem}_labelled.png"), res["image"])
        clean_rows = [{k: v for k, v in row.items() if k != "digits"} for row in res["rows"]]
        out["photos"].append({**{k: v for k, v in res.items() if k not in ("image", "rows")},
                              "rows": clean_rows})
    for ph in out["photos"]:
        for m in ("custom_cnn", "transfer"):
            da, fa, n = 0.0, 0, 0
            for row in ph["rows"]:
                if not row.get("count_ok") or "results" not in row:
                    continue
                pred = row["results"][m]["number"]
                da += float(np.mean([a == b for a, b in zip(pred, row["truth"])]))
                fa += int(pred == row["truth"])
                n += 1
            ph.setdefault("summary", {})[m] = {
                "scored_lines": n,
                "digit_accuracy": round(da / n, 4) if n else 0.0,
                "exact_lines": fa}
    (REPORT_DIR / "real_scored.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    print("\nwrote report/real_scored.json")


if __name__ == "__main__":
    main()
