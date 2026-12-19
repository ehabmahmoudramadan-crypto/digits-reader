"""
Whole-page reading: orientation, ruling-line handling and line-by-line segmentation.

A photo may hold several numbers on separate lines, and the page may be rotated in the frame.
This module

1. builds the ink mask (colour separation when the pen is coloured - see preprocess.py),
2. picks the orientation whose horizontal ink profile shows text lines (high variance) rather
   than columns, and resolves the remaining 180-degree ambiguity with the classifier,
3. splits the page into lines with a horizontal projection profile,
4. splits each line into digit cells with a vertical projection profile, so a digit drawn as
   two or three separate strokes still becomes ONE crop,
5. classifies every cell and reports per-digit confidence plus a flag wherever the geometry
   looks wrong.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .config import CLASS_TO_ARABIC
from .predict import _batch
from .preprocess import preprocess_page
from .segment import segment_digits

ROTATIONS = [(None, "0"), (cv2.ROTATE_90_CLOCKWISE, "90_cw"), (cv2.ROTATE_180, "180"),
             (cv2.ROTATE_90_COUNTERCLOCKWISE, "90_ccw")]


def remove_ruling_lines(binary: np.ndarray, min_len_ratio: float = 0.25) -> np.ndarray:
    """Delete long straight rules with a morphological opening (both directions)."""
    h, w = binary.shape[:2]
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(w * min_len_ratio)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, int(h * min_len_ratio))))
    lines = cv2.bitwise_or(cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk),
                           cv2.morphologyEx(binary, cv2.MORPH_OPEN, vk))
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    return cv2.bitwise_and(binary, cv2.bitwise_not(lines))


def remove_border_blobs(binary: np.ndarray) -> np.ndarray:
    """Drop page-edge shadow, the desk or a pen lying on the page: big blobs on the frame."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = binary.shape[:2]
    out = np.zeros_like(binary)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        if area > 0.15 * w * h:
            continue
        if touches and area > 0.002 * w * h:
            continue
        out[labels == i] = 255
    return out


def filter_ink_components(binary: np.ndarray, min_area_ratio: float = 0.06,
                          min_height_ratio: float = 0.35) -> np.ndarray:
    """Drop small print (a brand mark) and thin stray lines before line splitting.

    Components are compared with the median DIGIT on the page, so a 'ROX' logo or a stray pen
    stroke cannot create its own text line.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(float)
    keep = (areas > 30) & (areas < 0.15 * binary.size)
    if keep.sum() == 0:
        return binary
    med_a = float(np.median(areas[keep]))
    med_h = float(np.median(heights[keep]))
    out = np.zeros_like(binary)
    for i in range(1, n):
        a = float(stats[i, cv2.CC_STAT_AREA])
        h = float(stats[i, cv2.CC_STAT_HEIGHT])
        if a < min_area_ratio * med_a or h < min_height_ratio * med_h:
            continue
        out[labels == i] = 255
    return out


def _row_profile(binary: np.ndarray) -> np.ndarray:
    return (binary > 0).sum(axis=1).astype(np.float32)


def line_structure_score(binary: np.ndarray) -> float:
    """How strongly the ink runs in horizontal lines: median width/height of the ink bands.

    Written numbers form wide, short bands when the page is upright and tall, narrow ones when
    it is rotated by 90 degrees, so the aspect ratio of the detected bands decides orientation.
    """
    bands = split_lines(binary)
    if not bands:
        return 0.0
    aspects = []
    for y0, y1 in bands:
        h = max(1, y1 - y0 + 1)
        cols = np.flatnonzero((binary[y0:y1 + 1, :] > 0).sum(axis=0) > 0)
        w = int(cols[-1] - cols[0] + 1) if len(cols) else 0
        aspects.append(w / h)
    return float(np.median(aspects))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs of the True runs in a 1-D boolean array."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[splits + 1]))
    ends = np.concatenate((idx[splits], [idx[-1]]))
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def split_lines(binary: np.ndarray, rel_threshold: float = 0.06,
                min_gap_frac: float = 0.35) -> list[tuple[int, int]]:
    """Split the page into text lines with the horizontal projection profile."""
    prof = _row_profile(binary)
    if prof.max() <= 0:
        return []
    thresh = rel_threshold * prof.max()
    bands = _runs(prof > thresh)
    if not bands:
        return []
    heights = [e - s + 1 for s, e in bands]
    med_h = float(np.median(heights))
    merged = [list(bands[0])]
    for s, e in bands[1:]:
        if s - merged[-1][1] < min_gap_frac * med_h:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def split_cells(band: np.ndarray, rel_threshold: float = 0.08,
                merge_gap_frac: float = 0.15) -> list[tuple[int, int]]:
    """Split one line into digit cells with the vertical projection profile.

    Working on the profile instead of connected components keeps a digit drawn in several
    strokes as one cell, which is what happens in fast handwriting.
    """
    prof = (band > 0).sum(axis=0).astype(np.float32)
    if prof.max() <= 0:
        return []
    thresh = rel_threshold * prof.max()
    cells = _runs(prof > thresh)
    if not cells:
        return []
    widths = [e - s + 1 for s, e in cells]
    med_w = float(np.median(widths))
    merged = [list(cells[0])]
    for s, e in cells[1:]:
        if s - merged[-1][1] < merge_gap_frac * med_w:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        if (e - s + 1) < 0.22 * med_w:
            continue
        ink = int((band[:, s:e + 1] > 0).sum())
        if ink < 25:
            continue
        out.append((s, e))
    return out


def split_wide_cells(band: np.ndarray, cells: list[tuple[int, int]],
                     max_ratio: float = 1.7, depth: int = 2) -> list[tuple[int, int]]:
    """Split a cell that is much wider than its neighbours at its ink valley.

    A cell holding two touching digits is the usual failure on fast handwriting: the projection
    profile never drops below the threshold between them. Cutting at the local ink minimum
    recovers two cells instead of one wide one.
    """
    if not cells:
        return cells
    widths = [e - s + 1 for s, e in cells]
    med = float(np.median(widths))
    out: list[tuple[int, int]] = []
    for s, e in cells:
        if depth > 0 and (e - s + 1) > max_ratio * med:
            prof = (band[:, s:e + 1] > 0).sum(axis=0).astype(np.float32)
            lo = int(0.25 * len(prof))
            hi = int(0.75 * len(prof))
            if hi > lo:
                cut = lo + int(np.argmin(prof[lo:hi]))
                if 0.15 * len(prof) < cut < 0.85 * len(prof):
                    left = split_wide_cells(band, [(s, s + cut)], max_ratio, depth - 1)
                    right = split_wide_cells(band, [(s + cut + 1, e)], max_ratio, depth - 1)
                    out.extend(left + right)
                    continue
        out.append((s, e))
    return out


def _cell_crop(band: np.ndarray, s: int, e: int, pad: int = 2):
    sub = band[:, max(0, s - pad):e + 1 + pad]
    ys, xs = np.nonzero(sub)
    if len(ys) == 0:
        return None
    return sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _flags(cells, labels, confs, median_w) -> list[str]:
    flags = []
    if len(cells) < 3:
        flags.append("very few digits on this line")
    for i, (s, e) in enumerate(cells):
        w = e - s + 1
        if median_w and w > 2.0 * median_w:
            flags.append(f"digit {i + 1}: cell is {w / median_w:.1f}x the median width - "
                         f"two digits may be merged")
        if confs[i] < 0.60:
            flags.append(f"digit {i + 1}: low confidence {confs[i] * 100:.0f}%")
    gaps = [cells[i + 1][0] - cells[i][1] for i in range(len(cells) - 1)]
    if gaps:
        med_gap = float(np.median(gaps))
        for i, g in enumerate(gaps):
            if med_gap > 0 and g > 2.0 * med_gap:
                flags.append(f"wide gap after digit {i + 1} - a digit may be missing")
    return flags


def _classify(cells: list[dict], predictor, models) -> dict:
    res = {}
    for m in models:
        spec = predictor.specs[m]
        xb = _batch(cells, spec)
        with torch.no_grad():
            p = torch.softmax(spec["net"](xb), dim=1)
        conf, pred = p.max(dim=1)
        labels = pred.tolist()
        confs = [round(float(c), 4) for c in conf]
        res[m] = {"digits": labels, "glyphs": [CLASS_TO_ARABIC[d] for d in labels],
                  "confidences": confs, "number": "".join(str(d) for d in labels),
                  "mean_confidence": round(float(np.mean(confs)), 4)}
    return res


def read_page(image, predictor, models=None, page_kwargs: dict | None = None,
              min_cells: int = 2, rotation: str = "auto") -> dict:
    """Read every number on the page, row by row, after choosing the page orientation."""
    models = list(models or predictor.specs.keys())
    pk = {"ink_mode": "colour"}
    pk.update(page_kwargs or {})
    stages = preprocess_page(image, **pk)
    ink = remove_border_blobs(remove_ruling_lines(stages["deskewed"]))

    # orientation: forced by the user, or the rotation whose bands look like text lines
    scored = []
    for code, name in ROTATIONS:
        if rotation != "auto" and name != rotation:
            continue
        rot = ink if code is None else cv2.rotate(ink, code)
        scored.append((line_structure_score(rot), name, rot))
    if not scored:
        for code, name in ROTATIONS:
            rot = ink if code is None else cv2.rotate(ink, code)
            scored.append((line_structure_score(rot), name, rot))
    scored.sort(key=lambda t: -t[0])
    top_score, top_name, top_rot = scored[0]

    def attempt(rot):
        lines = split_lines(rot)
        rows = []
        for (y0, y1) in lines:
            band = rot[y0:y1 + 1, :]
            cells = split_cells(band)
            if len(cells) < min_cells:
                continue
            crops = []
            for s, e in cells:
                crop = _cell_crop(band, s, e)
                if crop is None:
                    continue
                crops.append({"crop": crop, "norm": _normalise(crop)})
            if len(crops) < min_cells:
                continue
            rows.append({"band": (int(y0), int(y1)), "cells": cells, "digits": crops})
        return rows

    def score_rows(rows):
        if not rows:
            return -1.0
        confs = []
        for r in rows:
            for m in models:
                spec = predictor.specs[m]
                with torch.no_grad():
                    p = torch.softmax(spec["net"](_batch(r["digits"], spec)), dim=1)
                confs.extend(p.max(dim=1).values.tolist())
        return float(np.mean(confs)) if confs else -1.0

    candidates = []
    for s, name, rot in scored:
        rows = attempt(rot)
        candidates.append({"rotation": name, "structure": round(s, 5),
                           "rows": len(rows),
                           "digits": int(sum(len(r["digits"]) for r in rows)),
                           "mean_confidence": round(score_rows(rows), 4) if rows else 0.0})
    # keep the best structure orientation, and its 180-degree twin, then choose by confidence
    twin = {"0": "180", "180": "0", "90_cw": "90_ccw", "90_ccw": "90_cw"}[top_name]
    shortlist = [c for c in candidates if c["rotation"] in (top_name, twin)]
    if rotation != "auto":
        shortlist = [c for c in candidates if c["rotation"] == rotation] or shortlist
    best = max(shortlist, key=lambda c: (c["mean_confidence"], c["rows"]))
    code = dict((n, c) for c, n in ROTATIONS)[best["rotation"]]
    rot = ink if code is None else cv2.rotate(ink, code)

    rows = attempt(rot)
    out_rows = []
    for r in rows:
        res = _classify(r["digits"], predictor, models)
        first = res[models[0]]
        widths = [e - s + 1 for s, e in r["cells"]]
        out_rows.append({
            "band": r["band"], "cells": r["cells"], "digits": r["digits"], "results": res,
            "flags": _flags(r["cells"], first["digits"], first["confidences"],
                            float(np.median(widths)) if widths else 0.0),
        })
    return {"stages": stages, "clean": rot, "rotation": best["rotation"],
            "rotation_scores": candidates, "rows": out_rows, "n_rows": len(out_rows),
            "n_digits": int(sum(len(r["digits"]) for r in out_rows))}


def _normalise(crop: np.ndarray) -> np.ndarray:
    from .preprocess import calibrate_stroke, normalize_digit
    return calibrate_stroke(normalize_digit(crop))
