"""
Phase 2 digit segmentation: find the digits of a multi-digit number in a photo,
put them in reading order, crop, pad, centre and resize each one for the models.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import IMG_SIZE
from .preprocess import calibrate_stroke, normalize_digit, preprocess_page


def _box_from_contour(c):
    x, y, w, h = cv2.boundingRect(c)
    return [int(x), int(y), int(w), int(h)]


def _merge_boxes(boxes: list[list[int]], median_h: float,
                 median_a: float = 0.0) -> list[list[int]]:
    """Merge boxes that belong to the same digit (a broken stroke, a dot on a loop)."""
    if not boxes:
        return []
    median_w = float(np.median([b[2] for b in boxes]))
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [boxes[0][:]]
    for x, y, w, h in boxes[1:]:
        px, py, pw, ph = merged[-1]
        ox = min(px + pw, x + w) - max(px, x)
        oy = min(py + ph, y + h) - max(py, y)
        overlap_x = ox > 0.55 * min(pw, w)
        touching = (ox >= -0.25 * median_w and oy > 0.55 * min(ph, h)
                    and max(px + pw, x + w) - min(px, x) <= 1.45 * median_w)
        close_y = oy > -0.25 * median_h and oy > 0
        if (overlap_x and close_y) or touching:
            nx0, ny0 = min(px, x), min(py, y)
            nx1, ny1 = max(px + pw, x + w), max(py + ph, y + h)
            merged[-1] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
        else:
            merged.append([int(x), int(y), int(w), int(h)])
    return merged


def segment_digits(binary: np.ndarray, min_area_ratio: float = 0.03,
                   min_height_ratio: float = 0.10,
                   pad_ratio: float = 0.10) -> list[dict]:
    """Detect digit boxes in an ink-is-white binary page and return them left to right.

    The reference size is taken from the LARGEST components (not the median), because a noisy
    photo has more dust specks than digits and a median would then be the size of dust. Small
    glyphs such as ٠ (a dot) still survive the 0.06 / 0.22 thresholds.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    boxes = [_box_from_contour(c) for c in contours]
    boxes = [b for b in boxes if b[2] >= 3 and b[3] >= 3]
    if not boxes:
        return []

    def reference(values: np.ndarray) -> float:
        # the biggest component is a digit (or a merged pair of digits); dust is far smaller
        return float(values.max())

    areas = np.array([b[2] * b[3] for b in boxes], dtype=float)
    heights = np.array([b[3] for b in boxes], dtype=float)
    ref_a = reference(areas)
    ref_h = reference(heights)
    boxes = [b for b in boxes
             if b[3] >= max(5.0, min_height_ratio * ref_h)
             and b[2] * b[3] >= min_area_ratio * ref_a]
    if not boxes:
        return []

    boxes = _merge_boxes(boxes, ref_h, ref_a)
    boxes = [b for b in boxes if b[3] >= max(5.0, 0.6 * min_height_ratio * ref_h)]
    boxes = sorted(boxes, key=lambda b: (b[0], b[1]))

    out = []
    H, W = binary.shape[:2]
    for x, y, w, h in boxes:
        pad = int(round(pad_ratio * max(w, h)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop = binary[y0:y1, x0:x1]
        norm = calibrate_stroke(normalize_digit(crop, size=IMG_SIZE))
        out.append({
            "box": [int(x), int(y), int(w), int(h)],
            "crop": crop,
            "norm": norm,
            "ink_px": int((norm > 127).sum()),
        })
    return out


def segment_image(image, **kwargs) -> tuple[dict, list[dict]]:
    """Run the full page pipeline and the segmentation for one image."""
    stages = preprocess_page(image)
    digits = segment_digits(stages["deskewed"], **kwargs)
    return stages, digits


def annotate(image_bgr: np.ndarray, digits: list[dict], labels: list[str] | None = None,
             angle: float = 0.0) -> np.ndarray:
    """Draw the detected boxes (and predicted labels) on the deskewed photo."""
    vis = image_bgr.copy()
    if abs(angle) >= 0.4:
        h, w = vis.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        vis = cv2.warpAffine(vis, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    for i, d in enumerate(digits):
        x, y, w, h = d["box"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 120), 2)
        if labels is not None and i < len(labels):
            cv2.putText(vis, labels[i], (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 120, 220), 2, cv2.LINE_AA)
    return vis
