"""Robust page -> labelled digit harvest (v2).

Why v2: the v1 harvester used the *colour* mask (B-R) first. On these pages the pen is
almost neutral (mean B-R ~8, saturation ~11), so that mask thresholded noise and the ink
came out in fragments: the crops were slivers and dashes, and the label order drifted
whenever a cell was dropped. Everything downstream (fine-tuning at ~33%) was fighting
that, not the model.

v2 does the obvious thing instead:
  * ink = grey, background-divided, Otsu, with a hard grey ceiling so the faint printed
    worksheet text never enters the mask;
  * per row, connected components are merged by horizontal gap into glyph groups;
  * a row is kept only when it has exactly `expected` groups, so every label is in the
    right place. No guessing, no index drift.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.preprocess import normalize_digit, stroke_width


# --------------------------------------------------------------------------- page -> ink
def page_ink(path, grey_ceiling: int = 150) -> np.ndarray:
    """Binary page: ink = 255, paper = 0, printed worksheet text removed."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if max(h, w) > 1600:
        s = 1600.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    k = max(15, (min(gray.shape) // 12) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    flat = cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)
    flat = cv2.GaussianBlur(flat, (3, 3), 0)
    _, ink = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink[gray > grey_ceiling] = 0                       # drop the faint printed text
    ink = cv2.medianBlur(ink, 3)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return _drop_border(ink)


def _drop_border(ink: np.ndarray, frac: float = 0.01) -> np.ndarray:
    """Remove components that are clipped by the page edge (paper edges, ruler lines)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    h, w = ink.shape
    out = ink.copy()
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if x <= 1 or y <= 1 or x + ww >= w - 1 or y + hh >= h - 1:
            out[lab == i] = 0
        elif ww > 0.6 * w or hh > 0.5 * h:
            out[lab == i] = 0
    return out


# --------------------------------------------------------------------------- deskew
def deskew(ink: np.ndarray, span: float = 20.0, step: float = 1.0):
    """Rotate so the row baselines are horizontal; pick the angle that yields most rows."""
    from src.page import split_lines
    h, w = ink.shape[:2]
    best = (0.0, -1.0)
    for a in np.arange(-span, span + 1e-6, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        prof = (r > 0).sum(1).astype(np.float64)
        if prof.max() <= 0:
            continue
        rows = sum(1 for b in split_lines(r) if b[1] - b[0] + 1 >= 25)
        score = rows + prof.std() / (prof.mean() + 1e-6) * 0.01
        if score > best[1]:
            best = (a, score)
    a = best[0]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0), a


# --------------------------------------------------------------------------- row -> groups
def row_groups(band: np.ndarray, gap_frac: float = 0.28) -> list[list[int]]:
    """Merge components whose horizontal gap is small; return glyph boxes [x, y, w, h]."""
    h = band.shape[0]
    n, _, st, _ = cv2.connectedComponentsWithStats((band > 0).astype(np.uint8), 8)
    comps = [[int(v) for v in st[i]] for i in range(1, n)]
    comps = [c for c in comps if c[4] >= 4 and c[3] >= max(3, 0.06 * h)]
    if not comps:
        return []
    comps.sort(key=lambda c: c[0])
    med_h = float(np.median([c[3] for c in comps]))
    gap_max = gap_frac * med_h
    groups = [comps[0][:4]]
    for c in comps[1:]:
        gx, gy, gw, gh = groups[-1]
        if c[0] - (gx + gw) <= gap_max:
            nx0, ny0 = min(gx, c[0]), min(gy, c[1])
            nx1, ny1 = max(gx + gw, c[0] + c[2]), max(gy + gh, c[1] + c[3])
            groups[-1] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
        else:
            groups.append(c[:4])
    return groups


def rows(path, expected: int = 10, min_h: int = 30, gap_frac: float = 0.28):
    """Return [(band_y0, band_y1, [box, ...], kept: bool)] after deskew."""
    from src.page import split_lines
    ink = page_ink(path)
    rot, angle = deskew(ink)
    out = []
    for y0, y1 in split_lines(rot):
        if y1 - y0 + 1 < min_h:
            continue
        band = rot[y0:y1 + 1]
        g = row_groups(band, gap_frac)
        out.append({"y0": int(y0), "y1": int(y1), "groups": g,
                    "kept": len(g) == expected, "angle": float(angle)})
    return rot, out


def crops_for_row(ink: np.ndarray, row: dict, pad: int = 2):
    """Cut the glyphs of a kept row out of the binary page and normalise them."""
    out = []
    for x, y, w, h in row["groups"]:
        y0 = max(0, row["y0"] + y - pad)
        y1 = min(ink.shape[0], row["y0"] + y + h + pad)
        x0 = max(0, x - pad)
        x1 = min(ink.shape[1], x + w + pad)
        sub = ink[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(ys) < 8:
            continue
        crop = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out.append(normalize_digit(crop))
    return out


def harvest_page(path, labels: list[int], expected: int = 10, gap_frac: float = 0.28):
    """Kept rows only: every row that has exactly `expected` glyph groups, labelled in order."""
    ink, rows_ = rows(path, expected=expected, gap_frac=gap_frac)
    kept, dropped = [], 0
    for r in rows_:
        if not r["kept"]:
            dropped += 1
            continue
        cs = crops_for_row(ink, r)
        if len(cs) != expected:
            dropped += 1
            continue
        kept.append({"crops": cs, "label": [int(v) for v in labels]})
    return {"file": str(path), "rows": kept, "dropped_rows": dropped,
            "total_rows": len(rows_), "ink": ink}


# --------------------------------------------------------------------- ink variants
def _binarize(gray: np.ndarray, clahe: bool) -> np.ndarray:
    g = gray
    if clahe:
        g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    k = max(15, (min(g.shape) // 12) | 1)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    flat = cv2.normalize(cv2.divide(g, np.maximum(bg, 1), scale=255), None, 0, 255,
                         cv2.NORM_MINMAX)
    _, ink = cv2.threshold(cv2.GaussianBlur(flat, (3, 3), 0), 0, 255,
                           cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink[gray > 150] = 0
    return cv2.medianBlur(ink, 3)


def _blue_mask(bgr: np.ndarray) -> np.ndarray:
    b, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    d = np.clip(b - r, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def page_ink_mode(path, mode: str) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    h, w = bgr.shape[:2]
    if max(h, w) > 1600:
        s = 1600.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if mode == "sat":
        ink = _blue_mask(bgr)
    elif mode == "clahe":
        ink = _binarize(gray, clahe=True)
    elif mode == "grey":
        t, _ = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = ((gray < min(max(t, 140), 190)).astype(np.uint8)) * 255
    elif mode == "adapt":
        g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 41, 10)
    else:
        ink = _binarize(gray, clahe=False)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return _drop_border(ink)


def speck_clean(ink: np.ndarray, min_area: int = 14, min_h: int = 4) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = ink.copy()
    for i in range(1, n):
        if st[i, 4] < min_area or st[i, 3] < min_h:
            out[lab == i] = 0
    return out


def rows_of_ink(ink: np.ndarray, expected: int = 10, gap_frac: float = 0.28, min_h: int = 30):
    from src.page import split_lines
    rot, angle = deskew(ink)
    out = []
    for y0, y1 in split_lines(rot):
        if y1 - y0 + 1 < min_h:
            continue
        band = rot[y0:y1 + 1]
        g = row_groups(band, gap_frac)
        out.append({"y0": int(y0), "y1": int(y1), "groups": g,
                    "kept": len(g) == expected, "angle": float(angle)})
    return rot, out


def best_rows_ink(path, expected: int = 10, gap_frac: float = 0.28):
    """Pick the ink variant that recovers the most complete rows."""
    best = None
    for mode in ("flat", "clahe", "sat", "adapt", "grey"):
        ink = speck_clean(page_ink_mode(path, mode))
        if int((ink > 0).sum()) < 300:
            continue
        for gf in (0.22, 0.28, 0.36, 0.46):
            rot, rs = rows_of_ink(ink, expected=expected, gap_frac=gf)
            kept = sum(r["kept"] for r in rs)
            if best is None or kept > best[0]:
                best = (kept, mode, rot, rs, gf)
    if best is None:
        return None, None, None, 0
    return best[1], best[2], best[3], best[0]


# ------------------------------------------------------------------- grid-based rows
def _kmeans_1d(vals: np.ndarray, k: int, iters: int = 30) -> np.ndarray:
    v = np.sort(np.asarray(vals, dtype=np.float64))
    if len(v) < k:
        return v
    c = np.percentile(v, np.linspace(0, 100, k))
    for _ in range(iters):
        d = np.abs(v[:, None] - c[None, :])
        a = d.argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = v[m].mean()
    return np.sort(c)


def grid_rows(path, expected: int = 10, min_h: int = 30):
    """Rows cut by a learned column grid (see docstring in report/ft2 notes)."""
    from src.page import split_lines
    best = None
    for mode in ("flat", "sat", "clahe", "adapt"):
        ink = speck_clean(page_ink_mode(path, mode))
        if int((ink > 0).sum()) < 300:
            continue
        rot, angle = deskew(ink)
        bands = [(y0, y1) for y0, y1 in split_lines(rot) if y1 - y0 + 1 >= min_h]
        if not bands:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats((rot > 0).astype(np.uint8), 8)
        comps = [[int(v) for v in st[i]] for i in range(1, n) if st[i, 4] >= 4]
        if not comps:
            continue
        centres = [c[0] + c[2] / 2.0 for c in comps]
        cols = _kmeans_1d(np.array(centres), expected)
        out = []
        for y0, y1 in bands:
            band_h = y1 - y0 + 1
            mine = [c for c in comps if y0 <= c[1] + c[3] / 2.0 <= y1]
            mine = [c for c in mine if c[3] >= max(3, 0.06 * band_h)]
            if not mine:
                continue
            buckets = [[] for _ in range(expected)]
            for c in mine:
                cx = c[0] + c[2] / 2.0
                buckets[int(np.abs(cols - cx).argmin())].append(c)
            if any(not b for b in buckets):
                out.append({"y0": y0, "y1": y1, "groups": [], "kept": False})
                continue
            groups = []
            for b in buckets:
                x0 = min(c[0] for c in b)
                gy0 = min(c[1] for c in b)
                x1 = max(c[0] + c[2] for c in b)
                gy1 = max(c[1] + c[3] for c in b)
                groups.append([x0, gy0, x1 - x0, gy1 - gy0])
            out.append({"y0": y0, "y1": y1, "groups": groups, "kept": True})
        kept = sum(r["kept"] for r in out)
        if best is None or kept > best[0]:
            best = (kept, mode, rot, out)
    if best is None:
        return None, None, None, 0
    return best[1], best[2], best[3], best[0]
