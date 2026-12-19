"""Clean labelled data from the writer's own pages (v2).

The v1 crops were slivers: the colour mask fragmented neutral-pen ink, cells were forced to
ten and dropped silently, so labels drifted. Here every row must yield exactly ten glyph
groups or it is thrown away, and each glyph is scaled by the row's median glyph height
instead of its own bounding box, so a zero written as a small dot stays small instead of
being blown up into a blob.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

import src.harvest2 as h2
from src.config import SAMPLES_DIR
from src.preprocess import normalize_digit

SIZE = 28
BOX = 20


def normalize_ref(crop: np.ndarray, ref_h: float, size: int = SIZE, box: int = BOX) -> np.ndarray:
    """Scale by a row-level reference height (not the glyph's own box) and centre by mass."""
    h, w = crop.shape[:2]
    if h == 0 or w == 0 or ref_h <= 0:
        return np.zeros((size, size), np.uint8)
    s = float(box) / float(ref_h)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    if max(nh, nw) > size:                       # never let one glyph overflow the frame
        k = size / float(max(nh, nw))
        nh, nw = max(1, int(round(nh * k))), max(1, int(round(nw * k)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    small = (cv2.resize(crop, (nw, nh), interpolation=interp) > 127).astype(np.uint8) * 255
    m = cv2.moments(small, binaryImage=True)
    cy = m["m01"] / m["m00"] if m["m00"] else nh / 2.0
    cx = m["m10"] / m["m00"] if m["m00"] else nw / 2.0
    out = np.zeros((size, size), np.uint8)
    y0 = int(round(size / 2.0 - cy))
    x0 = int(round(size / 2.0 - cx))
    ys0, xs0 = max(0, y0), max(0, x0)
    ye, xe = min(size, y0 + nh), min(size, x0 + nw)
    if ye <= ys0 or xe <= xs0:
        return out
    out[ys0:ye, xs0:xe] = small[ys0 - y0:ys0 - y0 + (ye - ys0), xs0 - x0:xs0 - x0 + (xe - xs0)]
    return out


def row_crops(ink: np.ndarray, row: dict, min_ink: int = 18, min_h_frac: float = 0.25):
    """Cut the glyphs of a kept row; return None when any glyph looks like noise.

    The zero is written as a small dot (6-10 px against a 30-40 px digit height), so a plain
    height filter would throw away every row that ends in a zero. A short group is accepted
    when it is a compact blob (roughly square and at least min_ink pixels of ink).
    """
    boxes = row["groups"]
    if not boxes:
        return None
    med_h = float(np.median([b[3] for b in boxes]))
    subs = []
    for x, y, w, h in boxes:
        y0 = max(0, row["y0"] + y - 2)
        y1 = min(ink.shape[0], row["y0"] + y + h + 2)
        sub = ink[y0:y1, max(0, x - 2):min(ink.shape[1], x + w + 2)]
        ys, xs = np.nonzero(sub)
        if len(ys) < min_ink:
            return None
        cut = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = cut.shape[:2]
        tall_enough = ch >= min_h_frac * med_h
        compact = 0.55 <= (cw / float(ch)) <= 1.8 and int((cut > 127).sum()) >= min_ink
        if not (tall_enough or compact):
            return None
        subs.append(cut)
    return [normalize_ref(c, med_h) for c in subs]


def _grid_fallback(ink: np.ndarray, row: dict, centres, spacing: float, expected: int = 10,
                   max_off: float = 0.75):
    """Rebuild a row from the page's column centres when its components do not group to ten."""
    y0, y1 = row["y0"], row["y1"]
    band = ink[y0:y1 + 1]
    n, _, st, _ = cv2.connectedComponentsWithStats((band > 0).astype(np.uint8), 8)
    comps = [[int(v) for v in st[i]] for i in range(1, n)
             if st[i, 4] >= 4 and st[i, 3] >= max(3, 0.06 * band.shape[0])]
    if not comps:
        return None
    buckets = [[] for _ in range(expected)]
    for x, y, w, h, a in comps:
        cx = x + w / 2.0
        j = int(np.abs(centres - cx).argmin())
        if abs(centres[j] - cx) > max_off * spacing:
            return None
        buckets[j].append([x, y, w, h, a])
    if any(not b for b in buckets):
        return None
    row2 = {"y0": y0, "y1": y1, "groups": []}
    for b in buckets:
        x0 = min(c[0] for c in b)
        gy0 = min(c[1] for c in b)
        x1 = max(c[0] + c[2] for c in b)
        gy1 = max(c[1] + c[3] for c in b)
        row2["groups"].append([x0, gy0, x1 - x0, gy1 - gy0])
    return row_crops(ink, row2, min_ink=18)


def _window_crops(ink: np.ndarray, row: dict, centres, spacing: float, expected: int = 10,
                  min_ink: int = 18):
    """Cut one window per column centre, whatever the components did."""
    y0, y1 = row["y0"], row["y1"]
    band = ink[y0:y1 + 1]
    half = 0.5 * spacing
    subs, heights = [], []
    for c in centres:
        x0 = max(0, int(round(c - half)))
        x1 = min(ink.shape[1], int(round(c + half)))
        sub = band[:, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(ys) < min_ink:
            return None
        cut = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        subs.append(cut)
        heights.append(cut.shape[0])
    med = float(np.median(heights))
    keep = []
    for cut in subs:
        ch, cw = cut.shape[:2]
        if ch >= 0.25 * med or (0.55 <= cw / float(ch) <= 1.8):
            keep.append(cut)
        else:
            return None
    return [normalize_ref(c, med) for c in keep]


MODE_OVERRIDE = {"page_04.jpg": "flat"}     # 'sat' fattens its ink to stroke 3.0 vs AHDD 1.8


def page_rows(path, labels, expected: int = 10, min_ink: int = 18, mode=None):
    """Every row that yields exactly `expected` clean glyphs, labelled in order."""
    if mode:
        ink = h2.speck_clean(h2.page_ink_mode(path, mode))
        rot, rs = h2.rows_of_ink(ink, expected=expected, gap_frac=0.28)
        kept = sum(r["kept"] for r in rs)
    else:
        mode, rot, rs, kept = h2.best_rows_ink(path, expected=expected)
    out = {"file": Path(path).name, "mode": mode, "rows_found": len(rs or []),
           "rows_kept": 0, "rows": [], "from_grid": 0}
    good = []
    for r in rs or []:
        if not r["kept"]:
            continue
        cs = row_crops(rot, r, min_ink=min_ink)
        if cs is None or len(cs) != expected:
            continue
        good.append(r)
        out["rows"].append({"crops": cs, "label": [int(v) for v in labels]})
    if good:
        centres = np.median(
            np.array([[b[0] + b[2] / 2.0 for b in r["groups"]] for r in good]), axis=0)
        spacing = float(np.median(np.diff(centres))) if len(centres) > 1 else 1.0
        for r in rs or []:
            if r in good:
                continue
            cs = _grid_fallback(rot, r, centres, spacing, expected=expected)
            if cs is None:
                cs = _window_crops(rot, r, centres, spacing, expected=expected)
            if cs is not None and len(cs) == expected:
                out["rows"].append({"crops": cs, "label": [int(v) for v in labels]})
                out["from_grid"] += 1
    if out["rows"]:
        ref = float(np.median([np.median([c.shape[0] for c in r["crops"]])
                               for r in out["rows"]]))
        kept_rows = []
        for r in out["rows"]:
            h = float(np.median([c.shape[0] for c in r["crops"]]))
            if not (0.55 * ref <= h <= 1.7 * ref):
                continue
            fr = [float((c > 127).mean()) for c in r["crops"]]
            if min(fr) < 0.015 or max(fr) > 0.62:
                continue
            kept_rows.append(r)
        out["rows"] = kept_rows
    out["rows_kept"] = len(out["rows"])
    return out


def _best_rotation(path, labels, rotations, expected=10):
    best = None
    for rot in rotations:
        p = path
        if rot != "0":
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if rot == "90_ccw":
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif rot == "90_cw":
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif rot == "180":
                img = cv2.rotate(img, cv2.ROTATE_180)
            tmp = Path(tempfile.gettempdir()) / f"rot_{Path(path).stem}_{rot}.jpg"
            cv2.imwrite(str(tmp), img)
            p = tmp
        res = page_rows(p, labels, expected=expected)
        if best is None or res["rows_kept"] > best["rows_kept"]:
            res["rotation"] = rot
            best = res
    return best


PATTERN = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]          # left-to-right on pages 03/04


def all_pages():
    """Every writer page with row labels, plus the two older sheets."""
    pages = []
    for stem in ("page_03", "page_04"):
        p = SAMPLES_DIR / "pages" / f"{stem}.jpg"
        if p.exists():
            res = page_rows(p, PATTERN, mode=MODE_OVERRIDE.get(p.name))
            res["kind"] = "pattern"
            pages.append(res)
    p5 = SAMPLES_DIR / "pages" / "page_05.jpg"
    if p5.exists():
        res = page_rows(p5, [9] * 10)                 # one class per row: fixed up below
        if res["rows_kept"]:
            for i, r in enumerate(res["rows"]):
                r["label"] = [max(0, 9 - i)] * 10
        res["kind"] = "desc"
        pages.append(res)
    gt = json.loads((SAMPLES_DIR / "real_ground_truth.json").read_text(encoding="utf-8"))
    for item in gt["photos"]:
        p = SAMPLES_DIR / "real" / item["file"]
        if not p.exists():
            continue
        rots = ("0", "90_ccw", "90_cw") if item.get("rotation") == "auto" else (item["rotation"],)
        best = None
        for i, num in enumerate(item["numbers"]):
            tmp_gt = {**item, "numbers": [num]}
            path = p
            # harvest each line set together: the sheet's rows are the numbers, in order
        # simpler: label all rows of the sheet with its numbers list, keep what fits
        res = _best_rotation(p, [0] * 10, rots)
        res["kind"] = "list"
        rows = res["rows"][: len(item["numbers"])]
        for r, num in zip(rows, item["numbers"]):
            r["label"] = [int(c) for c in num]
        res["rows"] = [r for r in rows if len(r["label"]) == 10]
        res["rows_kept"] = len(res["rows"])
        res["file"] = item["file"]
        pages.append(res)
    return pages


def summary(pages):
    from collections import Counter
    c = Counter()
    for p in pages:
        for r in p["rows"]:
            for l in r["label"]:
                c[l] += 1
    return {"pages": [{"file": p["file"], "mode": p.get("mode"), "kind": p["kind"],
                       "rows_found": p.get("rows_found"), "rows_kept": p["rows_kept"]}
                      for p in pages],
            "per_class": dict(sorted(c.items())), "total": sum(c.values())}


if __name__ == "__main__":
    pages = all_pages()
    print(json.dumps(summary(pages), indent=1))
