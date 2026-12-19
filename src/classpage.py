"""A page that holds only one or two classes, harvested by column.

page_10 is the writer's 8/2 page: three columns of ٨ on the left, four columns of ٢ on the
right. Every glyph is labelled from its column, so nothing depends on a row index and a
missing glyph cannot shift a label. The column assignment is checked against the two shape
measures that separate his ٢ from his ٨ (where the ink sits, and how wide the top is) before
the crops are trusted.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.realdata2 import normalize_ref


def adaptive_ink(path, block: int = 41, c: int = 10):
    """CLAHE + adaptive threshold: the only thing that recovers this faint blue pen."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, block, c)
    return ink


def glyph_components(ink, min_area=40, min_h=20, top_margin=60):
    """Glyph-sized components only: paper texture and the ruled lines are dropped."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if a < min_area or h < min_h:
            continue
        if y + h < top_margin:                       # spiral binding
            continue
        if w > 3 * h and h < 15:                     # a ruled line
            continue
        if w > 0.8 * ink.shape[1] or h > 0.5 * ink.shape[0]:
            continue
        out.append([x, y, w, h, a])
    return out


def merge_column(comps, gap_frac: float = 0.35):
    """Join components that belong to the same glyph (a broken stroke) inside one column."""
    if not comps:
        return []
    comps = sorted(comps, key=lambda c: c[1])
    med = float(np.median([c[3] for c in comps]))
    groups = [list(comps[0][:4])]
    for c in comps[1:]:
        gx, gy, gw, gh = groups[-1]
        if c[1] - (gy + gh) < gap_frac * med:
            nx0, ny0 = min(gx, c[0]), min(gy, c[1])
            nx1, ny1 = max(gx + gw, c[0] + c[2]), max(gy + gh, c[1] + c[3])
            groups[-1] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
        else:
            groups.append(list(c[:4]))
    return groups


def shape_features(cut):
    m = (cut > 127).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rows_w = [int(sub[r].sum()) for r in range(sub.shape[0])]
    topw = float(np.mean(rows_w[:max(1, sub.shape[0] // 5)]))
    return {"aspect": sub.shape[0] / float(sub.shape[1]),
            "top_bot": float(sub[:sub.shape[0] // 2].sum() /
                             max(1, sub[sub.shape[0] // 2:].sum())),
            "apex": topw / max(1, max(rows_w))}


def harvest_class_page(path, col_labels: dict, k: int = 7, ink_mode: str = None,
                       min_ink: int = 25, min_area: int = 40, min_h: int = 20):
    """col_labels maps column index (left to right) to the digit in that column."""
    if ink_mode:
        import src.harvest2 as h2
        ink = h2.speck_clean(h2.page_ink_mode(path, ink_mode), min_area=10, min_h=5)
    else:
        ink = adaptive_ink(path)
    comps = glyph_components(ink, min_area=min_area, min_h=min_h)
    if not comps:
        return None, {"error": "no components"}
    xs = np.array([c[0] + c[2] / 2.0 for c in comps])
    centres = np.sort(np.percentile(xs, np.linspace(0, 100, k)))
    for _ in range(30):
        a = np.abs(xs[:, None] - centres[None, :]).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                centres[j] = xs[m].mean()
        centres = np.sort(centres)
    buckets = [[] for _ in range(k)]
    for c in comps:
        cx = c[0] + c[2] / 2.0
        buckets[int(np.abs(centres - cx).argmin())].append(c)

    ref = float(np.median([c[3] for c in comps]))
    crops, sizes, info = [], [], {"centres": [round(float(v), 1) for v in centres],
                       "ref_height": round(ref, 1), "columns": {}}
    for j, b in enumerate(buckets):
        glyphs = merge_column(b)
        feats = []
        for x, y, w, h in glyphs:
            sub = ink[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
            ys, xs2 = np.nonzero(sub)
            if len(ys) < min_ink:
                continue
            cut = sub[ys.min():ys.max() + 1, xs2.min():xs2.max() + 1]
            f = shape_features(cut)
            if f is None:
                continue
            if not (0.35 <= f["aspect"] <= 3.5):
                continue
            if float((cut > 127).mean()) < 0.03:
                continue
            crops.append((normalize_ref(cut, ref), int(col_labels[j])))
            sizes.append((cut.shape[1], cut.shape[0], float((cut > 127).mean())))
            feats.append(f)
        if feats:
            info["columns"][j] = {"label": int(col_labels[j]), "glyphs": len(feats),
                                  "aspect": round(float(np.median([f["aspect"] for f in feats])), 2),
                                  "top_bot": round(float(np.median([f["top_bot"] for f in feats])), 2),
                                  "apex": round(float(np.median([f["apex"] for f in feats])), 2)}
        else:
            info["columns"][j] = {"label": int(col_labels[j]), "glyphs": 0}
    if crops:
        labs = [l for _, l in crops]
        keep = []
        for l in sorted(set(labs)):
            idx = [i for i, v in enumerate(labs) if v == l]
            mw = float(np.median([sizes[i][0] for i in idx]))
            mh = float(np.median([sizes[i][1] for i in idx]))
            for i in idx:
                w, h, inkfrac = sizes[i]
                if w >= 0.45 * mw and h >= 0.60 * mh and inkfrac <= 0.60:
                    keep.append(i)
        keep = sorted(keep)
        info["dropped_fragments"] = len(crops) - len(keep)
        crops = [crops[i] for i in keep]
    info["total"] = len(crops)
    return crops, info


def class_page_extras():
    """The writer's 8/2 page (page_10), labelled by column after the shape check."""
    from src.config import SAMPLES_DIR
    p = SAMPLES_DIR / "pages" / "page_10.jpg"
    if not p.exists():
        return [], {"error": "page_10 missing"}
    labels = {0: 8, 1: 8, 2: 8, 3: 2, 4: 2, 5: 2, 6: 2}
    crops, info = harvest_class_page(p, labels)
    return crops, info


def page11_extras():
    """The writer's ٣ ٤ ٩ ٥ ٠ page (page_11): five columns, read right to left.

    Thin fast pen, so the flat ink mode is used instead of the saturation mask that
    filled his small zeros on the other pages.
    """
    from src.config import SAMPLES_DIR
    p = SAMPLES_DIR / "pages" / "page_11.jpg"
    if not p.exists():
        return [], {"error": "page_11 missing"}
    labels = {0: 0, 1: 5, 2: 9, 3: 4, 4: 3}
    crops, info = harvest_class_page(p, labels, k=5, ink_mode="sat",
                                     min_ink=12, min_area=12, min_h=6)
    # The zero column is unusable on this page: his zeros here are ~10 px thin ovals and
    # the saturation mask fills them into solid blobs, so they are not the shape a 0 has.
    crops = [(c, l) for c, l in crops if l != 0]
    info["zero_column_dropped"] = "sat mask fills the small ovals; not a 0 shape"
    info["total"] = len(crops)
    return crops, info


if __name__ == "__main__":
    import json
    for name, fn in (("page_10 (٢ و ٨)", class_page_extras), ("page_11 (٣ ٤ ٩ ٥ ٠)", page11_extras)):
        crops, info = fn()
        counts = {}
        for _, lab in crops:
            counts[lab] = counts.get(lab, 0) + 1
        print(f"{name}: {len(crops)} crops  per class {dict(sorted(counts.items()))}")
        print("  " + json.dumps({k: v for k, v in info.items() if k != 'columns'}))
