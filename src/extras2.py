"""Zero/one extras (page_08 columns, page_09 zeros) in the same representation as realdata2."""
from __future__ import annotations

import numpy as np

import src.harvest2 as h2
from src.config import SAMPLES_DIR
from src.realdata2 import normalize_ref


def _comps(ink: np.ndarray, min_area: int = 12):
    n, _, st, _ = cv2_components(ink)
    out = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if a >= min_area:
            out.append([x, y, w, h, a])
    return out


def cv2_components(ink):
    import cv2
    return cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)


def _crop(ink, x, y, w, h, pad=3):
    import cv2
    sub = ink[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    ys, xs = np.nonzero(sub)
    if len(ys) < 8:
        return None
    return sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def zero_one_extras():
    """page_08 = columns of ones then zeros; page_09 = a page of zeros only."""
    out, stats = [], {}
    p8 = SAMPLES_DIR / "pages" / "page_08.jpg"
    if p8.exists():
        ink = h2.speck_clean(h2.page_ink_mode(p8, "sat"), min_area=12, min_h=4)
        comps = _comps(ink)
        comps.sort(key=lambda c: c[0])
        cols, cur = [], [comps[0]] if comps else []
        for c in comps[1:]:
            if c[0] - cur[-1][0] > 45:
                cols.append(cur)
                cur = [c]
            else:
                cur.append(c)
        if cur:
            cols.append(cur)
        col_meds = [float(np.median([c[3] for c in col])) for col in cols]
        ref = max(col_meds) if col_meds else 30.0        # the ones' height sets the scale
        n1 = n0 = rej = 0
        for col in cols:
            med = float(np.median([c[3] for c in col]))
            is_one = med >= 0.55 * ref
            for x, y, w, h, a in col:
                if is_one and (h < 24 or a < 100):
                    rej += 1
                    continue
                if (not is_one) and (a < 10 or h > 0.7 * ref):
                    rej += 1
                    continue
                c = _crop(ink, x, y, w, h)
                if c is None:
                    rej += 1
                    continue
                out.append((normalize_ref(c, ref), 1 if is_one else 0))
                n1 += is_one
                n0 += not is_one
        stats["page_08"] = {"ones": n1, "zeros": n0, "rejected": rej, "columns": len(cols),
                            "ref_height": round(ref, 1)}
    p9 = SAMPLES_DIR / "pages" / "page_09.jpg"
    if p9.exists():
        ink = h2.speck_clean(h2.page_ink_mode(p9, "sat"), min_area=12, min_h=4)
        comps = _comps(ink)
        ref = float(np.median([c[3] for c in comps])) if comps else 20.0
        n0 = rej = 0
        for x, y, w, h, a in comps:
            if a < 12 or h > 1.2 * ref:
                rej += 1
                continue
            c = _crop(ink, x, y, w, h)
            if c is None:
                rej += 1
                continue
            out.append((normalize_ref(c, ref), 0))
            n0 += 1
        stats["page_09"] = {"zeros": n0, "rejected": rej, "components": len(comps),
                            "ref_height": round(ref, 1)}
    return out, stats


if __name__ == "__main__":
    import json
    ex, st = zero_one_extras()
    print(json.dumps(st, indent=1))
    print("total extras", len(ex), "ones", sum(l for _, l in ex), "zeros",
          sum(1 for _, l in ex if l == 0))
