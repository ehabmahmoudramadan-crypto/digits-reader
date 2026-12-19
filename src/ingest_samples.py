"""
Phase 1 (the student's own handwriting): fold photographed sheets into the dataset.

1. put the photos in samples/raw/
2. list them in samples/labels.csv  (two columns: file,number  - the true digits in order)
3. run:  python3 -m src.ingest_samples
4. run:  python3 data/prepare_data.py   (it appends the new crops to the training split)

Every photo is segmented with the same pipeline used at prediction time, so a photo that
segments badly is reported here instead of silently poisoning the training data.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARABIC_DIGITS, DATA_PROC, DOCS_DIR, SAMPLES_DIR, to_latin  # noqa: E402
from src.preprocess import preprocess_page  # noqa: E402
from src.segment import annotate, segment_digits  # noqa: E402

LABELS_CSV = SAMPLES_DIR / "labels.csv"


def main() -> None:
    if not LABELS_CSV.exists():
        print(f"no {LABELS_CSV} yet. Create it with the header 'file,number' and one row per "
              f"photo, for example:\n  file,number\n  sheet_01.jpg,0123456789")
        return
    out_dir = DOCS_DIR / "user_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    xs, ys, rows = [], [], []
    with LABELS_CSV.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("file") or "").strip()
            number = to_latin((row.get("number") or "").strip())
            if not name or not number:
                continue
            path = SAMPLES_DIR / "raw" / name
            if not path.exists():
                print(f"  missing file: {path}")
                rows.append({"file": name, "expected": number, "status": "file missing"})
                continue
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            stages = preprocess_page(img)
            digits = segment_digits(stages["deskewed"])
            status = "ok" if len(digits) == len(number) else f"count mismatch ({len(digits)})"
            if len(digits) == len(number):
                for d, ch in zip(digits, number):
                    xs.append(d["norm"])
                    ys.append(int(ch))
            vis = annotate(img, digits, [str(d) for d in digits], stages["skew_angle"])
            cv2.imwrite(str(out_dir / f"{path.stem}_detected.jpg"), vis)
            rows.append({"file": name, "expected": number, "detected": len(digits),
                         "status": status})
            print(f"  {name}: expected {len(number)} digits, detected {len(digits)} -> {status}")

    if xs:
        np.savez_compressed(DATA_PROC / "user_samples.npz", x=np.stack(xs), y=np.array(ys),
                            labels=np.array(ys))
        print(f"saved {len(xs)} digit crops to {DATA_PROC / 'user_samples.npz'}")
    (DATA_PROC / "user_samples_report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("re-run `python3 data/prepare_data.py` to include them in the training split.")


if __name__ == "__main__":
    main()
