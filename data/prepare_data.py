"""
Phase 1: load the AHDD CSVs, run the OpenCV preprocessing pipeline over every image,
split into train/validation/test and cache the arrays.

Run:  python3 data/prepare_data.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_PROC, DATA_RAW, DATASET, SEED  # noqa: E402
from src.preprocess import normalize_digit  # noqa: E402

TRAIN_IMAGES = DATA_RAW / "csvTrainImages 60k x 784.csv"
TRAIN_LABELS = DATA_RAW / "csvTrainLabel 60k x 1.csv"
TEST_IMAGES = DATA_RAW / "csvTestImages.csv"
TEST_LABELS = DATA_RAW / "csvTestLabel 10k x 1.csv"


def ensure_raw() -> None:
    """Unzip the AHDD csv bundle that ships in data/raw, if the csv files are not there yet."""
    if all(p.exists() for p in (TRAIN_IMAGES, TRAIN_LABELS, TEST_IMAGES, TEST_LABELS)):
        return
    bundle = DATA_RAW / "ahdd.zip"
    if not bundle.exists():
        raise SystemExit(f"neither the csv files nor {bundle} are in data/raw")
    import zipfile
    print(f"extracting {bundle.name} into data/raw (about 124 MB, one time) ...")
    with zipfile.ZipFile(bundle) as zf:
        zf.extractall(DATA_RAW)


def load_csv(images_path: Path, labels_path: Path):
    x = pd.read_csv(images_path, header=None).to_numpy(dtype=np.uint8)
    y = pd.read_csv(labels_path, header=None).iloc[:, 0].to_numpy(dtype=np.int64)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"{images_path.name}: {x.shape[0]} rows vs {y.shape[0]} labels")
    return x.reshape(-1, 28, 28), y


def preprocess_all(x: np.ndarray, tag: str) -> np.ndarray:
    out = np.zeros_like(x)
    t0 = time.time()
    for i in range(len(x)):
        out[i] = normalize_digit(x[i])
        if (i + 1) % 10000 == 0:
            print(f"  {tag}: {i + 1}/{len(x)}  ({time.time() - t0:.1f}s)", flush=True)
    return out


def main() -> None:
    ensure_raw()
    rng = np.random.default_rng(SEED)
    print("loading AHDD csv files ...")
    xtr, ytr = load_csv(TRAIN_IMAGES, TRAIN_LABELS)
    xte, yte = load_csv(TEST_IMAGES, TEST_LABELS)
    print(f"  train {xtr.shape}  test {xte.shape}")

    # the AHDD csv rows are ordered by class (0..9 repeating) -> shuffle before splitting
    order = rng.permutation(len(ytr))
    xtr, ytr = xtr[order], ytr[order]

    n_val = 6000
    x_val, y_val = xtr[:n_val], ytr[:n_val]
    x_train, y_train = xtr[n_val:], ytr[n_val:]

    user_path = DATA_PROC / "user_samples.npz"
    if user_path.exists() and "--no-user-samples" not in sys.argv:
        us = np.load(user_path)
        x_train = np.concatenate([x_train, us["x"]])
        y_train = np.concatenate([y_train, us["y"]])
        print(f"  + {len(us['y'])} digit crops from the student's own photographed samples")

    print("preprocessing with OpenCV (threshold, denoise, crop, centre, resize) ...")
    x_train = preprocess_all(x_train, "train")
    x_val = preprocess_all(x_val, "val")
    x_test, y_test = preprocess_all(xte, "test"), yte

    for name, (x, y) in {"train": (x_train, y_train), "val": (x_val, y_val),
                         "test": (x_test, y_test)}.items():
        np.savez_compressed(DATA_PROC / f"{name}.npz", x=x, y=y)
        counts = np.bincount(y, minlength=10).tolist()
        print(f"  saved {name}.npz  n={len(y)}  per-class={counts}")

    meta = {
        "dataset": DATASET,
        "split": {"train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test))},
        "per_class": {s: np.bincount(y, minlength=10).tolist()
                      for s, y in {"train": y_train, "val": y_val, "test": y_test}.items()},
        "preprocessing": "cv2 grayscale -> illumination flatten -> Otsu threshold -> median/opening "
                         "denoise -> crop to ink -> scale into 20x20 -> centre by centre of mass in 28x28",
        "seed": SEED,
        "note": "AHDD test split (10,000 images) is kept untouched for final evaluation only.",
    }
    (DATA_PROC / "split_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
