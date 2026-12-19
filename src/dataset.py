"""Torch datasets for the digit images (dataset split + photo crops share one representation)."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _random_affine(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotation, scale, independent x/y stretch, shear and shift."""
    h, w = img.shape[:2]
    angle = rng.uniform(-12, 12)
    scale = rng.uniform(0.82, 1.18)
    sx = rng.uniform(0.85, 1.15)      # independent stretch: a fast thin pen writes tall, narrow
    sy = rng.uniform(0.85, 1.15)      # digits, the dataset is round and thick
    tx = rng.uniform(-2.5, 2.5)
    ty = rng.uniform(-2.5, 2.5)
    shear = rng.uniform(-0.18, 0.18)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    m[0, 0] *= sx
    m[1, 1] *= sy
    m[0, 1] += shear
    m[0, 2] += tx
    m[1, 2] += ty
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _elastic(img: np.ndarray, rng: np.random.Generator, alpha: float = 1.2,
             sigma: float = 2.5) -> np.ndarray:
    """Small elastic warp: handwriting wobbles, printed/dataset strokes do not."""
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    return cv2.remap(img, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _thicken(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stroke-width augmentation: the model must learn shape, not ink thickness.

    Heavy thinning is the important direction here - the training data is thick marker on
    white paper, real handwriting is a thin, fast pen.
    """
    r = rng.random()
    if r < 0.35:                                   # thin once
        return cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
    if r < 0.48:                                   # very thin (two erosions)
        out = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
        return cv2.erode(out, np.ones((2, 2), np.uint8), iterations=1)
    if r < 0.75:                                   # thick once
        return cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
    return img


class DigitDataset(Dataset):
    """x: uint8 (N, 28, 28) already normalised (ink 255 on paper 0); y: int64 (N,)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, size: int = 28, augment: bool = False,
                 channels: int = 1, imagenet_norm: bool = False, seed: int = 42):
        self.x = x
        self.y = y
        self.size = size
        self.augment = augment
        self.channels = channels
        self.imagenet_norm = imagenet_norm
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        img = self.x[i]
        if self.augment:
            img = _random_affine(img, self.rng)
            if self.rng.random() < 0.35:
                img = _elastic(img, self.rng)
            img = _thicken(img, self.rng)
            if self.rng.random() < 0.25:
                noise = self.rng.normal(0, 12, img.shape)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if self.size != img.shape[0]:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        f = img.astype(np.float32) / 255.0
        if self.channels == 3:
            f = np.repeat(f[:, :, None], 3, axis=2)
            if self.imagenet_norm:
                f = (f - IMAGENET_MEAN) / IMAGENET_STD
            t = torch.from_numpy(f.transpose(2, 0, 1))
        else:
            f = (f - 0.1307) / 0.3081
            t = torch.from_numpy(f[None, :, :])
        return t, int(self.y[i])


def load_split(path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["x"], d["y"]
