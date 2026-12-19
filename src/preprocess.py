"""
Phase 1/2 preprocessing with OpenCV.

Two levels:

1. Page level (`preprocess_page`) - takes a phone photo and returns clean binary ink:
   grayscale -> polarity check -> illumination flattening (morphological background
   division) -> CLAHE local contrast -> mild unsharp mask -> non-local-means denoising
   -> automatic threshold selection (Otsu, with adaptive thresholding as a validated
   fallback) -> speck removal -> deskew.

2. Digit level (`normalize_digit`) - crop to the ink, scale into a 20x20 box, centre by
   centre of mass inside a 28x28 frame (the MNIST convention).

The SAME `normalize_digit` is applied to every dataset image (data/prepare_data.py) and
to every digit cropped out of a photo (src/segment.py), so training and inference see
exactly the same representation. That is what makes the comparison fair.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import DIGIT_BOX, IMG_SIZE

MAX_SIDE = 1600


# ----------------------------------------------------------------------------- basics
def load_gray(image) -> np.ndarray:
    """Load an image path / BGR array / grayscale array as 8-bit grayscale."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"could not read image: {image}")
        return gray
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def resize_max_side(gray: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = gray.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return gray
    return cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def ensure_dark_ink(gray: np.ndarray) -> np.ndarray:
    """Make the page light and the ink dark (the convention every later step assumes).

    Polarity is decided by Otsu, not by the mean brightness: a dim photo has a dark *paper*
    (mean well below 128) but the ink is still the darker minority. Inverting on the mean
    throws such a photo away, which is exactly the "bad lighting" case that has to work.
    """
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    frac_dark = float((gray < t).mean())
    if frac_dark > 0.5:          # the dark side is the majority -> dark background, light ink
        return cv2.bitwise_not(gray)
    return gray


def illumination_flatten(gray: np.ndarray, ksize: int = 51) -> np.ndarray:
    """Divide the image by a large-kernel morphological close of itself.

    Removes shadows and uneven phone-camera lighting, which is what breaks a global
    threshold on a real photo.
    """
    k = max(3, ksize | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = np.maximum(background, 1)
    flat = cv2.divide(gray, background, scale=255)
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)


def clahe_enhance(gray: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """Local contrast equalisation (CLAHE) - recovers ink in a dark or low-contrast photo."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(gray)


def unsharp(gray: np.ndarray, amount: float = 0.6, sigma: float = 1.2) -> np.ndarray:
    """Mild sharpening; helps a slightly blurred photo survive thresholding."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0)


def load_bgr(image) -> np.ndarray:
    """Load an image path / array as 8-bit BGR (None when the source has no colour)."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"could not read image: {image}")
        return bgr
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGRA2BGR)
    return arr.astype(np.uint8)


def color_ink_mask(bgr: np.ndarray, min_frac: float = 0.0008,
                   max_frac: float = 0.20,
                   fixed_threshold: int = 0) -> tuple[np.ndarray | None, str]:
    """Separate coloured pen ink (blue or red) from grey/black print.

    On lined paper with a blue pen the ruling lines are neutral grey, so B-R (or R-B) isolates
    the handwriting and the rules never enter the binary page. Returns (mask, description);
    mask is None when the ink is not coloured.
    """
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    best = None
    for name, chan in (("blue ink (B-R)", b - r), ("red ink (R-B)", r - b)):
        diff = np.clip(chan, 0, 255).astype(np.uint8)
        if float(diff.max()) < 25:
            continue
        if fixed_threshold:
            _, mask = cv2.threshold(diff, int(fixed_threshold), 255, cv2.THRESH_BINARY)
        else:
            _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        frac = float((mask > 0).mean())
        if min_frac <= frac <= max_frac:
            score = frac
            if best is None or score > best[2]:
                best = (mask, name, score)
    if best is None:
        return None, ""
    return best[0], best[1]


def estimate_noise(gray: np.ndarray) -> float:
    """Rough sensor-noise estimate (robust std of the Laplacian)."""
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(np.median(np.abs(lap)) * 1.4826)


def denoise_gray(gray: np.ndarray, strength: str | float = "auto") -> np.ndarray:
    """Non-local-means denoising with a strength derived from the measured noise level."""
    if strength == "auto":
        h = float(np.clip(estimate_noise(gray) * 0.55, 3.0, 22.0))
    else:
        h = float(strength)
    return cv2.fastNlMeansDenoising(gray, None, h, 7, 21)


def binarize(gray: np.ndarray, block: int = 0) -> np.ndarray:
    """Otsu (global, block=0) or adaptive Gaussian threshold; returns ink = 255, paper = 0."""
    if block and block >= 3:
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block | 1, 10)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return th


def denoise(binary: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Median filter to kill salt-and-pepper noise, then a small opening."""
    out = cv2.medianBlur(binary, 3)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, k)


def _plausibility(binary: np.ndarray) -> float:
    """Score a binary page: 1.0 = sane ink coverage and a sane number of blobs."""
    if binary.size == 0:
        return 0.0
    ink = float((binary > 127).mean())
    if ink < 0.002 or ink > 0.45:
        return 0.0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return 0.0
    big = int((areas > 0.0002 * binary.size).sum())
    score = 1.0
    if ink < 0.004:
        score -= 0.4
    if ink > 0.30:
        score -= 0.5
    if big == 0:
        return 0.0
    if big > 80:                      # noise is being read as ink
        score -= 0.6
    if big < 2:
        score -= 0.2
    return max(0.0, score)


def choose_threshold(gray: np.ndarray, method: str = "auto") -> tuple[np.ndarray, str, dict]:
    """Otsu, adaptive, or 'auto' = both, keep the one that looks like a page of digits."""
    candidates = {}
    if method in ("auto", "otsu"):
        candidates["otsu"] = binarize(gray)
    if method in ("auto", "adaptive"):
        block = max(15, (min(gray.shape) // 12) | 1)
        candidates["adaptive"] = binarize(gray, block=block)
    scores = {k: _plausibility(v) for k, v in candidates.items()}
    if method == "otsu":
        chosen = "otsu"
    elif method == "adaptive":
        chosen = "adaptive"
    else:
        chosen = max(scores, key=scores.get)
        if scores[chosen] <= 0.0:      # nothing sane: fall back to the less destructive one
            chosen = "adaptive"
    return candidates[chosen], chosen, scores


def estimate_skew(binary: np.ndarray) -> float:
    """Estimate the page tilt (degrees) from the ink pixels; 0.0 when it cannot be measured."""
    pts = cv2.findNonZero(binary)
    if pts is None or len(pts) < 50:
        return 0.0
    (_, _), (_, _), angle = cv2.minAreaRect(pts)
    if angle > 45.0:
        angle -= 90.0
    if angle < -45.0:
        angle += 90.0
    return float(np.clip(angle, -20.0, 20.0))


def deskew(binary: np.ndarray, angle: float | None = None,
           gray: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Rotate the page so the baseline is horizontal. Returns (image, applied_angle)."""
    if angle is None:
        angle = estimate_skew(binary)
    if abs(angle) < 0.4:
        return (binary if gray is None else gray), 0.0
    h, w = (binary if gray is None else gray).shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    if gray is None:
        out = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        out = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    return out, float(angle)


# --------------------------------------------------------------- digit normalisation
def _center_of_mass(img: np.ndarray) -> tuple[float, float]:
    m = cv2.moments(img, binaryImage=True)
    if m["m00"] == 0:
        h, w = img.shape
        return h / 2.0, w / 2.0
    return m["m01"] / m["m00"], m["m10"] / m["m00"]


def normalize_digit(binary_digit: np.ndarray, size: int = IMG_SIZE,
                    box: int = DIGIT_BOX) -> np.ndarray:
    """Crop to the ink, scale into a `box`x`box` frame, centre it by centre of mass.

    Input: ink = 255, paper = 0 (any size). Output: uint8 `size`x`size`,
    ink = 255, paper = 0, digit centred by its centre of mass.
    """
    binimg = np.asarray(binary_digit, dtype=np.uint8)
    if binimg.ndim == 3:
        binimg = load_gray(binimg)
    if binimg.max() <= 1:  # 0/1 input
        binimg = (binimg > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(binimg > 127)
    out = np.zeros((size, size), dtype=np.uint8)
    if len(ys) == 0:
        return out
    crop = binimg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = float(box) / float(max(h, w))
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    small = cv2.resize(crop, (nw, nh), interpolation=interp)
    small = (small > 127).astype(np.uint8) * 255
    cy, cx = _center_of_mass(small)
    y0 = int(round(size / 2.0 - cy))
    x0 = int(round(size / 2.0 - cx))
    ys0, xs0 = max(0, y0), max(0, x0)
    ye, xe = min(size, y0 + nh), min(size, x0 + nw)
    if ye <= ys0 or xe <= xs0:
        return out
    sy0, sx0 = ys0 - y0, xs0 - x0
    patch = small[sy0:sy0 + (ye - ys0), sx0:sx0 + (xe - xs0)]
    out[ys0:ye, xs0:xe] = np.maximum(out[ys0:ye, xs0:xe], patch)
    return out


def stroke_width(img: np.ndarray) -> float:
    """Mean stroke width in pixels: 2 * area / perimeter (exact for a long thin stroke)."""
    ink = (np.asarray(img) > 127).astype(np.uint8) * 255
    if ink.sum() == 0:
        return 0.0
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter <= 0:
        return 0.0
    return float(2.0 * ink.sum() / 255.0 / perimeter)


def calibrate_stroke(norm: np.ndarray, lo: float = 2.0, hi: float = 4.5,
                     max_iter: int = 2) -> np.ndarray:
    """Thicken a too-thin pen stroke into the range the dataset was trained on.

    AHDD is thick marker (median stroke 2.7 px at 28x28, p75 3.8 px); a fast thin pen gives
    ~1 px strokes the model never saw. Only thin strokes are corrected, and the crop is kept
    unchanged if the correction would destroy it.
    """
    out = norm
    ink0 = int((out > 127).sum())
    if ink0 == 0:
        return out
    for _ in range(max_iter):
        w = stroke_width(out)
        if w <= 0 or w >= lo:
            break
        out = cv2.dilate(out, np.ones((2, 2), np.uint8), iterations=1)
    if int((out > 127).sum()) < 0.3 * ink0:
        return norm
    return out


# ------------------------------------------------------------------- full pipeline
def preprocess_page(image, use_clahe: bool = True, use_unsharp: bool = True,
                    threshold: str = "auto", denoise_strength: str | float = "auto",
                    max_side: int = MAX_SIDE, do_deskew: bool = True,
                    ink_mode: str = "gray", ink_threshold: int = 0) -> dict:
    """Full page pipeline for one photo. Returns every intermediate stage for display.

    ink_mode: "auto" (use colour separation when the pen is coloured), "colour" or "gray".
    """
    bgr = load_bgr(image)
    color_binary, color_desc = (None, "")
    if ink_mode in ("auto", "colour", "color"):
        color_binary, color_desc = color_ink_mask(bgr, fixed_threshold=ink_threshold)
        if ink_mode == "colour" and color_binary is None:
            color_desc = "colour requested but no coloured ink found - falling back to grayscale"
    gray = ensure_dark_ink(load_gray(bgr))
    gray = resize_max_side(gray, max_side)
    noise = estimate_noise(gray)

    if color_binary is not None:
        binary = cv2.medianBlur(color_binary, 3)
        if max(gray.shape) > max_side:
            binary = resize_max_side(binary, max_side)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if do_deskew:
            rotated, angle = deskew(binary)
            rotated_gray, _ = deskew(None, angle, gray) if abs(angle) >= 0.4 else (gray, 0.0)
        else:
            rotated, angle, rotated_gray = binary, 0.0, gray
        return {
            "gray": gray, "flattened": gray, "enhanced": gray, "denoised": binary,
            "binary": binary, "deskewed": rotated, "deskewed_gray": rotated_gray,
            "skew_angle": angle, "threshold_method": f"colour separation: {color_desc}",
            "threshold_scores": {}, "noise_estimate": round(noise, 2),
        }
    flat = illumination_flatten(gray)
    enhanced = clahe_enhance(flat) if use_clahe else flat
    if use_unsharp:
        enhanced = unsharp(enhanced)
    den = denoise_gray(enhanced, denoise_strength)
    binary_raw, method, scores = choose_threshold(den, threshold)
    binary = denoise(binary_raw)
    if do_deskew:
        rotated, angle = deskew(binary)
        rotated_gray, _ = deskew(None, angle, gray) if abs(angle) >= 0.4 else (gray, 0.0)
    else:
        rotated, angle, rotated_gray = binary, 0.0, gray
    return {
        "gray": gray,
        "flattened": flat,
        "enhanced": enhanced,
        "denoised": den,
        "binary": binary,
        "deskewed": rotated,
        "deskewed_gray": rotated_gray,
        "skew_angle": angle,
        "threshold_method": method,
        "threshold_scores": scores,
        "noise_estimate": round(noise, 2),
    }
