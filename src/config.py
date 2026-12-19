"""Central paths and constants for the Arabic-Indic handwritten number recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
SAMPLES_DIR = ROOT / "samples"
DEMO_DIR = ROOT / "demo" / "images"
DOCS_DIR = ROOT / "docs"

for d in (DATA_PROC, MODELS_DIR, FIG_DIR, SAMPLES_DIR, DEMO_DIR, DOCS_DIR):
    d.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 28            # model input size for the custom CNN
DIGIT_BOX = 20           # digit is scaled into a 20x20 box inside the 28x28 frame
TRANSFER_SIZE = 96       # model input size for MobileNetV2
NUM_CLASSES = 10
SEED = 42

ARABIC_DIGITS = "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"  # ٠١٢٣٤٥٦٧٨٩
LATIN_DIGITS = "0123456789"

# class index -> the glyph used to display it
CLASS_TO_ARABIC = {i: ARABIC_DIGITS[i] for i in range(10)}


def to_arabic(number) -> str:
    """'2025' -> '٢٠٢٥' (digit-by-digit, keeps order left-to-right)."""
    return "".join(ARABIC_DIGITS[int(c)] if c.isdigit() else c for c in str(number))


def to_latin(number) -> str:
    """'٢٠٢٥' -> '2025'."""
    out = []
    for ch in str(number):
        if ch in ARABIC_DIGITS:
            out.append(LATIN_DIGITS[ARABIC_DIGITS.index(ch)])
        else:
            out.append(ch)
    return "".join(out)


DATASET = {
    "name": "AHDD - Arabic Handwritten Digits Dataset",
    "authors": "El-Sawy, A., Loey, M., Hazem, E. B.",
    "paper": "El-Sawy, A., Loey, M., & Hazem, E. B. (2016). Arabic Handwritten Digits Dataset. "
             "arXiv preprint arXiv:1611.06704. (Machine Learning and Deep Learning approaches for "
             "Arabic Handwritten Digits Recognition)",
    "url": "https://github.com/mloey/Arabic-Handwritten-Digits-Dataset",
    "download": "https://raw.githubusercontent.com/mloey/Arabic-Handwritten-Digits-Dataset/master/"
                "Arabic%20Handwritten%20Digits%20Dataset%20CSV.zip",
    "content": "60,000 training images + 10,000 test images, 28x28 grayscale (784 pixels per row), "
               "10 balanced classes (٠-٩), 6,000 images per class in each split.",
}
