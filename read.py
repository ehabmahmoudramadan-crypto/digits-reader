"""Read one handwritten line of digits from a photo.

    python read.py samples/test/test_page_1_bright.jpg

Same thing as `python -m src.read_line --image <path>`; this wrapper exists so the path can
be the first argument. Add --json for machine-readable output.
"""
import sys

from src.read_line import main as read_main

if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        sys.argv = [sys.argv[0], "--image", sys.argv[1]] + sys.argv[2:]
    read_main()
