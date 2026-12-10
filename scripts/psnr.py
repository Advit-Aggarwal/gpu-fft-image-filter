"""Peak signal-to-noise ratio between two same-size 8-bit PGM images.

Usage: python3 scripts/psnr.py test.pgm reference.pgm
Prints the PSNR in dB (higher = closer to the reference).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pgm_to_png import read_pgm  # noqa: E402


def psnr(path_a, path_b):
    wa, ha, a = read_pgm(path_a)
    wb, hb, b = read_pgm(path_b)
    if (wa, ha) != (wb, hb):
        raise ValueError("images have different sizes")
    mse = sum((x - y) * (x - y) for x, y in zip(a, b)) / len(a)
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(f"{psnr(sys.argv[1], sys.argv[2]):.2f}")
