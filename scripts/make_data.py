"""Builds the input data set in data/ (standard library only).

  sloth.pgm            the photo shipped with the lab (data/Lena.png),
                       converted to grayscale
  sloth_noisy.pgm      the same photo plus Gaussian noise (std. dev. 20,
                       fixed seed), used for the denoising experiment
  zone_plate_1024.pgm  a zone plate: rings whose frequency rises from 0 at
                       the centre to 0.5 cycles/pixel at the edges, so every
                       filter's effect on each frequency is visible at once
  checkerboard_1024.pgm 32-pixel squares: sharp edges with strong harmonics

Usage: python3 scripts/make_data.py [data_dir]
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from png_to_pgm import read_png  # noqa: E402


def write_pgm(path, width, height, pixels):
    with open(path, "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (width, height))
        f.write(bytes(pixels))
    print(f"  {path} ({width}x{height})")


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    print("Building input images:")

    width, height, gray = read_png(os.path.join(data_dir, "Lena.png"))
    write_pgm(os.path.join(data_dir, "sloth.pgm"), width, height, gray)

    rng = random.Random(1)
    noisy = bytearray(len(gray))
    for i, v in enumerate(gray):
        noisy[i] = min(255, max(0, int(round(v + rng.gauss(0.0, 20.0)))))
    write_pgm(os.path.join(data_dir, "sloth_noisy.pgm"), width, height, noisy)

    size = 1024
    zone = bytearray(size * size)
    for y in range(size):
        dy = y - size // 2
        for x in range(size):
            dx = x - size // 2
            # phase = pi r^2 / size  ->  local frequency r / size cycles/pixel
            zone[y * size + x] = int(
                127.5 + 127.5 * math.cos(math.pi * (dx * dx + dy * dy) / size))
    write_pgm(os.path.join(data_dir, "zone_plate_1024.pgm"), size, size, zone)

    checker = bytearray(size * size)
    for y in range(size):
        for x in range(size):
            checker[y * size + x] = 230 if ((x // 32) + (y // 32)) % 2 else 25
    write_pgm(os.path.join(data_dir, "checkerboard_1024.pgm"), size, size,
              checker)


if __name__ == "__main__":
    main()
