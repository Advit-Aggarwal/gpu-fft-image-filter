"""Builds a before/after contact sheet (PNG) from the pipeline's output.

One row per input image: original | lowpass | highpass | sharpen | bandpass.
Each tile is the centre 512x512 of the image shrunk 2x. Standard library only.

Usage: python3 scripts/make_montage.py data output output/montage.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pgm_to_png import read_pgm, chunk  # noqa: E402
import struct  # noqa: E402
import zlib  # noqa: E402

MODES = ["lowpass", "highpass", "sharpen", "bandpass"]
CELL = 256  # width of each tile
GAP = 4


def scaled(path):
    """Centre 2*CELL x 2*CELL crop of an image, shrunk 2x by 2x2 averaging.

    Showing the full image at thumbnail size would hide (or alias) exactly
    the fine detail the filters act on; this keeps frequencies up to 0.25
    cycles/pixel visible.
    """
    width, height, pixels = read_pgm(path)
    size = min(2 * CELL, width, height) // 2 * 2
    x0, y0 = (width - size) // 2, (height - size) // 2
    rows = []
    for y in range(y0, y0 + size, 2):
        a = pixels[y * width + x0:y * width + x0 + size]
        b = pixels[(y + 1) * width + x0:(y + 1) * width + x0 + size]
        row = bytes((a[x] + a[x + 1] + b[x] + b[x + 1] + 2) // 4
                    for x in range(0, size, 2))
        rows.append(row.ljust(CELL, b"\xff"))
    return rows


def main():
    data_dir, out_dir, out_png = sys.argv[1:4]
    names = sorted(f[:-4] for f in os.listdir(data_dir) if f.endswith(".pgm"))
    sheet_rows = []
    cols = 1 + len(MODES)
    sheet_w = cols * CELL + (cols - 1) * GAP
    for name in names:
        paths = [os.path.join(data_dir, name + ".pgm")] + [
            os.path.join(out_dir, f"{name}_{m}.pgm") for m in MODES]
        tiles = [scaled(p) if os.path.exists(p) else None for p in paths]
        tile_h = max(len(t) for t in tiles if t)
        for y in range(tile_h):
            line = bytearray()
            for i, t in enumerate(tiles):
                if i:
                    line += b"\xff" * GAP
                line += t[y] if t and y < len(t) else b"\xff" * CELL
            sheet_rows.append(bytes(line))
        sheet_rows.extend([b"\xff" * sheet_w] * GAP)
    raw = b"".join(b"\x00" + r for r in sheet_rows)
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", sheet_w, len(sheet_rows),
                                      8, 0, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    open(out_png, "wb").write(png)
    print(f"Saved {out_png} (columns: original, {', '.join(MODES)})")


if __name__ == "__main__":
    main()
