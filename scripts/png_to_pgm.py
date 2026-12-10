"""Convert an 8-bit PNG to an 8-bit grayscale PGM (P5).

Uses only the Python standard library (no Pillow needed), so it runs in the
Coursera lab as-is. Supports non-interlaced 8-bit PNGs of colour type
grayscale, gray+alpha, RGB and RGBA. Colour is converted with the ITU-R
BT.601 luma weights (0.299 R + 0.587 G + 0.114 B); alpha is ignored.

Usage: python3 scripts/png_to_pgm.py input.png output.pgm
"""
import struct
import sys
import zlib

CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png(path):
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, idat = 8, b""
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
        pos += 12 + length
    if depth != 8 or interlace != 0 or ctype not in CHANNELS:
        raise ValueError("only non-interlaced 8-bit gray/RGB(A) PNGs are supported")

    bpp = CHANNELS[ctype]
    stride = width * bpp
    raw = zlib.decompress(idat)
    prev = bytearray(stride)
    rows = []
    for y in range(height):
        base = y * (stride + 1)
        ftype = raw[base]
        line = bytearray(raw[base + 1:base + 1 + stride])
        if ftype == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ftype == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif ftype == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                upleft = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + paeth(left, prev[i], upleft)) & 255
        rows.append(line)
        prev = line

    gray = bytearray(width * height)
    for y, line in enumerate(rows):
        out = y * width
        for x in range(width):
            p = x * bpp
            if bpp <= 2:
                gray[out + x] = line[p]
            else:
                r, g, b = line[p], line[p + 1], line[p + 2]
                gray[out + x] = (299 * r + 587 * g + 114 * b + 500) // 1000
    return width, height, gray


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    width, height, gray = read_png(sys.argv[1])
    with open(sys.argv[2], "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (width, height))
        f.write(gray)
    print(f"{sys.argv[1]} -> {sys.argv[2]} ({width}x{height} grayscale)")


if __name__ == "__main__":
    main()
