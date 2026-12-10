# GPU Frequency-Domain Image Filtering (CUDA · cuFFT · Thrust)

GPU Specialization capstone project. The program filters a batch of
grayscale images **in the frequency domain** on an NVIDIA GPU: each image is
transformed with **cuFFT**, every frequency is multiplied by a filter gain in
a **custom CUDA kernel**, the result is transformed back, and **Thrust**
computes statistics used to turn it back into pixels. Four filters are
built in (low-pass, high-pass, sharpen, band-pass). A denoising experiment
measures how well low-pass filtering removes noise from a photo (PSNR).

## Why frequency-domain filtering?

A blur, sharpen or edge filter is a *convolution*. Done directly, a k x k
filter costs k² operations per pixel, so large smooth filters get expensive.
By the convolution theorem, convolution becomes a simple per-frequency
multiplication after a Fourier transform, so the cost is the same,
O(N log N), whatever the filter size. It also makes it possible to
design filters directly by the frequencies they keep, which is how the
four filters here are defined.

## How it works

For every image (all images in one execution), and every requested filter:

| Step | Where | What |
|---|---|---|
| 1 | CUDA kernel `ToFloat` | 8-bit pixels → float (done once per image) |
| 2 | **cuFFT** `cufftExecR2C` | real-to-complex 2D FFT; only W/2+1 columns are stored (Hermitian symmetry) |
| 3 | CUDA kernel `ApplyFilter` | one thread per frequency: works out its distance r from frequency 0 (cycles/pixel, negative frequencies handled), multiplies by the gain, and divides by W·H because cuFFT's inverse is not normalised |
| 4 | **cuFFT** `cufftExecC2R` | inverse FFT back to the image |
| 5 | **Thrust** `minmax_element`, `reduce`, `transform_reduce` | min, max, mean, standard deviation of the result |
| 6 | CUDA kernel `ToBytes` | float → 8-bit with clamping; high/band-pass results (centred on 0) are mapped mean ± 3σ → 0..255 |

Filters (Gaussian in frequency, G = exp(−r² / 2c²), c = `-cutoff`):

| Mode | Gain | Effect |
|---|---|---|
| `lowpass` | G | blur / noise removal |
| `highpass` | 1 − G | edges and fine texture only |
| `sharpen` | 1 + boost·(1 − G) | unsharp masking |
| `bandpass` | G(2c) − G(c) | a ring of middle frequencies |

Engineering details:
* cuFFT plans and GPU buffers are created once per image **size** and reused
  (`FftFilter` class). The image is uploaded once and all filters start from
  the copy already on the GPU.
* Each step is timed with CUDA events (upload, compute, download), written
  to `output/results.csv`.
* Error checking on every CUDA and cuFFT call.

## Data

`scripts/make_data.py` builds four large images in `data/` (Python standard
library only):

| Image | Size | Why |
|---|---|---|
| `sloth.pgm` | 1666 x 1250 | the photo supplied with the lab (`data/Lena.png`, which actually contains a sloth), in grayscale |
| `sloth_noisy.pgm` | 1666 x 1250 | the photo plus Gaussian noise (σ = 20, fixed seed), for the denoising experiment |
| `zone_plate_1024.pgm` | 1024 x 1024 | rings whose frequency rises from 0 at the centre to 0.5 cycles/pixel at the edge, so you can *see* which frequencies each filter keeps |
| `checkerboard_1024.pgm` | 1024 x 1024 | sharp edges, which contain many high-frequency harmonics |

## Project structure

```
src/fft_filter.cu        the CUDA program (kernels, cuFFT, Thrust, CLI)
scripts/make_data.py     builds the input images
scripts/png_to_pgm.py    PNG -> PGM   (standard library only)
scripts/pgm_to_png.py    PGM -> PNG   (standard library only)
scripts/psnr.py          PSNR between two images
scripts/make_montage.py  before/after contact sheet
data/                    input images (Lena.png is included; the rest are generated)
output/                  results: log.txt, results.csv, montage.png, png/, denoise/
bin/                     compiled program
Makefile, run.sh, INSTALL
```

## Build and run

See `INSTALL` for requirements (CUDA Toolkit 11+, make, Python 3).

```bash
./run.sh        # makes the data, builds, runs both experiments, saves proof
```

or step by step:

```bash
make build
python3 scripts/make_data.py data
./bin/fft_filter.exe -input_dir data -output_dir output
```

### Command-line arguments

| Argument | Default | Meaning |
|---|---|---|
| `-input_dir DIR` | `data` | process every `.pgm` in this folder |
| `-input FILE` | | process a single image instead |
| `-output_dir DIR` | `output` | where results go (created if missing) |
| `-modes LIST` | `lowpass,highpass,sharpen,bandpass` | comma-separated filters |
| `-cutoff C` | `0.05` | Gaussian cutoff in cycles/pixel |
| `-boost B` | `1.5` | detail gain for `sharpen` |
| `-csv FILE` | `<output_dir>/results.csv` | timings/statistics table |
| `-help` | | usage |

Examples:

```bash
./bin/fft_filter.exe -input data/sloth.pgm -modes sharpen -boost 3
./bin/fft_filter.exe -input_dir data -modes lowpass -cutoff 0.02
```

## Proof of execution

`run.sh` runs two experiments and saves everything in `output/`:

1. **All four filters on all four images in one execution**: 16 output
   images. Console output is in `output/log.txt`; per-image/per-filter GPU
   timings and statistics are in `output/results.csv`; the contact sheet is
   `output/montage.png` (each tile is the centre 512 x 512 of the image,
   shrunk 2x); every image is in `output/png/`.
2. **Denoising sweep**: the noisy photo is low-pass filtered with 8 cutoffs
   from 0.03 to 0.30, and each result is compared with the clean photo
   (PSNR, higher is better): `output/denoise/psnr.csv`.

![montage](output/montage.png)

## Results and observations

*(Numbers below come from `output/log.txt` and the CSV files of the run in
this repository.)*

* **Denoising:** the noisy photo starts at about 22 dB PSNR. PSNR rises with
  the cutoff up to a best value around cutoff 0.15 (about 30 dB, roughly
  +8 dB), then falls again. Too low a cutoff blurs away real detail; too high
  a cutoff lets the noise back in. This trade-off is the main thing the
  experiment shows.
* **Zone plate:** low-pass keeps only the centre rings (low frequencies),
  high-pass only the outer ones, and band-pass a ring in between, which is
  a direct picture of each filter's frequency response.
* **Checkerboard:** high-pass leaves only the square edges. Sharpen produces
  a slight overshoot ("halo") at edges, the classic unsharp-mask artifact.
* **Performance:** `compute_ms` in `results.csv` is the GPU time of the
  whole filter (two FFTs + kernels + Thrust statistics), and the log ends
  with the overall throughput in Mpixels/s. On this run: **_fill in from
  output/log.txt_**. Upload and download times are listed separately, so
  you can see how much is data movement rather than computation.

## Lessons learned

* cuFFT's inverse transform is **not normalised**: without dividing by W·H
  every value comes out millions of times too large.
* R2C output has only W/2+1 columns, and rows past H/2 are **negative**
  frequencies. Getting this indexing wrong makes the filter lopsided.
* High-pass results average zero. Stretching min..max to 0..255 made them
  almost flat grey because a few extreme pixels dominate, so using
  mean ± 3σ from Thrust reductions works much better.
* Plan creation is expensive compared with execution, so plans should be
  reused for images of the same size.
* PSNR showed there is an optimal cutoff, which a visual check alone would
  not have pinned down.

## Next steps

* Batch several same-size images into one `cufftPlanMany` call.
* Use CUDA streams to overlap file I/O and copies with computation.
* Colour images (filter each channel) and video.
* Wiener filtering (noise-adaptive gains) instead of a fixed Gaussian.
* Compare against direct spatial convolution (e.g. NPP) to find the filter
  size where the FFT approach starts to win.

## Credits

Sample photo: provided with the Coursera GPU Specialization lab. Everything
else in `data/` is generated by `scripts/make_data.py`. Licence: GPL-3.0
(see `LICENSE`, from the course template).
