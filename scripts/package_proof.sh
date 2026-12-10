#!/usr/bin/env bash
# Packs the results of ./run.sh into proof_of_execution.zip and
# proof_of_execution.tar.gz (upload either one to Coursera).
#
# Layout inside the archive:
#   README.txt                      what each file is
#   gpu_info.txt                    nvidia-smi / nvcc output from this machine
#   log.txt                         full console log of run.sh
#   results.csv                     GPU timings + statistics per image/filter
#   montage_before_after.png        originals (left) next to all 4 filters
#   before/<image>.png              input images
#   after/<image>_<filter>.png      filtered output images
#   denoise/psnr.csv                low-pass cutoff vs PSNR
#   denoise/before_noisy.png, denoise/after_cutoff_<c>.png
set -e
cd "$(dirname "$0")/.."
P=proof_of_execution
rm -rf "$P" "$P.zip" "$P.tar.gz"
mkdir -p "$P/before" "$P/after" "$P/denoise"

{ nvidia-smi || echo "nvidia-smi not available"; echo
  /usr/local/cuda/bin/nvcc --version || nvcc --version || true; } \
  > "$P/gpu_info.txt" 2>&1
cp output/log.txt output/results.csv "$P/"
cp output/montage.png "$P/montage_before_after.png"
cp output/denoise/psnr.csv "$P/denoise/"

for f in data/*.pgm; do
  n=$(basename "${f%.pgm}")
  cp "output/png/$n.png" "$P/before/$n.png"
done
for f in output/*.pgm; do
  n=$(basename "${f%.pgm}")
  cp "output/png/$n.png" "$P/after/$n.png"
done
cp output/png/sloth_noisy.png "$P/denoise/before_noisy.png"
cp output/png/sloth.png "$P/denoise/reference_clean.png"
for f in output/png/sloth_noisy_lowpass_c*.png; do
  c=${f##*_c}
  cp "$f" "$P/denoise/after_cutoff_$c"
done

cat > "$P/README.txt" <<'TXT'
Proof of execution - GPU Frequency-Domain Image Filtering (cuFFT + Thrust)
Code: src/fft_filter.cu, run with ./run.sh on an NVIDIA GPU.

gpu_info.txt              GPU and CUDA version of the machine that ran it
log.txt                   console log; Run 1 is ONE execution that filters
                          all 4 images (two 1666x1250, two 1024x1024)
                          with 4 filters = 16 outputs; Run 2 is the
                          denoising sweep
results.csv               one row per image x filter: GPU upload, compute
                          and download time (ms) and output statistics
montage_before_after.png  columns: original | lowpass | highpass |
                          sharpen | bandpass (centre crop of each image)
before/                   input images
after/                    output images, named <image>_<filter>.png
denoise/psnr.csv          low-pass cutoff vs PSNR against the clean photo
denoise/before_noisy.png  noisy input; after_cutoff_*.png = filtered results
TXT

python3 - "$P" <<'PY'
import shutil, sys
shutil.make_archive(sys.argv[1], "zip", ".", sys.argv[1])
PY
tar czf "$P.tar.gz" "$P"
ls -lh "$P.zip" "$P.tar.gz"
echo "Download $P.zip (or $P.tar.gz) and upload it to Coursera."
