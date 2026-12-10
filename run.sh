#!/usr/bin/env bash
# Builds the project, creates the input images, runs both experiments and
# saves everything needed as proof of execution in output/:
#   output/log.txt                 full console log of this script
#   output/results.csv             timings + statistics, one row per image/filter
#   output/denoise/psnr.csv        denoising experiment: cutoff vs PSNR
#   output/montage.png             before/after contact sheet
#   output/png/*.png               every input and output image as PNG
set -e
cd "$(dirname "$0")"

python3 scripts/make_data.py data
make clean build
mkdir -p output/denoise output/png

{
  echo "=== Run 1: four filters on every image in data/ (one execution) ==="
  ./bin/fft_filter.exe -input_dir data -output_dir output \
    -modes lowpass,highpass,sharpen,bandpass -cutoff 0.05 -boost 1.5

  echo
  echo "=== Run 2: denoising experiment - low-pass cutoff sweep ==="
  echo "Noisy input vs clean photo: $(python3 scripts/psnr.py \
    data/sloth_noisy.pgm data/sloth.pgm) dB PSNR"
  echo "cutoff,psnr_db" > output/denoise/psnr.csv
  for c in 0.03 0.05 0.08 0.10 0.12 0.15 0.20 0.30; do
    mkdir -p "output/denoise/c$c"
    ./bin/fft_filter.exe -input data/sloth_noisy.pgm \
      -output_dir "output/denoise/c$c" -modes lowpass -cutoff "$c" \
      -csv "output/denoise/c$c/results.csv" | grep "sloth_noisy"
    p=$(python3 scripts/psnr.py "output/denoise/c$c/sloth_noisy_lowpass.pgm" \
      data/sloth.pgm)
    echo "  cutoff $c -> PSNR $p dB"
    echo "$c,$p" >> output/denoise/psnr.csv
  done
} 2>&1 | tee output/log.txt

python3 scripts/make_montage.py data output output/montage.png
for f in data/*.pgm output/*.pgm; do
  python3 scripts/pgm_to_png.py "$f" "output/png/$(basename "${f%.pgm}").png" \
    > /dev/null
done
for d in output/denoise/c*; do
  python3 scripts/pgm_to_png.py "$d/sloth_noisy_lowpass.pgm" \
    "output/png/sloth_noisy_lowpass_$(basename "$d").png" > /dev/null
done
echo "PNG copies of all images: output/png/"

bash scripts/package_proof.sh
