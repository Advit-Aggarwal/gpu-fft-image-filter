# Makefile for the GPU frequency-domain image filter (CUDA, cuFFT, Thrust).
#
#   make build   compile src/fft_filter.cu into bin/fft_filter.exe
#   make run     process every image in data/ with all four filters
#   make clean   remove the compiled program
#   make help    show this list
#
# Recipe lines start with ">" instead of a tab (see .RECIPEPREFIX) so the
# file survives copy-and-paste.

.RECIPEPREFIX = >

NVCC      ?= /usr/local/cuda/bin/nvcc
CXXFLAGS  := -std=c++14 -O2 -I/usr/local/cuda/include -Iinclude
LDFLAGS   := -L/usr/local/cuda/lib64 -lcudart -lcufft

SRC_DIR   := src
BIN_DIR   := bin
DATA_DIR  := data
LIB_DIR   := lib

SRC       := $(SRC_DIR)/fft_filter.cu
TARGET    := $(BIN_DIR)/fft_filter.exe
ARGS      ?= -input_dir $(DATA_DIR) -output_dir output

.PHONY: all build run clean help

all: build

build: $(TARGET)

$(TARGET): $(SRC)
> mkdir -p $(BIN_DIR)
> $(NVCC) $(CXXFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: build
> mkdir -p output
> ./$(TARGET) $(ARGS)

clean:
> rm -f $(BIN_DIR)/*.exe

help:
> @echo "Available make commands:"
> @echo "  make build  - Build bin/fft_filter.exe."
> @echo "  make run    - Run all filters on every image in data/."
> @echo "  make clean  - Remove the compiled program."
> @echo "  make help   - Display this help message."
