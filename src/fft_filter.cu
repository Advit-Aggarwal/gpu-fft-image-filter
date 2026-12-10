// Copyright 2026 GPU Specialization Capstone
//
// GPU Frequency-Domain Image Filter
// ---------------------------------
// Filters a batch of grayscale images in the frequency domain on the GPU.
// For every image and every requested filter:
//
//   1. cuFFT  : real-to-complex 2D FFT of the image          (cufftExecR2C)
//   2. kernel : multiply each frequency by a filter gain      (ApplyFilter)
//   3. cuFFT  : complex-to-real inverse 2D FFT                (cufftExecC2R)
//   4. Thrust : min / max / mean / standard deviation         (minmax_element,
//                                                              reduce,
//                                                              transform_reduce)
//   5. kernel : convert back to 8-bit pixels                  (ToBytes)
//
// Filters are Gaussian in the frequency domain. With
//   G(r) = exp(-r^2 / (2 cutoff^2)),   r = distance from frequency 0
// (in cycles per pixel), the gains are:
//   lowpass   G                  blur / denoise
//   highpass  1 - G              edges and fine detail only
//   sharpen   1 + boost (1 - G)  unsharp masking
//   bandpass  G(2 cutoff) - G    a ring of middle frequencies
//
// Usage:
//   fft_filter.exe -input_dir data -output_dir output
//                  [-modes lowpass,highpass,sharpen,bandpass]
//                  [-cutoff 0.05] [-boost 1.5] [-csv output/results.csv]
//   fft_filter.exe -input image.pgm -output_dir output -modes lowpass

#include <cuda_runtime.h>
#include <cufft.h>
#include <dirent.h>
#include <sys/stat.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err_ = (call);                                             \
    if (err_ != cudaSuccess) {                                             \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,      \
              cudaGetErrorString(err_));                                   \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)

#define CUFFT_CHECK(call)                                                  \
  do {                                                                     \
    cufftResult res_ = (call);                                             \
    if (res_ != CUFFT_SUCCESS) {                                           \
      fprintf(stderr, "cuFFT error %d at %s:%d\n", static_cast<int>(res_),  \
              __FILE__, __LINE__);                                         \
      exit(EXIT_FAILURE);                                                  \
    }                                                                      \
  } while (0)

namespace {

enum FilterMode { kLowpass = 0, kHighpass = 1, kSharpen = 2, kBandpass = 3 };

constexpr int kThreadsPerBlock = 256;

struct Options {
  std::string input;  // single image (optional)
  std::string input_dir = "data";
  std::string output_dir = "output";
  std::string modes = "lowpass,highpass,sharpen,bandpass";
  std::string csv;  // defaults to <output_dir>/results.csv
  float cutoff = 0.05f;
  float boost = 1.5f;
};

struct Image {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

// One row of the results table.
struct Result {
  std::string image;
  std::string mode;
  int width;
  int height;
  float upload_ms;
  float compute_ms;
  float download_ms;
  float min_value;
  float max_value;
  float mean;
  float stddev;
};

// ------------------------------------------------------------------ kernels

__global__ void ToFloat(const unsigned char *in, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = static_cast<float>(in[i]);
}

__device__ float GaussianGain(float r2, float sigma) {
  return expf(-r2 / (2.0f * sigma * sigma));
}

// Multiplies each frequency of an R2C spectrum (height x (width / 2 + 1)) by
// the filter gain. Also divides by width * height, because cuFFT's inverse
// transform is not normalised.
__global__ void ApplyFilter(cufftComplex *spectrum, int width, int height,
                            int mode, float cutoff, float boost) {
  int half_width = width / 2 + 1;
  int x = blockIdx.x * blockDim.x + threadIdx.x;  // 0 .. width / 2
  int y = blockIdx.y * blockDim.y + threadIdx.y;  // 0 .. height - 1
  if (x >= half_width || y >= height) return;

  // Frequencies in cycles per pixel; rows past height / 2 are negative.
  float fy = static_cast<float>(y <= height / 2 ? y : y - height) / height;
  float fx = static_cast<float>(x) / width;
  float r2 = fx * fx + fy * fy;

  float g = GaussianGain(r2, cutoff);
  float gain;
  switch (mode) {
    case kHighpass:
      gain = 1.0f - g;
      break;
    case kSharpen:
      gain = 1.0f + boost * (1.0f - g);
      break;
    case kBandpass:
      gain = GaussianGain(r2, 2.0f * cutoff) - g;
      break;
    default:
      gain = g;
      break;
  }
  gain /= static_cast<float>(width) * height;

  int idx = y * half_width + x;
  spectrum[idx].x *= gain;
  spectrum[idx].y *= gain;
}

// Converts filtered values to bytes: (v - offset) * scale, clamped to 0..255.
__global__ void ToBytes(const float *in, unsigned char *out, int n,
                        float offset, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = fminf(fmaxf((in[i] - offset) * scale, 0.0f), 255.0f);
    out[i] = static_cast<unsigned char>(v + 0.5f);
  }
}

// (x - mean)^2, for the standard deviation via thrust::transform_reduce.
struct SquaredDiff {
  float mean;
  explicit SquaredDiff(float m) : mean(m) {}
  __host__ __device__ float operator()(float v) const {
    float d = v - mean;
    return d * d;
  }
};

// ------------------------------------------------------------------ helpers

// Reads the next PGM header token, skipping whitespace and comments.
std::string NextToken(std::ifstream *in) {
  std::string token;
  char ch;
  while (in->get(ch)) {
    if (ch == '#') {
      std::string comment;
      std::getline(*in, comment);
    } else if (!isspace(static_cast<unsigned char>(ch))) {
      token += ch;
      while (in->get(ch) && !isspace(static_cast<unsigned char>(ch))) {
        token += ch;
      }
      break;
    }
  }
  return token;
}

bool ReadPgm(const std::string &path, Image *image) {
  std::ifstream in(path, std::ios::binary);
  if (!in || NextToken(&in) != "P5") return false;
  image->width = std::atoi(NextToken(&in).c_str());
  image->height = std::atoi(NextToken(&in).c_str());
  int max_value = std::atoi(NextToken(&in).c_str());
  if (image->width <= 0 || image->height <= 0 || max_value != 255) {
    return false;
  }
  image->pixels.resize(static_cast<size_t>(image->width) * image->height);
  in.read(reinterpret_cast<char *>(image->pixels.data()),
          image->pixels.size());
  return static_cast<size_t>(in.gcount()) == image->pixels.size();
}

bool WritePgm(const std::string &path, const Image &image) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out << "P5\n" << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char *>(image.pixels.data()),
            image.pixels.size());
  return static_cast<bool>(out);
}

bool EndsWith(const std::string &text, const std::string &suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string BaseName(const std::string &path) {
  std::string name = path.substr(path.find_last_of('/') + 1);
  std::string::size_type dot = name.rfind('.');
  return dot == std::string::npos ? name : name.substr(0, dot);
}

// Sorted list of .pgm files in a directory.
std::vector<std::string> ListPgmFiles(const std::string &dir) {
  std::vector<std::string> files;
  DIR *handle = opendir(dir.c_str());
  if (handle == nullptr) return files;
  while (struct dirent *entry = readdir(handle)) {
    std::string name = entry->d_name;
    if (EndsWith(name, ".pgm")) files.push_back(dir + "/" + name);
  }
  closedir(handle);
  std::sort(files.begin(), files.end());
  return files;
}

std::vector<std::string> Split(const std::string &text, char separator) {
  std::vector<std::string> parts;
  std::stringstream stream(text);
  std::string part;
  while (std::getline(stream, part, separator)) {
    if (!part.empty()) parts.push_back(part);
  }
  return parts;
}

bool ModeFromName(const std::string &name, int *mode) {
  if (name == "lowpass") {
    *mode = kLowpass;
  } else if (name == "highpass") {
    *mode = kHighpass;
  } else if (name == "sharpen") {
    *mode = kSharpen;
  } else if (name == "bandpass") {
    *mode = kBandpass;
  } else {
    return false;
  }
  return true;
}

void PrintUsage(const char *program) {
  printf(
      "Usage: %s [-input_dir DIR | -input FILE.pgm] [-output_dir DIR]\n"
      "          [-modes lowpass,highpass,sharpen,bandpass]\n"
      "          [-cutoff C] [-boost B] [-csv FILE]\n"
      "  -cutoff  Gaussian cutoff in cycles/pixel (default 0.05)\n"
      "  -boost   detail gain for sharpen (default 1.5)\n",
      program);
}

bool ParseOptions(int argc, char **argv, Options *options) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "-help" || arg == "--help") return false;
    if (i + 1 >= argc) {
      fprintf(stderr, "Missing value for %s\n", arg.c_str());
      return false;
    }
    std::string value = argv[++i];
    if (arg == "-input") {
      options->input = value;
    } else if (arg == "-input_dir") {
      options->input_dir = value;
    } else if (arg == "-output_dir") {
      options->output_dir = value;
    } else if (arg == "-modes") {
      options->modes = value;
    } else if (arg == "-cutoff") {
      options->cutoff = std::atof(value.c_str());
    } else if (arg == "-boost") {
      options->boost = std::atof(value.c_str());
    } else if (arg == "-csv") {
      options->csv = value;
    } else {
      fprintf(stderr, "Unknown option %s\n", arg.c_str());
      return false;
    }
  }
  if (options->csv.empty()) options->csv = options->output_dir + "/results.csv";
  return options->cutoff > 0.0f;
}

// Small RAII wrapper for timing with CUDA events.
class GpuTimer {
 public:
  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  void Start() { CUDA_CHECK(cudaEventRecord(start_)); }
  float StopMs() {
    CUDA_CHECK(cudaEventRecord(stop_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_;
  cudaEvent_t stop_;
};

// Device buffers and cuFFT plans for one image size. Images of the same size
// reuse them, so plans are only created when the size changes.
class FftFilter {
 public:
  FftFilter(int width, int height) : width_(width), height_(height) {
    int n = width * height;
    CUDA_CHECK(cudaMalloc(&d_bytes_, n));
    CUDA_CHECK(cudaMalloc(&d_original_, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_image_, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_spectrum_, sizeof(cufftComplex) * height *
                                            (width / 2 + 1)));
    CUFFT_CHECK(cufftPlan2d(&forward_, height, width, CUFFT_R2C));
    CUFFT_CHECK(cufftPlan2d(&inverse_, height, width, CUFFT_C2R));
  }

  ~FftFilter() {
    cufftDestroy(forward_);
    cufftDestroy(inverse_);
    cudaFree(d_bytes_);
    cudaFree(d_original_);
    cudaFree(d_image_);
    cudaFree(d_spectrum_);
  }

  int width() const { return width_; }
  int height() const { return height_; }

  // Copies an image to the GPU once; every filter then starts from it.
  void Upload(const Image &image) {
    int n = width_ * height_;
    CUDA_CHECK(cudaMemcpy(d_bytes_, image.pixels.data(), n,
                          cudaMemcpyHostToDevice));
    ToFloat<<<Blocks(n), kThreadsPerBlock>>>(d_bytes_, d_original_, n);
    CUDA_CHECK(cudaGetLastError());
  }

  // Runs one filter on the uploaded image; fills the statistics in *result.
  void Run(int mode, float cutoff, float boost, Result *result) {
    int n = width_ * height_;
    CUDA_CHECK(cudaMemcpy(d_image_, d_original_, sizeof(float) * n,
                          cudaMemcpyDeviceToDevice));
    CUFFT_CHECK(cufftExecR2C(forward_, d_image_, d_spectrum_));

    dim3 block(16, 16);
    dim3 grid((width_ / 2 + 1 + block.x - 1) / block.x,
              (height_ + block.y - 1) / block.y);
    ApplyFilter<<<grid, block>>>(d_spectrum_, width_, height_, mode, cutoff,
                                 boost);
    CUDA_CHECK(cudaGetLastError());
    CUFFT_CHECK(cufftExecC2R(inverse_, d_spectrum_, d_image_));

    thrust::device_ptr<float> values(d_image_);
    auto min_max = thrust::minmax_element(values, values + n);
    result->min_value = *min_max.first;
    result->max_value = *min_max.second;
    result->mean = thrust::reduce(values, values + n, 0.0f) / n;
    result->stddev = sqrtf(
        thrust::transform_reduce(values, values + n, SquaredDiff(result->mean),
                                 0.0f, thrust::plus<float>()) / n);

    // High-pass and band-pass results are centred on 0, so they are mapped
    // mean +/- 3 std. dev. -> 0..255. (Stretching min..max instead lets a few
    // extreme pixels squash the rest into flat grey.) Low-pass and sharpen
    // results are already in pixel units and are only clamped.
    float offset = 0.0f;
    float scale = 1.0f;
    if ((mode == kHighpass || mode == kBandpass) && result->stddev > 0.0f) {
      offset = result->mean - 3.0f * result->stddev;
      scale = 255.0f / (6.0f * result->stddev);
    }
    ToBytes<<<Blocks(n), kThreadsPerBlock>>>(d_image_, d_bytes_, n, offset,
                                             scale);
    CUDA_CHECK(cudaGetLastError());
  }

  void Download(Image *image) {
    CUDA_CHECK(cudaMemcpy(image->pixels.data(), d_bytes_,
                          width_ * height_, cudaMemcpyDeviceToHost));
  }

 private:
  static int Blocks(int n) {
    return (n + kThreadsPerBlock - 1) / kThreadsPerBlock;
  }

  int width_;
  int height_;
  unsigned char *d_bytes_ = nullptr;
  float *d_original_ = nullptr;
  float *d_image_ = nullptr;
  cufftComplex *d_spectrum_ = nullptr;
  cufftHandle forward_;
  cufftHandle inverse_;
};

void WriteCsv(const std::string &path, const Options &options,
              const std::vector<Result> &results) {
  std::ofstream csv(path);
  csv << "image,mode,width,height,cutoff,boost,upload_ms,compute_ms,"
         "download_ms,min,max,mean,stddev\n";
  for (const Result &r : results) {
    csv << r.image << "," << r.mode << "," << r.width << "," << r.height
        << "," << options.cutoff << "," << options.boost << ","
        << r.upload_ms << "," << r.compute_ms << "," << r.download_ms << ","
        << r.min_value << "," << r.max_value << "," << r.mean << ","
        << r.stddev << "\n";
  }
}

}  // namespace

int main(int argc, char **argv) {
  Options options;
  if (!ParseOptions(argc, argv, &options)) {
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }

  std::vector<std::string> mode_names = Split(options.modes, ',');
  std::vector<int> modes;
  for (const std::string &name : mode_names) {
    int mode;
    if (!ModeFromName(name, &mode)) {
      fprintf(stderr, "Unknown mode: %s\n", name.c_str());
      PrintUsage(argv[0]);
      return EXIT_FAILURE;
    }
    modes.push_back(mode);
  }

  std::vector<std::string> inputs;
  if (!options.input.empty()) {
    inputs.push_back(options.input);
  } else {
    inputs = ListPgmFiles(options.input_dir);
  }
  if (inputs.empty() || modes.empty()) {
    fprintf(stderr, "Nothing to do: no .pgm images or no modes given.\n");
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }
  mkdir(options.output_dir.c_str(), 0755);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU        : %s (compute capability %d.%d)\n", prop.name,
         prop.major, prop.minor);
  printf("Images     : %zu\n", inputs.size());
  printf("Filters    : %s\n", options.modes.c_str());
  printf("Cutoff     : %.3f cycles/pixel, sharpen boost %.2f\n\n",
         options.cutoff, options.boost);

  std::vector<Result> results;
  FftFilter *filter = nullptr;
  GpuTimer timer;
  float total_compute_ms = 0.0f;
  double total_pixels = 0.0;

  for (const std::string &path : inputs) {
    Image image;
    if (!ReadPgm(path, &image)) {
      fprintf(stderr, "Skipping %s: not an 8-bit binary PGM\n", path.c_str());
      continue;
    }
    if (filter == nullptr || filter->width() != image.width ||
        filter->height() != image.height) {
      delete filter;
      filter = new FftFilter(image.width, image.height);
    }

    timer.Start();
    filter->Upload(image);
    float upload_ms = timer.StopMs();

    for (size_t m = 0; m < modes.size(); ++m) {
      Result result;
      result.image = BaseName(path);
      result.mode = mode_names[m];
      result.width = image.width;
      result.height = image.height;
      result.upload_ms = upload_ms;

      timer.Start();
      filter->Run(modes[m], options.cutoff, options.boost, &result);
      result.compute_ms = timer.StopMs();

      Image output = image;
      timer.Start();
      filter->Download(&output);
      result.download_ms = timer.StopMs();

      std::string out_path = options.output_dir + "/" + result.image + "_" +
                             result.mode + ".pgm";
      if (!WritePgm(out_path, output)) {
        fprintf(stderr, "Could not write %s\n", out_path.c_str());
        return EXIT_FAILURE;
      }

      printf("%-28s %-9s %5dx%-5d  gpu %7.3f ms  mean %7.2f  std %7.2f"
             "  -> %s\n",
             result.image.c_str(), result.mode.c_str(), image.width,
             image.height, result.compute_ms, result.mean, result.stddev,
             out_path.c_str());
      total_compute_ms += result.compute_ms;
      total_pixels += static_cast<double>(image.width) * image.height;
      results.push_back(result);
    }
  }
  delete filter;

  WriteCsv(options.csv, options, results);
  printf("\nProcessed %zu images x %zu filters = %zu output images\n",
         inputs.size(), modes.size(), results.size());
  printf("Total GPU filter time : %.3f ms\n", total_compute_ms);
  if (total_compute_ms > 0.0f) {
    printf("Throughput            : %.1f Mpixels/s\n",
           total_pixels / 1.0e6 / (total_compute_ms / 1000.0));
  }
  printf("Results table         : %s\n", options.csv.c_str());
  return EXIT_SUCCESS;
}
