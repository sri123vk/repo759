#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "reduce.cuh"

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s N threads_per_block\n", argv[0]);
    return 1;
  }

  const unsigned int N = std::strtoul(argv[1], nullptr, 10);
  const unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);

  // Fill the host array with random numbers in [-1, 1].
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> h_input(N);
  for (unsigned int i = 0; i < N; ++i) {
    h_input[i] = dist(gen);
  }

  // Device input (length N) and output (one slot per block of the first pass).
  const unsigned int first_blocks = (N + 2 * threads_per_block - 1) / (2 * threads_per_block);
  float *d_input = nullptr;
  float *d_output = nullptr;
  cudaMalloc(&d_input, static_cast<size_t>(N) * sizeof(float));
  cudaMalloc(&d_output, static_cast<size_t>(first_blocks) * sizeof(float));
  cudaMemcpy(d_input, h_input.data(), static_cast<size_t>(N) * sizeof(float),
             cudaMemcpyHostToDevice);

  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  reduce(&d_input, &d_output, N, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  // reduce() leaves the sum in the first element of *input.
  float sum = 0.0f;
  cudaMemcpy(&sum, d_input, sizeof(float), cudaMemcpyDeviceToHost);
  std::printf("%f\n", sum);
  std::printf("%f\n", ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_input);
  cudaFree(d_output);
  return 0;
}
