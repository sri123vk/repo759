#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#include "stencil.cuh"

int main(int argc, char *argv[]) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s n R threads_per_block\n", argv[0]);
    return 1;
  }

  unsigned int n = std::strtoul(argv[1], nullptr, 10);
  unsigned int R = std::strtoul(argv[2], nullptr, 10);
  unsigned int threads_per_block = std::strtoul(argv[3], nullptr, 10);
  unsigned int mask_len = 2 * R + 1;

  // Fill image and mask with random values in [-1, 1].
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> hImage(n), hOutput(n), hMask(mask_len);
  for (unsigned int i = 0; i < n; ++i) {
    hImage[i] = dist(gen);
  }
  for (unsigned int i = 0; i < mask_len; ++i) {
    hMask[i] = dist(gen);
  }

  // Allocate device memory and copy the inputs over.
  size_t image_bytes = static_cast<size_t>(n) * sizeof(float);
  size_t mask_bytes = static_cast<size_t>(mask_len) * sizeof(float);
  float *dImage = nullptr, *dMask = nullptr, *dOutput = nullptr;
  cudaMalloc(&dImage, image_bytes);
  cudaMalloc(&dMask, mask_bytes);
  cudaMalloc(&dOutput, image_bytes);
  cudaMemcpy(dImage, hImage.data(), image_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dMask, hMask.data(), mask_bytes, cudaMemcpyHostToDevice);

  // Time the stencil call with CUDA events.
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  stencil(dImage, dMask, dOutput, n, R, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  // Copy the result back and print the last element, then the time.
  cudaMemcpy(hOutput.data(), dOutput, image_bytes, cudaMemcpyDeviceToHost);
  std::printf("%f\n", hOutput[n - 1]);
  std::printf("%f\n", ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dImage);
  cudaFree(dMask);
  cudaFree(dOutput);
  return 0;
}
