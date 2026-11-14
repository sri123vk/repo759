#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#include "matmul.cuh"

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s n threads_per_block\n", argv[0]);
    return 1;
  }

  size_t n = std::strtoull(argv[1], nullptr, 10);
  unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);
  size_t total = n * n;

  // Fill A and B (row major, n x n) with random values in [-1, 1].
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> hA(total), hB(total), hC(total);
  for (size_t i = 0; i < total; ++i) {
    hA[i] = dist(gen);
    hB[i] = dist(gen);
  }

  // Allocate device memory and copy the inputs over.
  size_t bytes = total * sizeof(float);
  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  cudaMalloc(&dA, bytes);
  cudaMalloc(&dB, bytes);
  cudaMalloc(&dC, bytes);
  cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice);

  // Time the matmul call with CUDA events.
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  matmul(dA, dB, dC, n, threads_per_block);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  // Copy the result back and print the last element, then the time.
  cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);
  std::printf("%f\n", hC[total - 1]);
  std::printf("%f\n", ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  return 0;
}
