#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>

#include "vscale.cuh"

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s n [threads_per_block]\n", argv[0]);
    return 1;
  }
  unsigned int n = std::strtoul(argv[1], nullptr, 10);
  unsigned int tpb = (argc > 2) ? std::strtoul(argv[2], nullptr, 10) : 512;
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> distA(-10.0f, 10.0f);
  std::uniform_real_distribution<float> distB(0.0f, 1.0f);
  std::vector<float> hA(n), hB(n);
  for (unsigned int i = 0; i < n; ++i) {
    hA[i] = distA(gen);
    hB[i] = distB(gen);
  }
  size_t bytes = static_cast<size_t>(n) * sizeof(float);
  float *dA = nullptr, *dB = nullptr;
  cudaMalloc(&dA, bytes);
  cudaMalloc(&dB, bytes);
  cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice);
  unsigned int blocks = (n + tpb - 1) / tpb;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  vscale<<<blocks, tpb>>>(dA, dB, n);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  cudaMemcpy(hB.data(), dB, bytes, cudaMemcpyDeviceToHost);
  std::printf("%f\n%f\n%f\n", ms, hB[0], hB[n - 1]);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dA);
  cudaFree(dB);
  return 0;
}
