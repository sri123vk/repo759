#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>

#include "matmul.cuh"

// Moves a managed allocation to the GPU before timing, so the timed call does
// not include page migration. The prefetch API changed in CUDA 13.
static void prefetch_to_device(const void *ptr, size_t bytes) {
  int device = 0;
  cudaGetDevice(&device);
#if CUDART_VERSION >= 13000
  cudaMemLocation location{};
  location.type = cudaMemLocationTypeDevice;
  location.id = device;
  cudaMemPrefetchAsync(ptr, bytes, location, 0, 0);
#else
  cudaMemPrefetchAsync(ptr, bytes, device, 0);
#endif
}

// Allocates A, B, C in managed memory, fills A and B, runs one matmul variant,
// and prints C's first element, C's last element, and the time in ms.
template <typename T, typename Fill>
static void run_test(void (*matmul_fn)(const T *, const T *, T *, unsigned int, unsigned int),
                     unsigned int n, unsigned int block_dim, Fill fill) {
  const size_t total = static_cast<size_t>(n) * n;
  const size_t bytes = total * sizeof(T);

  T *A = nullptr;
  T *B = nullptr;
  T *C = nullptr;
  cudaMallocManaged(&A, bytes);
  cudaMallocManaged(&B, bytes);
  cudaMallocManaged(&C, bytes);

  for (size_t i = 0; i < total; ++i) {
    A[i] = fill();
    B[i] = fill();
    C[i] = 0;
  }

  prefetch_to_device(A, bytes);
  prefetch_to_device(B, bytes);
  prefetch_to_device(C, bytes);
  cudaDeviceSynchronize();

  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  matmul_fn(A, B, C, n, block_dim);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  std::cout << C[0] << "\n" << C[total - 1] << "\n" << ms << "\n";

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(A);
  cudaFree(B);
  cudaFree(C);
}

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s n block_dim\n", argv[0]);
    return 1;
  }

  const unsigned int n = std::strtoul(argv[1], nullptr, 10);
  const unsigned int block_dim = std::strtoul(argv[2], nullptr, 10);

  std::mt19937 gen(759);
  std::uniform_int_distribution<int> int_dist(-10, 10);
  std::uniform_real_distribution<float> float_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<double> double_dist(-1.0, 1.0);

  run_test<int>(matmul_1, n, block_dim, [&]() { return int_dist(gen); });
  run_test<float>(matmul_2, n, block_dim, [&]() { return float_dist(gen); });
  run_test<double>(matmul_3, n, block_dim, [&]() { return double_dist(gen); });

  return 0;
}
