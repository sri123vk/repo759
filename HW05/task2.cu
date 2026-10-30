#include <cstdio>
#include <random>
#include <cuda_runtime.h>

__global__ void axyKernel(int *dA, int a) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  dA[idx] = a * threadIdx.x + blockIdx.x;
}

int main() {
  const int numBlocks = 2;
  const int threadsPerBlock = 8;
  const int N = numBlocks * threadsPerBlock;

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(1, 10);
  int a = dist(gen);

  int *dA = nullptr;
  cudaMalloc(&dA, N * sizeof(int));

  axyKernel<<<numBlocks, threadsPerBlock>>>(dA, a);

  int hA[N];
  cudaMemcpy(hA, dA, N * sizeof(int), cudaMemcpyDeviceToHost);

  for (int i = 0; i < N; ++i) {
    std::printf("%d", hA[i]);
    if (i < N - 1) std::printf(" ");
  }
  std::printf("\n");

  cudaFree(dA);
  return 0;
}
