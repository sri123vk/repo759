#include <utility>

#include "reduce.cuh"

// Reduction #4, "first add during load": each block reduces 2 * blockDim.x
// input elements. Every thread adds two elements while loading from global
// memory, then the block does a sequential-addressing tree reduction in
// dynamically allocated shared memory and writes its partial sum to
// g_odata[blockIdx.x].
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
  extern __shared__ float sdata[];

  const unsigned int tid = threadIdx.x;
  const size_t i = static_cast<size_t>(blockIdx.x) * (2 * blockDim.x) + tid;

  // First add during load. Elements past the end of the array count as 0.
  float v = 0.0f;
  if (i < n) {
    v = g_idata[i];
  }
  if (i + blockDim.x < n) {
    v += g_idata[i + blockDim.x];
  }
  sdata[tid] = v;
  __syncthreads();

  // Sequential-addressing tree reduction. Splitting the active range in half
  // (rounding up) also handles block sizes that are not a power of 2; for a
  // power of 2 this is the usual s = blockDim.x / 2, ..., 1 loop.
  for (unsigned int active = blockDim.x; active > 1;) {
    const unsigned int half = (active + 1) / 2;
    if (tid < active - half) {
      sdata[tid] += sdata[tid + half];
    }
    __syncthreads();
    active = half;
  }

  if (tid == 0) {
    g_odata[blockIdx.x] = sdata[0];
  }
}

// Calls reduce_kernel repeatedly, each pass shrinking the array by a factor of
// 2 * threads_per_block, until one value is left. The input and output buffers
// are swapped after every pass, so when the loop ends *input points to the
// buffer that holds the full sum in its first element. No part of the sum is
// computed on the host.
__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block) {
  const size_t shared_bytes = threads_per_block * sizeof(float);
  unsigned int n = N;
  while (n > 1) {
    const unsigned int blocks = (n + 2 * threads_per_block - 1) / (2 * threads_per_block);
    reduce_kernel<<<blocks, threads_per_block, shared_bytes>>>(*input, *output, n);
    std::swap(*input, *output);
    n = blocks;
  }
  cudaDeviceSynchronize();
}
