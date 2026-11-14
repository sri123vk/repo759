#include "stencil.cuh"

// Shared memory layout (allocated dynamically at launch):
//   s_mask  : 2R + 1 floats           -> the entire mask
//   s_image : blockDim.x + 2R floats  -> image elements this block needs
//   s_output: blockDim.x floats       -> this block's outputs before write-back
__global__ void stencil_kernel(const float *image, const float *mask, float *output, unsigned int n,
                               unsigned int R) {
  extern __shared__ float shmem[];
  float *s_mask = shmem;
  float *s_image = s_mask + (2 * R + 1);
  float *s_output = s_image + (blockDim.x + 2 * R);

  unsigned int t = threadIdx.x;
  long long block_start = static_cast<long long>(blockIdx.x) * blockDim.x;
  long long i = block_start + t;

  // Load the mask (blockDim.x >= 2R + 1 is assumed).
  if (t < 2 * R + 1) {
    s_mask[t] = mask[t];
  }

  // Load image[block_start - R, block_start + blockDim.x + R).
  // Entries outside [0, n) are treated as 1.
  for (unsigned int s = t; s < blockDim.x + 2 * R; s += blockDim.x) {
    long long g = block_start - static_cast<long long>(R) + s;
    s_image[s] = (g >= 0 && g < static_cast<long long>(n)) ? image[g] : 1.0f;
  }

  __syncthreads();

  if (i < static_cast<long long>(n)) {
    // s_image[t + R] holds image[i], so image[i + j] is s_image[t + R + j].
    float sum = 0.0f;
    for (unsigned int k = 0; k < 2 * R + 1; ++k) {
      sum += s_image[t + k] * s_mask[k];
    }
    s_output[t] = sum;
    output[i] = s_output[t];
  }
}

__host__ void stencil(const float *image, const float *mask, float *output, unsigned int n,
                      unsigned int R, unsigned int threads_per_block) {
  unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;
  size_t shared_bytes =
      (static_cast<size_t>(2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) *
      sizeof(float);
  stencil_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(image, mask, output, n, R);
}
