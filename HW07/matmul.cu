#include "matmul.cuh"

// Tiled matrix multiplication (C = AB) for n x n row-major matrices.
// Each block computes one block_dim x block_dim tile of C. The kernel walks
// across the tiles of A (along a row) and B (down a column), staging each pair
// of tiles in shared memory. Entries outside the matrix are loaded as 0, so n
// does not need to be a multiple of block_dim.
//
// Shared memory is allocated dynamically (block_dim is a runtime value). It is
// declared as raw bytes and cast to T, because an extern __shared__ array
// cannot be redeclared with a different type in each template instantiation.
template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
  extern __shared__ __align__(sizeof(double)) unsigned char smem[];
  const unsigned int bd = blockDim.x;
  T *As = reinterpret_cast<T *>(smem);  // bd x bd tile of A
  T *Bs = As + bd * bd;                 // bd x bd tile of B

  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const unsigned int row = blockIdx.y * bd + ty;
  const unsigned int col = blockIdx.x * bd + tx;

  T sum = 0;
  const unsigned int num_tiles = (n + bd - 1) / bd;
  for (unsigned int t = 0; t < num_tiles; ++t) {
    const unsigned int a_col = t * bd + tx;
    const unsigned int b_row = t * bd + ty;

    As[ty * bd + tx] =
        (row < n && a_col < n) ? A[static_cast<size_t>(row) * n + a_col] : static_cast<T>(0);
    Bs[ty * bd + tx] =
        (b_row < n && col < n) ? B[static_cast<size_t>(b_row) * n + col] : static_cast<T>(0);
    __syncthreads();

    for (unsigned int k = 0; k < bd; ++k) {
      sum += As[ty * bd + k] * Bs[k * bd + tx];
    }
    __syncthreads();
  }

  if (row < n && col < n) {
    C[static_cast<size_t>(row) * n + col] = sum;
  }
}

// Makes one call to matmul_kernel with a 2D grid of block_dim x block_dim
// blocks, then synchronizes for timing.
template <typename T>
__host__ void matmul_impl(const T *A, const T *B, T *C, unsigned int n, unsigned int block_dim) {
  const unsigned int blocks_per_side = (n + block_dim - 1) / block_dim;
  const dim3 block(block_dim, block_dim);
  const dim3 grid(blocks_per_side, blocks_per_side);
  const size_t shared_bytes = 2 * static_cast<size_t>(block_dim) * block_dim * sizeof(T);
  matmul_kernel<T><<<grid, block, shared_bytes>>>(A, B, C, n);
  cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n, unsigned int block_dim) {
  matmul_impl<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n,
                       unsigned int block_dim) {
  matmul_impl<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C, unsigned int n,
                       unsigned int block_dim) {
  matmul_impl<double>(A, B, C, n, block_dim);
}
