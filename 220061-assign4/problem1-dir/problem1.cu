#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>

#define THRESHOLD (std::numeric_limits<double>::epsilon())

using std::cerr;
using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

#define cudaCheckError(ans)                                                    \
  { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line,
                      bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

const uint64_t N = 512;
const uint64_t CUBE_SIZE = 2;
__constant__ uint64_t d_N;
__constant__ uint64_t d_CUBE_SIZE;

size_t shared_mem_bytes_for_block(const dim3& block_dim, uint64_t cube_size) {
  const size_t tile_x = static_cast<size_t>(block_dim.x) * cube_size + 2;
  const size_t tile_y = static_cast<size_t>(block_dim.y) * cube_size + 2;
  const size_t tile_z = static_cast<size_t>(block_dim.z) * cube_size + 2;
  return tile_x * tile_y * tile_z * sizeof(double);
}

size_t get_max_shared_mem_per_block() {
  int device_id = 0;
  cudaCheckError(cudaGetDevice(&device_id));
  cudaDeviceProp prop{};
  cudaCheckError(cudaGetDeviceProperties(&prop, device_id));
  return static_cast<size_t>(prop.sharedMemPerBlock);
}

dim3 adjust_block_dim(dim3 block_dim, uint64_t cube_size, size_t max_shared_mem_bytes) {
  size_t shmem_needed = shared_mem_bytes_for_block(block_dim, cube_size);
  while (shmem_needed > max_shared_mem_bytes &&
         (block_dim.x > 1 || block_dim.y > 1 || block_dim.z > 1)) {
    if (block_dim.x >= block_dim.y && block_dim.x >= block_dim.z &&
        block_dim.x > 1) {
      block_dim.x = (block_dim.x + 1) / 2;
    } else if (block_dim.y >= block_dim.x && block_dim.y >= block_dim.z &&
               block_dim.y > 1) {
      block_dim.y = (block_dim.y + 1) / 2;
    } else if (block_dim.z > 1) {
      block_dim.z = (block_dim.z + 1) / 2;
    } else {
      break;
    }
    shmem_needed = shared_mem_bytes_for_block(block_dim, cube_size);
  }

  if (shmem_needed > max_shared_mem_bytes) {
    std::cerr << "Unable to find a block dimension that satisfies the shared "
                 "memory limit (";
    std::cerr << shmem_needed << " bytes requested vs "
              << max_shared_mem_bytes << " bytes available)." << std::endl;
    std::exit(EXIT_FAILURE);
  }

  return block_dim;
}

__host__ void stencil(const double* in, double* out) {
  for (uint64_t i = 1; i < (N - 1); i++) {
    for (uint64_t j = 1; j < (N - 1); j++) {
      for (uint64_t k = 1; k < (N - 1); k++) {
        out[i * N * N + j * N + k] =
            0.8 *
            (in[(i - 1) * N * N + j * N + k] + in[(i + 1) * N * N + j * N + k] +
             in[i * N * N + (j - 1) * N + k] + in[i * N * N + (j + 1) * N + k] +
             in[i * N * N + j * N + (k - 1)] + in[i * N * N + j * N + (k + 1)]);
      }
    }
  }
}

__global__ void naive_kernel(const double* __restrict__ in, double* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.z * blockDim.z + threadIdx.z;

  if (i >= 1 && i < d_N - 1 &&
      j >= 1 && j < d_N - 1 &&
      k >= 1 && k < d_N - 1) {
    out[i * d_N * d_N + j * d_N + k] =
        0.8 *
        (in[(i - 1) * d_N * d_N + j * d_N + k] +
         in[(i + 1) * d_N * d_N + j * d_N + k] +
         in[i * d_N * d_N + (j - 1) * d_N + k] +
         in[i * d_N * d_N + (j + 1) * d_N + k] +
         in[i * d_N * d_N + j * d_N + (k - 1)] +
         in[i * d_N * d_N + j * d_N + (k + 1)]);
  }
}

__global__ void shmem_kernel(const double* __restrict__ in, double* __restrict__ out) {
  int block_origin_x = blockIdx.x * blockDim.x;
  int block_origin_y = blockIdx.y * blockDim.y;
  int block_origin_z = blockIdx.z * blockDim.z;

  extern __shared__ double shmem[]; 
  int shmem_width = blockDim.x + 2;
  int shmem_height = blockDim.y + 2;
  int shmem_depth = blockDim.z + 2;

  int thread_x = threadIdx.x;
  int thread_y = threadIdx.y;
  int thread_z = threadIdx.z;

  int global_x, global_y, global_z;
  global_x = block_origin_x + thread_x;
  global_y = block_origin_y + thread_y;
  global_z = block_origin_z + thread_z;

  int dx = shmem_height * shmem_depth;
  int dy = shmem_depth;

  if (global_x < d_N && global_y < d_N && global_z < d_N) {
    shmem[(thread_x + 1) * dx + (thread_y + 1) * dy + (thread_z + 1)] = in[global_x * d_N * d_N + global_y * d_N + global_z];

    if (thread_x == 0) {
      shmem[(thread_y + 1) * dy + (thread_z + 1)] = (global_x > 0) ? in[(global_x - 1) * d_N * d_N + global_y * d_N + global_z] : 0.0;
    }

    if (thread_x == blockDim.x - 1) {
      shmem[(blockDim.x + 1) * dx + (thread_y + 1) * dy + (thread_z + 1)] = (global_x < d_N - 1) ? in[(global_x + 1) * d_N * d_N + global_y * d_N + global_z] : 0.0;
    }

    if (thread_y == 0) {
      shmem[(thread_x + 1) * dx + (thread_z + 1)] = (global_y > 0) ? in[global_x * d_N * d_N + (global_y - 1) * d_N + global_z] : 0.0;
    }

    if (thread_y == blockDim.y - 1) {
      shmem[(thread_x + 1) * dx + (blockDim.y + 1) * dy + (thread_z + 1)] = (global_y < d_N - 1) ? in[global_x * d_N * d_N + (global_y + 1) * d_N + global_z] : 0.0;
    }

    if (thread_z == 0) {
      shmem[(thread_x + 1) * dx + (thread_y + 1) * dy] = (global_z > 0) ? in[global_x * d_N * d_N + global_y * d_N + (global_z - 1)] : 0.0;
    }

    if (thread_z == blockDim.z - 1) {
      shmem[(thread_x + 1) * dx + (thread_y + 1) * dy + (blockDim.z + 1)] = (global_z < d_N - 1) ? in[global_x * d_N * d_N + global_y * d_N + (global_z + 1)] : 0.0;
    }
  }

  __syncthreads();

  if (global_x >= 1 && global_x < d_N - 1 &&
      global_y >= 1 && global_y < d_N - 1 &&
      global_z >= 1 && global_z < d_N - 1) {
    out[global_x * d_N * d_N + global_y * d_N + global_z] =
        0.8 *
        (shmem[(thread_x) * dx + (thread_y + 1) * dy + (thread_z + 1)] +
         shmem[(thread_x + 2) * dx + (thread_y + 1) * dy + (thread_z + 1)] +
         shmem[(thread_x + 1) * dx + (thread_y) * dy + (thread_z + 1)] +
         shmem[(thread_x + 1) * dx + (thread_y + 2) * dy + (thread_z + 1)] +
         shmem[(thread_x + 1) * dx + (thread_y + 1) * dy + (thread_z)] +
         shmem[(thread_x + 1) * dx + (thread_y + 1) * dy + (thread_z + 2)]);
  }

}

__global__ void opt_kernel(const double* __restrict__ in, double* __restrict__ out) {
  int block_origin_x = blockIdx.x * blockDim.x * d_CUBE_SIZE;
  int block_origin_y = blockIdx.y * blockDim.y * d_CUBE_SIZE;
  int block_origin_z = blockIdx.z * blockDim.z * d_CUBE_SIZE;

  int thread_x = threadIdx.x;
  int thread_y = threadIdx.y;
  int thread_z = threadIdx.z;

  extern __shared__ double shmem[];
  int shmem_width = blockDim.x * d_CUBE_SIZE + 2;
  int shmem_height = blockDim.y * d_CUBE_SIZE + 2;
  int shmem_depth = blockDim.z * d_CUBE_SIZE + 2;

  int dx = shmem_height * shmem_depth;
  int dy = shmem_depth;

  #pragma unroll (3)
  for (int cz = 0; cz < d_CUBE_SIZE; cz++) {
    for (int cy = 0; cy < d_CUBE_SIZE; cy++) {
      for (int cx = 0; cx < d_CUBE_SIZE; cx++) {
        int global_x = block_origin_x + thread_x * d_CUBE_SIZE + cx;
        int global_y = block_origin_y + thread_y * d_CUBE_SIZE + cy;
        int global_z = block_origin_z + thread_z * d_CUBE_SIZE + cz;

        if (global_x < d_N && global_y < d_N && global_z < d_N) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[global_x * d_N * d_N + global_y * d_N + global_z];
        }

        if (cx == 0 && global_x > 0) {
          shmem[(thread_x * d_CUBE_SIZE + cx) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[(global_x - 1) * d_N * d_N + global_y * d_N + global_z];
        }
        if (cx == d_CUBE_SIZE - 1 && global_x < d_N - 1) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 2) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[(global_x + 1) * d_N * d_N + global_y * d_N + global_z];
        }
        if (cy == 0 && global_y > 0) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[global_x * d_N * d_N + (global_y - 1) * d_N + global_z];
        }
        if (cy == d_CUBE_SIZE - 1 && global_y < d_N - 1) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 2) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[global_x * d_N * d_N + (global_y + 1) * d_N + global_z];
        }
        if (cz == 0 && global_z > 0) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz)] =
              in[global_x * d_N * d_N + global_y * d_N + (global_z - 1)];
        }
        if (cz == d_CUBE_SIZE - 1 && global_z < d_N - 1) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 2)] =
              in[global_x * d_N * d_N + global_y * d_N + (global_z + 1)];
      }
    }
  }
  }

  __syncthreads();

  #pragma unroll (3)
  for (int cz = 0; cz < d_CUBE_SIZE; cz++) {
    for (int cy = 0; cy < d_CUBE_SIZE; cy++) {
      for (int cx = 0; cx < d_CUBE_SIZE; cx++) {
        int global_x = block_origin_x + thread_x * d_CUBE_SIZE + cx;
        int global_y = block_origin_y + thread_y * d_CUBE_SIZE + cy;
        int global_z = block_origin_z + thread_z * d_CUBE_SIZE + cz;

        if (global_x >= 1 && global_x < d_N - 1 &&
            global_y >= 1 && global_y < d_N - 1 &&
            global_z >= 1 && global_z < d_N - 1) {
          out[global_x * d_N * d_N + global_y * d_N + global_z] =
              0.8 *
              (shmem[(thread_x * d_CUBE_SIZE + cx) * dx +
                      (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                      (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 2) * dx +
                      (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                      (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                      (thread_y * d_CUBE_SIZE + cy) * dy +
                      (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                      (thread_y * d_CUBE_SIZE + cy + 2) * dy +
                      (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                      (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                      (thread_z * d_CUBE_SIZE + cz)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                      (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                      (thread_z * d_CUBE_SIZE + cz + 2)]);
        }
      }
    }
  }
}

__global__ void pinned_kernel(const double* __restrict__ in, double* __restrict__ out) {
  int block_origin_x = blockIdx.x * blockDim.x * d_CUBE_SIZE;
  int block_origin_y = blockIdx.y * blockDim.y * d_CUBE_SIZE;
  int block_origin_z = blockIdx.z * blockDim.z * d_CUBE_SIZE;

  int thread_x = threadIdx.x;
  int thread_y = threadIdx.y;
  int thread_z = threadIdx.z;

  extern __shared__ double shmem[];
  int shmem_width = blockDim.x * d_CUBE_SIZE + 2;
  int shmem_height = blockDim.y * d_CUBE_SIZE + 2;
  int shmem_depth = blockDim.z * d_CUBE_SIZE + 2;

  int dx = shmem_height * shmem_depth;
  int dy = shmem_depth;

#pragma unroll(3)
  for (int cz = 0; cz < d_CUBE_SIZE; cz++) {
    for (int cy = 0; cy < d_CUBE_SIZE; cy++) {
      for (int cx = 0; cx < d_CUBE_SIZE; cx++) {
        int global_x = block_origin_x + thread_x * d_CUBE_SIZE + cx;
        int global_y = block_origin_y + thread_y * d_CUBE_SIZE + cy;
        int global_z = block_origin_z + thread_z * d_CUBE_SIZE + cz;

        if (global_x < d_N && global_y < d_N && global_z < d_N) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[global_x * d_N * d_N + global_y * d_N + global_z];
        }

        if (cx == 0 && global_x > 0) {
          shmem[(thread_x * d_CUBE_SIZE + cx) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[(global_x - 1) * d_N * d_N + global_y * d_N + global_z];
        }
        if (cx == d_CUBE_SIZE - 1 && global_x < d_N - 1) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 2) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[(global_x + 1) * d_N * d_N + global_y * d_N + global_z];
        }
        if (cy == 0 && global_y > 0) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[global_x * d_N * d_N + (global_y - 1) * d_N + global_z];
        }
        if (cy == d_CUBE_SIZE - 1 && global_y < d_N - 1) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 2) * dy +
                (thread_z * d_CUBE_SIZE + cz + 1)] =
              in[global_x * d_N * d_N + (global_y + 1) * d_N + global_z];
        }
        if (cz == 0 && global_z > 0) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz)] =
              in[global_x * d_N * d_N + global_y * d_N + (global_z - 1)];
        }
        if (cz == d_CUBE_SIZE - 1 && global_z < d_N - 1) {
          shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                (thread_z * d_CUBE_SIZE + cz + 2)] =
              in[global_x * d_N * d_N + global_y * d_N + (global_z + 1)];
        }
      }
    }
  }

  __syncthreads();

#pragma unroll(3)
  for (int cz = 0; cz < d_CUBE_SIZE; cz++) {
    for (int cy = 0; cy < d_CUBE_SIZE; cy++) {
      for (int cx = 0; cx < d_CUBE_SIZE; cx++) {
        int global_x = block_origin_x + thread_x * d_CUBE_SIZE + cx;
        int global_y = block_origin_y + thread_y * d_CUBE_SIZE + cy;
        int global_z = block_origin_z + thread_z * d_CUBE_SIZE + cz;

        if (global_x >= 1 && global_x < d_N - 1 &&
            global_y >= 1 && global_y < d_N - 1 &&
            global_z >= 1 && global_z < d_N - 1) {
          out[global_x * d_N * d_N + global_y * d_N + global_z] =
              0.8 *
              (shmem[(thread_x * d_CUBE_SIZE + cx) * dx +
                     (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                     (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 2) * dx +
                     (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                     (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                     (thread_y * d_CUBE_SIZE + cy) * dy +
                     (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                     (thread_y * d_CUBE_SIZE + cy + 2) * dy +
                     (thread_z * d_CUBE_SIZE + cz + 1)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                     (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                     (thread_z * d_CUBE_SIZE + cz)] +
               shmem[(thread_x * d_CUBE_SIZE + cx + 1) * dx +
                     (thread_y * d_CUBE_SIZE + cy + 1) * dy +
                     (thread_z * d_CUBE_SIZE + cz + 2)]);
        }
      }
    }
  }
}

__host__ void check_result(const double* w_ref, const double* w_opt,
                           const uint64_t size) {
  double maxdiff = 0.0;
  int numdiffs = 0;

  for (uint64_t i = 0; i < size; i++) {
    for (uint64_t j = 0; j < size; j++) {
      for (uint64_t k = 0; k < size; k++) {
        uint64_t idx = i*size*size + j*size + k;  
        double this_diff = w_ref[idx] - w_opt[idx];
        if (std::fabs(this_diff) > THRESHOLD) {
          numdiffs++;
          if (std::fabs(this_diff) > std::fabs(maxdiff)) maxdiff = this_diff;
        }
      }
    }
  }

  if (numdiffs > 0) {
    cout << numdiffs << " Diffs found over THRESHOLD " << THRESHOLD
         << "; Max Diff = " << maxdiff << endl;
  } else {
    cout << "No differences found between base and test versions\n";
  }
}

void print_mat(const double* A) {
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      for (int k = 0; k < N; ++k) {
        printf("%lf,", A[i * N * N + j * N + k]);
      }
      printf("      ");
    }
    printf("\n");
  }
}

int main() {
  uint64_t NUM_ELEMS = (N * N * N);
  uint64_t SIZE_BYTES = (N * N * N) * sizeof(double);

  auto cpu_start = HR::now();
  auto* h_in = new double[NUM_ELEMS];
  auto* h_out_cpu = new double[NUM_ELEMS];
  auto* h_out_gpu = new double[NUM_ELEMS];

  srand(42);
  for (uint64_t i = 0; i < NUM_ELEMS; i++) {
    h_in[i] = static_cast<double>(rand());
  }
  std::fill_n(h_out_cpu, NUM_ELEMS, 0.0);
  std::fill_n(h_out_gpu, NUM_ELEMS, 0.0);
  
  auto cpu_start_without_data_init = HR::now();
  stencil(h_in, h_out_cpu);
  auto cpu_end_without_data_init = HR::now();
  auto cpu_end = HR::now();
  auto duration_without_data_init = duration_cast<milliseconds>(cpu_end_without_data_init - cpu_start_without_data_init).count();
  auto duration = duration_cast<milliseconds>(cpu_end - cpu_start).count();
  cout << "Stencil time on CPU: " << duration << " ms\n";
  cout << "Stencil time on CPU without data init: " << duration_without_data_init << " ms\n";


  // Launch naive kernel
  cudaEvent_t start_naive, end_naive, start_kernel_naive_without_copy, end_kernel_naive_without_copy;
  cudaEventCreate(&start_naive);
  cudaEventCreate(&end_naive);
  cudaEventCreate(&start_kernel_naive_without_copy);
  cudaEventCreate(&end_kernel_naive_without_copy);

  cudaEventRecord(start_naive);

  double* d_in_naive = nullptr;
  cudaMalloc(&d_in_naive, SIZE_BYTES);
  double* d_out_naive = nullptr;
  cudaMalloc(&d_out_naive, SIZE_BYTES);
  cudaMemcpy(d_in_naive, h_in, SIZE_BYTES, cudaMemcpyHostToDevice);
  cudaMemset(d_out_naive, 0, SIZE_BYTES);
  cudaMemcpyToSymbol(d_N, &N, sizeof(uint64_t));
  dim3 block_naive(8, 8, 8);
  dim3 grid_naive((N + block_naive.x - 1) / block_naive.x,
                  (N + block_naive.y - 1) / block_naive.y,
                  (N + block_naive.z - 1) / block_naive.z);
  cudaEventRecord(start_kernel_naive_without_copy);
  naive_kernel<<< grid_naive, block_naive>>>(d_in_naive, d_out_naive);
  cudaCheckError(cudaPeekAtLastError());
  cudaEventRecord(end_kernel_naive_without_copy);
  cudaEventSynchronize(end_kernel_naive_without_copy);

  cudaMemcpy(h_out_gpu, d_out_naive, SIZE_BYTES, cudaMemcpyDeviceToHost);

  cudaEventRecord(end_naive);
  cudaEventSynchronize(end_naive);

  float kernel_time_naive = 0.0f;
  float kernel_time_naive_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time_naive, start_naive, end_naive);
  cudaEventElapsedTime(&kernel_time_naive_without_copy, start_kernel_naive_without_copy, end_kernel_naive_without_copy);
  cout << "Naive kernel time: " << kernel_time_naive << " ms\n";
  cout << "Naive kernel time without copy: " << kernel_time_naive_without_copy << " ms\n";

  check_result(h_out_cpu, h_out_gpu, N);

  cudaFree(d_in_naive);
  cudaFree(d_out_naive);

  cudaEventDestroy(start_naive);
  cudaEventDestroy(end_naive);
  cudaEventDestroy(start_kernel_naive_without_copy);
  cudaEventDestroy(end_kernel_naive_without_copy);

  cudaCheckError(cudaDeviceSynchronize());

  // Launch shmem kernel
  cudaEvent_t start_shmem, end_shmem, start_kernel_shmem_without_copy, end_kernel_shmem_without_copy;
  cudaEventCreate(&start_shmem);
  cudaEventCreate(&end_shmem);
  cudaEventCreate(&start_kernel_shmem_without_copy);
  cudaEventCreate(&end_kernel_shmem_without_copy);

  cudaEventRecord(start_shmem);

  double* d_in_shmem = nullptr;
  cudaMalloc(&d_in_shmem, SIZE_BYTES);
  double* d_out_shmem = nullptr;
  cudaMalloc(&d_out_shmem, SIZE_BYTES);
  cudaMemcpy(d_in_shmem, h_in, SIZE_BYTES, cudaMemcpyHostToDevice);
  cudaMemset(d_out_shmem, 0, SIZE_BYTES);
  dim3 block_shmem(8, 8, 8);
  dim3 grid_shmem((N + block_shmem.x - 1) / block_shmem.x,
                  (N + block_shmem.y - 1) / block_shmem.y,
                  (N + block_shmem.z - 1) / block_shmem.z);
  size_t shmem_size = (block_shmem.x + 2) * (block_shmem.y + 2) * (block_shmem.z + 2) * sizeof(double);

  cudaEventRecord(start_kernel_shmem_without_copy);
  shmem_kernel<<< grid_shmem, block_shmem, shmem_size>>>(d_in_shmem, d_out_shmem); 
  cudaCheckError(cudaPeekAtLastError());
  cudaEventRecord(end_kernel_shmem_without_copy);
  cudaEventSynchronize(end_kernel_shmem_without_copy);

  cudaMemcpy(h_out_gpu, d_out_shmem, SIZE_BYTES, cudaMemcpyDeviceToHost);

  cudaEventRecord(end_shmem);
  cudaEventSynchronize(end_shmem);

  float kernel_time_shmem = 0.0f;
  float kernel_time_Shmem_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time_shmem, start_shmem, end_shmem);
  cudaEventElapsedTime(&kernel_time_Shmem_without_copy, start_kernel_shmem_without_copy, end_kernel_shmem_without_copy);
  std::cout << "Shmem kernel time: " << kernel_time_shmem << " ms\n";
  std::cout << "Shmem kernel time without copy: " << kernel_time_Shmem_without_copy << " ms\n";
  check_result(h_out_cpu, h_out_gpu, N);

  cudaFree(d_in_shmem);
  cudaFree(d_out_shmem);
  cudaEventDestroy(start_shmem);
  cudaEventDestroy(end_shmem);
  cudaEventDestroy(start_kernel_shmem_without_copy);
  cudaEventDestroy(end_kernel_shmem_without_copy);

  cudaCheckError(cudaDeviceSynchronize());

  // Launch optimized kernel
  cudaEvent_t start_opt, end_opt, start_kernel_opt_without_copy, end_kernel_opt_without_copy;
  cudaEventCreate(&start_opt);
  cudaEventCreate(&end_opt);
  cudaEventCreate(&start_kernel_opt_without_copy);
  cudaEventCreate(&end_kernel_opt_without_copy);

  cudaEventRecord(start_opt);

  double* d_in_opt = nullptr;
  cudaMalloc(&d_in_opt, SIZE_BYTES);
  double* d_out_opt = nullptr;
  cudaMalloc(&d_out_opt, SIZE_BYTES);
  cudaMemcpy(d_in_opt, h_in, SIZE_BYTES, cudaMemcpyHostToDevice);
  cudaMemset(d_out_opt, 0, SIZE_BYTES);
  cudaMemcpyToSymbol(d_N, &N, sizeof(uint64_t));
  cudaMemcpyToSymbol(d_CUBE_SIZE, &CUBE_SIZE, sizeof(uint64_t));
  const size_t max_shared_mem_per_block = get_max_shared_mem_per_block();
  dim3 requested_block_opt(8, 8, 8);
  dim3 block_opt = adjust_block_dim(requested_block_opt, CUBE_SIZE,
                                    max_shared_mem_per_block);
  const uint64_t block_coverage_x =
      static_cast<uint64_t>(block_opt.x) * CUBE_SIZE;
  const uint64_t block_coverage_y =
      static_cast<uint64_t>(block_opt.y) * CUBE_SIZE;
  const uint64_t block_coverage_z =
      static_cast<uint64_t>(block_opt.z) * CUBE_SIZE;
  // each thread now works on a cuboid of size CUBE_SIZE x CUBE_SIZE x CUBE_SIZE
  dim3 grid_opt((N + block_coverage_x - 1) / block_coverage_x,
                (N + block_coverage_y - 1) / block_coverage_y,
                (N + block_coverage_z - 1) / block_coverage_z);
  size_t shmem_size_opt = shared_mem_bytes_for_block(block_opt, CUBE_SIZE);

  cudaEventRecord(start_kernel_opt_without_copy);
  opt_kernel<<< grid_opt, block_opt, shmem_size_opt>>>(d_in_opt, d_out_opt);
  cudaCheckError(cudaPeekAtLastError());
  cudaEventRecord(end_kernel_opt_without_copy);
  cudaEventSynchronize(end_kernel_opt_without_copy);

  cudaMemcpy(h_out_gpu, d_out_opt, SIZE_BYTES, cudaMemcpyDeviceToHost);

  cudaEventRecord(end_opt);
  cudaEventSynchronize(end_opt);

  float kernel_time_opt = 0.0f;
  float kernel_time_opt_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time_opt, start_opt, end_opt);
  cudaEventElapsedTime(&kernel_time_opt_without_copy, start_kernel_opt_without_copy, end_kernel_opt_without_copy);
  std::cout << "Optimized kernel time: " << kernel_time_opt << " ms\n";
  std::cout << "Optimized kernel time without copy: " << kernel_time_opt_without_copy << " ms\n";
  check_result(h_out_cpu, h_out_gpu, N);

  cudaFree(d_in_opt);
  cudaFree(d_out_opt);
  cudaEventDestroy(start_opt);
  cudaEventDestroy(end_opt);
  cudaEventDestroy(start_kernel_opt_without_copy);
  cudaEventDestroy(end_kernel_opt_without_copy);


  cudaCheckError(cudaDeviceSynchronize());
  
  // Launch pinned kernel
  cudaEvent_t start_pinned, end_pinned, start_kernel_pinned_without_copy, end_kernel_pinned_without_copy;
  cudaEventCreate(&start_pinned);
  cudaEventCreate(&end_pinned);
  cudaEventCreate(&start_kernel_pinned_without_copy);
  cudaEventCreate(&end_kernel_pinned_without_copy);

  double* h_in_pinned = nullptr;
  cudaMallocHost((void**)&h_in_pinned, SIZE_BYTES);
  double* h_out_pinned = nullptr;
  cudaMallocHost((void**)&h_out_pinned, SIZE_BYTES);
  std::copy(h_in, h_in + NUM_ELEMS, h_in_pinned);
  std::fill_n(h_out_pinned, NUM_ELEMS, 0.0);

  cudaEventRecord(start_pinned);
  double* d_in_pinned = nullptr;
  cudaMalloc(&d_in_pinned, SIZE_BYTES);
  double* d_out_pinned = nullptr;
  cudaMalloc(&d_out_pinned, SIZE_BYTES);
  cudaMemcpy(d_in_pinned, h_in_pinned, SIZE_BYTES, cudaMemcpyHostToDevice);
  cudaMemset(d_out_pinned, 0, SIZE_BYTES);
  cudaMemcpyToSymbol(d_N, &N, sizeof(uint64_t));
  cudaMemcpyToSymbol(d_CUBE_SIZE, &CUBE_SIZE, sizeof(uint64_t));

  cudaEventRecord(start_kernel_pinned_without_copy);
  pinned_kernel<<< grid_opt, block_opt, shmem_size_opt>>>(d_in_pinned, d_out_pinned);
  cudaCheckError(cudaPeekAtLastError());
  cudaEventRecord(end_kernel_pinned_without_copy);
  cudaEventSynchronize(end_kernel_pinned_without_copy);

  cudaMemcpy(h_out_pinned, d_out_pinned, SIZE_BYTES, cudaMemcpyDeviceToHost);
  cudaEventRecord(end_pinned);
  cudaEventSynchronize(end_pinned);

  float kernel_time_pinned = 0.0f;
  float kernel_time_pinned_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time_pinned, start_pinned, end_pinned);
  cudaEventElapsedTime(&kernel_time_pinned_without_copy, start_kernel_pinned_without_copy, end_kernel_pinned_without_copy);
  std::cout << "Pinned kernel time: " << kernel_time_pinned << " ms\n";
  std::cout << "Pinned kernel time without copy: " << kernel_time_pinned_without_copy << " ms\n";
  check_result(h_out_cpu, h_out_pinned, N);

  cudaFreeHost(h_in_pinned);
  cudaFreeHost(h_out_pinned);
  cudaFree(d_in_pinned);
  cudaFree(d_out_pinned);
  cudaEventDestroy(start_pinned);
  cudaEventDestroy(end_pinned);
  cudaEventDestroy(start_kernel_pinned_without_copy);
  cudaEventDestroy(end_kernel_pinned_without_copy);

  delete[] h_in;
  delete[] h_out_cpu;
  delete[] h_out_gpu;

  return EXIT_SUCCESS;
}

