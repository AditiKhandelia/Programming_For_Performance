#include <cstdlib>
#include <cstdint>
#include <cuda.h>
#include <iostream>
#include <numeric>
#include <sys/time.h>

#define THRESHOLD (std::numeric_limits<float>::epsilon())

using std::cerr;
using std::cout;
using std::endl;

__constant__ float filter_2D[3 * 3];
__constant__ float filter_3D[3 * 3 * 3];

#define cudaCheckError(ans)                                                    \
  { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

const uint64_t N = (1 << 5);
__constant__ uint64_t d_N;

__global__ void kernel2D_basic(const float* input, float* output, const float* filter) {
  uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < d_N * d_N) {
    uint64_t i = idx / d_N;
    uint64_t j = idx % d_N;
    float sum = 0.0;
    for (int di = -1; di <= 1; di++) {
      for (int dj = -1; dj <= 1; dj++) {
        int ni = i + di;
        int nj = j + dj;
        if (ni >= 0 && ni < d_N && nj >= 0 && nj < d_N) {
          uint64_t input_idx = ni * d_N + nj;
          uint64_t filter_idx = (di + 1) * 3 + (dj + 1);
          sum += input[input_idx] * filter[filter_idx];
        }
      }
    }
    output[i * d_N + j] = sum / 9.0;
  }
}

__global__ void kernel2D_opt(const float* input, float* output) {
  uint64_t x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t y_idx = blockIdx.y * blockDim.y + threadIdx.y;

  extern __shared__ float shared_mem[];
  uint64_t shared_width = blockDim.x + 2;
  uint64_t shared_height = blockDim.y + 2;

  if (x_idx < d_N && y_idx < d_N) {
    shared_mem[(threadIdx.y + 1) * shared_width + (threadIdx.x + 1)] =
        input[y_idx * d_N + x_idx];

    if (threadIdx.x == 0) {
      float value = 0.0;
      if (x_idx > 0) {
        value = input[y_idx * d_N + (x_idx - 1)];
      }
      shared_mem[(threadIdx.y + 1) * shared_width + 0] = value;
    }
    if (threadIdx.x == blockDim.x - 1) {
      float value = 0.0;
      if (x_idx < d_N - 1) {
        value = input[y_idx * d_N + (x_idx + 1)];
      }
      shared_mem[(threadIdx.y + 1) * shared_width + (blockDim.x + 1)] = value;
    }
    if (threadIdx.y == 0) {
      float value = 0.0;
      if (y_idx > 0) {
        value = input[(y_idx - 1) * d_N + x_idx];
      }
      shared_mem[0 * shared_width + (threadIdx.x + 1)] = value;
    }
    if (threadIdx.y == blockDim.y - 1) {
      float value = 0.0;
      if (y_idx < d_N - 1) {
        value = input[(y_idx + 1) * d_N + x_idx];
      }
      shared_mem[(blockDim.y + 1) * shared_width + (threadIdx.x + 1)] = value;
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      float value = 0.0;
      if (x_idx > 0 && y_idx > 0) {
        value = input[(y_idx - 1) * d_N + (x_idx - 1)];
      }
      shared_mem[0 * shared_width + 0] = value;
    }
    if (threadIdx.x == blockDim.x - 1 && threadIdx.y == 0) {
      float value = 0.0;
      if (x_idx < d_N - 1 && y_idx > 0) {
        value = input[(y_idx - 1) * d_N + (x_idx + 1)];
      }
      shared_mem[0 * shared_width + (blockDim.x + 1)] = value;
    }
    if (threadIdx.x == 0 && threadIdx.y == blockDim.y - 1) {
      float value = 0.0;
      if (x_idx > 0 && y_idx < d_N - 1) {
        value = input[(y_idx + 1) * d_N + (x_idx - 1)];
      }
      shared_mem[(blockDim.y + 1) * shared_width + 0] = value;
    }
    if (threadIdx.x == blockDim.x - 1 && threadIdx.y == blockDim.y - 1) {
      float value = 0.0;
      if (x_idx < d_N - 1 && y_idx < d_N - 1) {
        value = input[(y_idx + 1) * d_N + (x_idx + 1)];
      }
      shared_mem[(blockDim.y + 1) * shared_width + (blockDim.x + 1)] = value;
    }
  }

  __syncthreads();

  if (x_idx < d_N && y_idx < d_N) {
    float sum = 0.0;
    #pragma unroll 2
    for (int di = -1; di <= 1; di++) {
      for (int dj = -1; dj <= 1; dj++) {
        uint64_t shared_x = threadIdx.x + 1 + dj;
        uint64_t shared_y = threadIdx.y + 1 + di;
        uint64_t filter_idx = (di + 1) * 3 + (dj + 1);
        sum += shared_mem[shared_y * shared_width + shared_x] * filter_2D[filter_idx];
      }
    }
    output[y_idx * d_N + x_idx] = sum / 9.0;
  }

}

__global__ void kernel3D_basic(const float* input, float* output, const float* filter) {
  uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < d_N * d_N * d_N) {
    uint64_t i = idx / (d_N * d_N);
    uint64_t j = (idx / d_N) % d_N;
    uint64_t k = idx % d_N;
    float sum = 0.0;
    for (int di = -1; di <= 1; di++) {
      for (int dj = -1; dj <= 1; dj++) {
        for (int dk = -1; dk <= 1; dk++) {
          int ni = i + di;
          int nj = j + dj;
          int nk = k + dk;
          if (ni >= 0 && ni < d_N && nj >= 0 && nj < d_N && nk >= 0 &&
              nk < d_N) {
            uint64_t input_idx = ni * d_N * d_N + nj * d_N + nk;
            uint64_t filter_idx = (di + 1) * 9 + (dj + 1) * 3 + (dk + 1);
            sum += input[input_idx] * filter[filter_idx];
          }
        }
      }
    }
    output[i * d_N * d_N + j * d_N + k] = sum / 27.0;
  }
}

__global__ void kernel3D_opt(const float* input, float* output) {
  uint64_t x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t y_idx = blockIdx.y * blockDim.y + threadIdx.y;
  uint64_t z_idx = blockIdx.z * blockDim.z + threadIdx.z;

  extern __shared__ float shared_mem[];
  uint64_t shared_width = blockDim.x + 2;
  uint64_t shared_height = blockDim.y + 2;
  uint64_t shared_depth = blockDim.z + 2;

  if (x_idx < d_N && y_idx < d_N && z_idx < d_N) {
    shared_mem[((threadIdx.z + 1) * shared_height + (threadIdx.y + 1)) * shared_width + (threadIdx.x + 1)] =
        input[(z_idx * d_N * d_N) + (y_idx * d_N) + x_idx];

    if (threadIdx.x == 0) {
      float value = 0.0;
      if (x_idx > 0) {
        value = input[(z_idx * d_N * d_N) + (y_idx * d_N) + (x_idx - 1)];
      }
      shared_mem[((threadIdx.z + 1) * shared_height + (threadIdx.y + 1)) * shared_width + 0] = value;
    }
    if (threadIdx.x == blockDim.x - 1) {
      float value = 0.0;
      if (x_idx < d_N - 1) {
        value = input[(z_idx * d_N * d_N) + (y_idx * d_N) + (x_idx + 1)];
      }
      shared_mem[((threadIdx.z + 1) * shared_height + (threadIdx.y + 1)) * shared_width + (blockDim.x + 1)] = value;
    }
    if (threadIdx.y == 0) {
      float value = 0.0;
      if (y_idx > 0) {
        value = input[(z_idx * d_N * d_N) + ((y_idx - 1) * d_N) + x_idx];
      }
      shared_mem[((threadIdx.z + 1) * shared_height + 0) * shared_width + (threadIdx.x + 1)] = value;
    }
    if (threadIdx.y == blockDim.y - 1) {
      float value = 0.0;
      if (y_idx < d_N - 1) {
        value = input[(z_idx * d_N * d_N) + ((y_idx + 1) * d_N) + x_idx];
      }
      shared_mem[((threadIdx.z + 1) * shared_height + (blockDim.y + 1)) * shared_width + (threadIdx.x + 1)] = value;
    }
    if (threadIdx.z == 0) {
      float value = 0.0;
      if (z_idx > 0) {
        value = input[((z_idx - 1) * d_N * d_N) + (y_idx * d_N) + x_idx];
      }
      shared_mem[(0 * shared_height + (threadIdx.y + 1)) * shared_width + (threadIdx.x + 1)] = value;
    }
    if (threadIdx.z == blockDim.z - 1) {
      float value = 0.0;
      if (z_idx < d_N - 1) {
        value = input[((z_idx + 1) * d_N * d_N) + (y_idx * d_N) + x_idx];
      }
      shared_mem[((blockDim.z + 1) * shared_height + (threadIdx.y + 1)) * shared_width + (threadIdx.x + 1)] = value;
    }
  }

  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    int64_t base_x = static_cast<int64_t>(blockIdx.x) * blockDim.x;
    int64_t base_y = static_cast<int64_t>(blockIdx.y) * blockDim.y;
    int64_t base_z = static_cast<int64_t>(blockIdx.z) * blockDim.z;
    int64_t n64 = static_cast<int64_t>(d_N);

    for (uint64_t lz = 0; lz < shared_depth; ++lz) {
      for (uint64_t ly = 0; ly < shared_height; ++ly) {
        for (uint64_t lx = 0; lx < shared_width; ++lx) {
          bool boundary_x = (lx == 0) || (lx == shared_width - 1);
          bool boundary_y = (ly == 0) || (ly == shared_height - 1);
          bool boundary_z = (lz == 0) || (lz == shared_depth - 1);
          int boundary_count = static_cast<int>(boundary_x) + static_cast<int>(boundary_y) +
                               static_cast<int>(boundary_z);
          if (boundary_count < 2) {
            continue;  
          }

          int64_t global_x = base_x + static_cast<int64_t>(lx) - 1;
          int64_t global_y = base_y + static_cast<int64_t>(ly) - 1;
          int64_t global_z = base_z + static_cast<int64_t>(lz) - 1;

          float value = 0.0;
          if (global_x >= 0 && global_x < n64 && global_y >= 0 && global_y < n64 &&
              global_z >= 0 && global_z < n64) {
            uint64_t gx = static_cast<uint64_t>(global_x);
            uint64_t gy = static_cast<uint64_t>(global_y);
            uint64_t gz = static_cast<uint64_t>(global_z);
            value = input[(gz * d_N + gy) * d_N + gx];
          }

          shared_mem[(lz * shared_height + ly) * shared_width + lx] = value;
        }
      }
    }
  }
  __syncthreads();

  if (x_idx < d_N && y_idx < d_N && z_idx < d_N) {
    float sum = 0.0;
    #pragma unroll 3
    for (int di = -1; di <= 1; di++) {
      for (int dj = -1; dj <= 1; dj++) {
        for (int dk = -1; dk <= 1; dk++) {
          uint64_t shared_x = threadIdx.x + 1 + dk;
          uint64_t shared_y = threadIdx.y + 1 + dj;
          uint64_t shared_z = threadIdx.z + 1 + di;
          uint64_t filter_idx = (di + 1) * 9 + (dj + 1) * 3 + (dk + 1);
          sum += shared_mem[(shared_z * shared_height + shared_y) * shared_width + shared_x] * filter_3D[filter_idx];
        }
      }
    }
    output[(z_idx * d_N * d_N) + (y_idx * d_N) + x_idx] = sum / 27.0;
  }
}

__host__ void cpu_2D(float** __restrict__ input, float** __restrict__ output) {
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      float sum = 0.0f;
      for (int di = -1; di <= 1; di++) {
        for (int dj = -1; dj <= 1; dj++) {
          int ni = i + di;
          int nj = j + dj;
          if (ni >= 0 && ni < N && nj >= 0 && nj < N) {
            sum += input[ni][nj];
          }
        }
      }
      output[i][j] = sum / 9.0f;
    }
  }
}

__host__ void cpu_3D(float*** __restrict__ input, float*** __restrict__ output) {
  
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      for (uint64_t k = 0; k < N; k++) {
        float sum = 0.0f;
        for (int di = -1; di <= 1; di++) {
          for (int dj = -1; dj <= 1; dj++) {
            for (int dk = -1; dk <= 1; dk++) {
              int ni = i + di;
              int nj = j + dj;
              int nk = k + dk;
              if (ni >= 0 && ni < N && nj >= 0 && nj < N && nk >= 0 &&
                  nk < N) {
                sum += input[ni][nj][nk];
              }
            }
          }
        }
        output[i][j][k] = sum / 27.0f;
      }
    }
  }
}

__host__ void check_result_2D(float** w_ref, float** w_opt) {
  float maxdiff = 0.0;
  int numdiffs = 0;

  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      float this_diff = w_ref[i][j] - w_opt[i][j];
      if (std::fabs(this_diff) > THRESHOLD) {
        numdiffs++;
        if (this_diff > maxdiff) {
          maxdiff = this_diff;
        }
      }
    }
  }

  if (numdiffs > 0) {
    cout << "[2D] " << numdiffs << " diffs over THRESHOLD " << THRESHOLD
         << "; Max diff = " << maxdiff << endl;
  } else {
    cout << "[2D] No differences found between base and test versions\n";
  }
}

__host__ void check_result_3D(float*** w_ref, float*** w_opt) {
  float maxdiff = 0.0;
  int numdiffs = 0;

  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      for (uint64_t k = 0; k < N; k++) {
        float this_diff =
            w_ref[i][j][k] - w_opt[i][j][k];
        if (std::fabs(this_diff) > THRESHOLD) {
          numdiffs++;
          if (this_diff > maxdiff) {
            maxdiff = this_diff;
          }
        }
      }
    }
  }

  if (numdiffs > 0) {
    cout << numdiffs << " [3D] Diffs found over THRESHOLD " << THRESHOLD
         << "; Max Diff = " << maxdiff << endl;
  } else {
    cout << "[3D] No differences found between base and test versions\n";
  }
}

void print2D(const float* A) {
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      cout << A[i * N + j] << "\t";
    }
    cout << "n";
  }
}

void print3D(const float* A) {
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      for (int k = 0; k < N; ++k) {
        cout << A[i * N * N + j * N + k] << "\t";
      }
      cout << "n";
    }
    cout << "n";
  }
}

double rtclock() { 
  struct timezone Tzp;
  struct timeval Tp;
  int stat;
  stat = gettimeofday(&Tp, &Tzp);
  if (stat != 0) {
    cout << "Error return from gettimeofday: " << stat << "\n";
  }
  return (Tp.tv_sec + Tp.tv_usec * 1.0e-6);
}

int main() {
  float** h_input_matrix2D;
  float** h_out_matrix2D;
  float** h_out_gpu_matrix2D;

  float* h_input_matrix2D_flat;
  float* h_out_gpu_matrix2D_flat;

  float* d_input_matrix2D;
  float* d_filter_matrix2D;
  float* d_out_matrix2D;

  h_input_matrix2D = (float**)malloc(N * sizeof(float*));
  for (uint64_t i = 0; i < N; i++) {
    h_input_matrix2D[i] = (float*)malloc(N * sizeof(float));
  }
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      h_input_matrix2D[i][j] = static_cast<float>(rand()) / RAND_MAX;
    }
  }
  h_input_matrix2D_flat = (float*)malloc(N * N * sizeof(float));
  h_out_matrix2D = (float**)malloc(N * sizeof(float*));
  h_out_gpu_matrix2D = (float**)malloc(N * sizeof(float*));
  for (uint64_t i = 0; i < N; i++) {
    h_out_matrix2D[i] = (float*)malloc(N * sizeof(float));
    h_out_gpu_matrix2D[i] = (float*)malloc(N * sizeof(float));
  }
  h_out_gpu_matrix2D_flat = (float*)malloc(N * N * sizeof(float));


  // calculate time for CPU
  double start_host_2D = rtclock();
  cpu_2D(h_input_matrix2D, h_out_matrix2D);
  double end_host_2D = rtclock();
  cout << "CPU 2D time (ms): " << (end_host_2D - start_host_2D) * 1000.0f << "\n";



  cudaEvent_t start_kernel_2D, stop_kernel_2D, start_kernel_2D_without_data_copy, stop_kernel_2D_without_data_copy;
  cudaEventCreate(&start_kernel_2D);
  cudaEventCreate(&stop_kernel_2D);
  cudaEventCreate(&start_kernel_2D_without_data_copy);
  cudaEventCreate(&stop_kernel_2D_without_data_copy);

  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      h_input_matrix2D_flat[i * N + j] = h_input_matrix2D[i][j];
    }
  }

  float h_filter_matrix2D[9];
  for (int idx = 0; idx < 9; ++idx) {
    h_filter_matrix2D[idx] = 1.0;
  }

  cudaEventRecord(start_kernel_2D);
  cudaMalloc((void**)&d_input_matrix2D, N * N * sizeof(float));
  cudaMalloc((void**)&d_out_matrix2D, N * N * sizeof(float));
  cudaMalloc((void**)&d_filter_matrix2D, 3 * 3 * sizeof(float));

  cudaMemcpy(d_input_matrix2D, h_input_matrix2D_flat, N * N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_filter_matrix2D, h_filter_matrix2D, 9 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(d_N, &N, sizeof(uint64_t));

  cudaEventRecord(start_kernel_2D_without_data_copy);
  int TPB = 1024;
  uint64_t BPG = (N * N + TPB - 1) / TPB;
  kernel2D_basic<<<BPG, TPB>>>(d_input_matrix2D, d_out_matrix2D, d_filter_matrix2D);
  cudaCheckError(cudaGetLastError());
  cudaEventRecord(stop_kernel_2D_without_data_copy);
  cudaEventSynchronize(stop_kernel_2D_without_data_copy);
  cudaEventRecord(stop_kernel_2D);
  cudaEventSynchronize(stop_kernel_2D);

  cudaMemcpy(h_out_gpu_matrix2D_flat, d_out_matrix2D, N * N * sizeof(float), cudaMemcpyDeviceToHost);
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      h_out_gpu_matrix2D[i][j] = h_out_gpu_matrix2D_flat[i * N + j];
    }
  }

  check_result_2D(h_out_matrix2D, h_out_gpu_matrix2D);

  float kernel_time_2D = 0.0f;
  cudaEventElapsedTime(&kernel_time_2D, start_kernel_2D, stop_kernel_2D);
  cout << "Kernel2D_basic time (ms): " << kernel_time_2D << "\n";

  float kernel_time_2D_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time_2D_without_copy, start_kernel_2D_without_data_copy, stop_kernel_2D_without_data_copy);
  cout << "Kernel2D_basic time without copy (ms): " << kernel_time_2D_without_copy << "\n";

  cudaFree(d_filter_matrix2D);
  

  cudaEventRecord(start_kernel_2D);
  cudaMemset(d_out_matrix2D, 0, N * N * sizeof(float));
  cudaMemcpyToSymbol(filter_2D, h_filter_matrix2D, 9 * sizeof(float));

  cudaEventRecord(start_kernel_2D_without_data_copy);
  dim3 blockSize2D(32, 32);
  dim3 gridSize2D((N + blockSize2D.x - 1) / blockSize2D.x,
                  (N + blockSize2D.y - 1) / blockSize2D.y);
  size_t sharedMemSize2D = (blockSize2D.x + 2) * (blockSize2D.y + 2) * sizeof(float);
  kernel2D_opt<<<gridSize2D, blockSize2D, sharedMemSize2D>>>(d_input_matrix2D, d_out_matrix2D);
  cudaCheckError(cudaGetLastError());
  cudaEventRecord(stop_kernel_2D_without_data_copy);
  cudaEventSynchronize(stop_kernel_2D_without_data_copy);
  cudaEventRecord(stop_kernel_2D);
  cudaEventSynchronize(stop_kernel_2D);

  cudaMemcpy(h_out_gpu_matrix2D_flat, d_out_matrix2D, N * N * sizeof(float), cudaMemcpyDeviceToHost);
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      h_out_gpu_matrix2D[i][j] = h_out_gpu_matrix2D_flat[i * N + j];
    }
  }
  check_result_2D(h_out_matrix2D, h_out_gpu_matrix2D);

  float kernel_time = 0.0f;
  cudaEventElapsedTime(&kernel_time, start_kernel_2D, stop_kernel_2D);
  cout << "kernel2D_opt time (ms): " << kernel_time << "\n";

  float kernel_time_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time_without_copy, start_kernel_2D_without_data_copy, stop_kernel_2D_without_data_copy);
  cout << "Kernel2D_opt time without copy (ms): " << kernel_time_without_copy << "\n";


  cudaFree(d_input_matrix2D);
  cudaFree(d_out_matrix2D);

  cudaEventDestroy(start_kernel_2D);
  cudaEventDestroy(stop_kernel_2D);
  cudaEventDestroy(start_kernel_2D_without_data_copy);
  cudaEventDestroy(stop_kernel_2D_without_data_copy);


  float*** h_input_matrix3D;
  float*** h_out_matrix3D;
  float*** h_out_gpu_matrix3D;

  float* h_input_matrix3D_flat;
  float* h_out_gpu_matrix3D_flat;

  float* d_input_matrix3D;
  float* d_filter_matrix3D;
  float* d_out_matrix3D; 

  h_input_matrix3D = (float***)malloc(N * sizeof(float**));
  for (uint64_t i = 0; i < N; i++) {
    h_input_matrix3D[i] = (float**)malloc(N * sizeof(float*));
    for (uint64_t j = 0; j < N; j++) {
      h_input_matrix3D[i][j] = (float*)malloc(N * sizeof(float));
    }
  }
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      for (uint64_t k = 0; k < N; k++) {
        h_input_matrix3D[i][j][k] = static_cast<float>(rand()) / RAND_MAX;
      }
    }
  }

  h_input_matrix3D_flat = (float*)malloc(N * N * N * sizeof(float));
  h_out_matrix3D = (float***)malloc(N * sizeof(float**));
  h_out_gpu_matrix3D = (float***)malloc(N * sizeof(float**));
  for (uint64_t i = 0; i < N; i++) {
    h_out_matrix3D[i] = (float**)malloc(N * sizeof(float*));
    h_out_gpu_matrix3D[i] = (float**)malloc(N * sizeof(float*));
    for (uint64_t j = 0; j < N; j++) {
      h_out_matrix3D[i][j] = (float*)malloc(N * sizeof(float));
      h_out_gpu_matrix3D[i][j] = (float*)malloc(N * sizeof(float));
    }
  }
  h_out_gpu_matrix3D_flat = (float*)malloc(N * N * N * sizeof(float));

  // calculate time for CPU
  double start_host_3D = rtclock();
  cpu_3D(h_input_matrix3D, h_out_matrix3D);
  double end_host_3D = rtclock();
  cout << "CPU 3D time (ms): " << (end_host_3D - start_host_3D) * 1000.0f << "\n";

  cudaEvent_t start_kernel_3D, stop_kernel_3D, start_kernel_3D_without_data_copy, stop_kernel_3D_without_data_copy;
  cudaEventCreate(&start_kernel_3D);
  cudaEventCreate(&stop_kernel_3D);
  cudaEventCreate(&start_kernel_3D_without_data_copy);
  cudaEventCreate(&stop_kernel_3D_without_data_copy);

  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      for (uint64_t k = 0; k < N; k++) {
        h_input_matrix3D_flat[i * N * N + j * N + k] = h_input_matrix3D[i][j][k];
      }
    }
  }

  float h_filter_matrix3D[27];
  for (int idx = 0; idx < 27; ++idx) {
    h_filter_matrix3D[idx] = 1.0;
  }

  cudaEventRecord(start_kernel_3D);
  cudaMalloc((void**)&d_input_matrix3D, N * N * N * sizeof(float));
  cudaMalloc((void**)&d_out_matrix3D, N * N * N * sizeof(float));
  cudaMalloc((void**)&d_filter_matrix3D, 3 * 3 * 3 * sizeof(float));

  cudaMemcpy(d_input_matrix3D, h_input_matrix3D_flat, N * N * N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_filter_matrix3D, h_filter_matrix3D, 27 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(d_N, &N, sizeof(uint64_t));

  cudaEventRecord(start_kernel_3D_without_data_copy);
  TPB = 1024;
  BPG = (N * N * N + TPB - 1) / TPB;
  kernel3D_basic<<<BPG, TPB>>>(d_input_matrix3D, d_out_matrix3D, d_filter_matrix3D);
  cudaCheckError(cudaGetLastError());
  cudaEventRecord(stop_kernel_3D_without_data_copy);
  cudaEventSynchronize(stop_kernel_3D_without_data_copy);
  cudaEventRecord(stop_kernel_3D);
  cudaEventSynchronize(stop_kernel_3D);

  cudaMemcpy(h_out_gpu_matrix3D_flat, d_out_matrix3D, N * N * N * sizeof(float), cudaMemcpyDeviceToHost);
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      for (uint64_t k = 0; k < N; k++) {
        h_out_gpu_matrix3D[i][j][k] = h_out_gpu_matrix3D_flat[i * N * N + j * N + k];
      }
    }
  }

  check_result_3D(h_out_matrix3D, h_out_gpu_matrix3D);

  float kernel_time_3D = 0.0f;
  cudaEventElapsedTime(&kernel_time_3D, start_kernel_3D, stop_kernel_3D);
  cout << "Kernel3D_basic time (ms): " << kernel_time_3D << "\n";

  float kernel_time_3D_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time_3D_without_copy, start_kernel_3D_without_data_copy, stop_kernel_3D_without_data_copy);
  cout << "Kernel3D_basic time without copy (ms): " << kernel_time_3D_without_copy << "\n";

  cudaFree(d_filter_matrix3D);

  cudaEventRecord(start_kernel_3D);
  cudaMemset(d_out_matrix3D, 0, N * N * N * sizeof(float));
  cudaMemcpyToSymbol(filter_3D, h_filter_matrix3D, 27 * sizeof(float));

  cudaEventRecord(start_kernel_3D_without_data_copy);
  dim3 blockSize3D(8, 8, 8);
  dim3 gridSize3D((N + blockSize3D.x - 1) / blockSize3D.x,
                  (N + blockSize3D.y - 1) / blockSize3D.y,
                  (N + blockSize3D.z - 1) / blockSize3D.z);
  size_t sharedMemSize3D = (blockSize3D.x + 2) * (blockSize3D.y + 2) * (blockSize3D.z + 2) * sizeof(float);
  kernel3D_opt<<<gridSize3D, blockSize3D, sharedMemSize3D>>>(d_input_matrix3D, d_out_matrix3D);
  cudaCheckError(cudaGetLastError());
  cudaEventRecord(stop_kernel_3D_without_data_copy);
  cudaEventSynchronize(stop_kernel_3D_without_data_copy);
  cudaEventRecord(stop_kernel_3D);
  cudaEventSynchronize(stop_kernel_3D);

  cudaMemcpy(h_out_gpu_matrix3D_flat, d_out_matrix3D, N * N * N * sizeof(float), cudaMemcpyDeviceToHost);
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      for (uint64_t k = 0; k < N; k++) {
        h_out_gpu_matrix3D[i][j][k] = h_out_gpu_matrix3D_flat[i * N * N + j * N + k];
      }
    }
  }

  check_result_3D(h_out_matrix3D, h_out_gpu_matrix3D);

  float kernel_time3D_opt = 0.0f;
  cudaEventElapsedTime(&kernel_time3D_opt, start_kernel_3D, stop_kernel_3D);
  cout << "kernel3D_opt time (ms): " << kernel_time3D_opt << "\n";

  float kernel_time3D_opt_without_copy = 0.0f;
  cudaEventElapsedTime(&kernel_time3D_opt_without_copy, start_kernel_3D_without_data_copy, stop_kernel_3D_without_data_copy);
  cout << "kernel3D_opt time without copy (ms): " << kernel_time3D_opt_without_copy << "\n";

  cudaFree(d_input_matrix3D);
  cudaFree(d_out_matrix3D);

  cudaEventDestroy(start_kernel_3D);
  cudaEventDestroy(stop_kernel_3D);

  for (uint64_t i = 0; i < N; i++) {
    free(h_input_matrix2D[i]);
    free(h_out_matrix2D[i]);
    free(h_out_gpu_matrix2D[i]);
  }
  free(h_input_matrix2D);
  free(h_out_matrix2D);
  free(h_out_gpu_matrix2D);
  free(h_input_matrix2D_flat);
  free(h_out_gpu_matrix2D_flat);  

  return EXIT_SUCCESS;
}
