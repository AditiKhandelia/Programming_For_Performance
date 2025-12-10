#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>
#include <iterator>

using std::cerr;
using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint64_t N = 1LL << 30;
__constant__ uint32_t d_base_value;
__constant__ uint32_t d_current_size;
__constant__ uint32_t d_num_iterations_per_block;
__constant__ uint32_t d_num_blocks;

#define cudaCheckError(ans)                                                    \
  { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line,  bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

__global__ void cte_sum_per_block_before(const uint32_t* input, uint32_t* output, uint32_t* output_block) {
  uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  extern __shared__ uint32_t temp[];
  if (idx < d_current_size) {
    temp[threadIdx.x] = input[idx];
  } else {
    temp[threadIdx.x] = 0;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    temp[0] += d_base_value;
  }
  __syncthreads();

  for (uint64_t iteration = 0; iteration < d_num_iterations_per_block; iteration++) {
    uint64_t stride = 1 << iteration;
    uint32_t val = 0;
    if (threadIdx.x >= stride) {
      val = temp[threadIdx.x - stride];
    }
    __syncthreads();
    temp[threadIdx.x] += val;
    __syncthreads();
  }

  uint32_t block_offset = blockIdx.x * blockDim.x;
  uint32_t elems_in_block = 0;
  if (block_offset < d_current_size) {
    uint32_t remaining = d_current_size - block_offset;
    elems_in_block = remaining < blockDim.x ? remaining : blockDim.x;
  }
  if (elems_in_block > 0 && threadIdx.x == elems_in_block - 1 &&
      (blockIdx.x + 1 < gridDim.x)) {
    output_block[blockIdx.x + 1] = temp[threadIdx.x];
  }

  if (idx < d_current_size) {
    output[idx] = temp[threadIdx.x];
  }
}

__global__ void cte_sum_block_addition(uint32_t* output_block) {
  extern __shared__ uint32_t shmem[];
  uint32_t* temp_block = shmem;
  uint32_t* temp_vals = shmem + d_num_blocks;

  const uint64_t idx = threadIdx.x;
  const uint64_t num_elements_per_thread =
      (static_cast<uint64_t>(d_num_blocks) + blockDim.x - 1) / blockDim.x;
  const uint64_t start_index = idx * num_elements_per_thread;
  const uint64_t end_index = start_index + num_elements_per_thread;

  for (uint64_t i = start_index; i < end_index && i < d_num_blocks; i++) {
    temp_block[i] = output_block[i];
  }

  __syncthreads();

  for (uint64_t iteration = 0; iteration < d_num_iterations_per_block;
       iteration++) {
    uint64_t stride = 1ULL << iteration;
    for (uint64_t i = start_index; i < end_index && i < d_num_blocks; i++) {
      temp_vals[i] = (i >= stride) ? temp_block[i - stride] : 0;
    }
    __syncthreads();
    for (uint64_t i = start_index; i < end_index && i < d_num_blocks; i++) {
      temp_block[i] += temp_vals[i];
    }
    __syncthreads();
  }

  for (uint64_t i = start_index; i < end_index && i < d_num_blocks; i++) {
    output_block[i] = temp_block[i];
  }
}

__global__ void cte_sum_per_block_after(uint32_t* output, const uint32_t* output_block) {
  uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < d_current_size) {
    output[idx] += output_block[blockIdx.x];
  }
}

__global__ void uvm_sum() {}

__host__ void check_result(const uint32_t* w_ref, const uint32_t* w_opt, const uint64_t size) {
  for (uint64_t i = 0; i < size; i++) {
    if (w_ref[i] != w_opt[i]) {
      cout << "Differences found between the two arrays.\n";
      assert(false);
    }
  }
  cout << "No differences found between base and test versions\n";
}

__host__ void inclusive_prefix_sum(const uint32_t* input, uint32_t* output) {
  output[0] = input[0];
  for (uint64_t i = 1; i < N; i++) {
    output[i] = output[i - 1] + input[i];
  }
}

int main() {

  // std::inclusive_scan(h_input, h_input + N, std::ostream_iterator<int>(std::cout, " "));
  // cout <<"\n";

  auto cpu_start = HR::now();
  auto* h_input = new uint32_t[N];
  std::fill_n(h_input, N, 1);
  auto* h_output_cpu = new uint32_t[N];
  auto cpu_start_without_init = HR::now();
  inclusive_prefix_sum(h_input, h_output_cpu);
  auto cpu_end_without_init = HR::now();
  auto cpu_end = HR::now();
  auto duration = duration_cast<milliseconds>(cpu_end - cpu_start).count();
  auto duration_without_init = duration_cast<milliseconds>(cpu_end_without_init - cpu_start_without_init).count();
  cout << "------------------------\n";
  cout << "Time on CPU: " << duration << " ms\n";
  cout << "Time on CPU without Data Init: " << duration_without_init <<" ms\n";
  cout << h_output_cpu[N - 1] << "\n";
  
  auto* h_output_gpu = new uint32_t[N];

  // kernel without UVM
  uint64_t TPB = 1024;
  uint64_t h_num_blocks = 4096;
  uint64_t max_elements_per_iteration = TPB * h_num_blocks;
  uint64_t num_iterations = (N + max_elements_per_iteration - 1) / max_elements_per_iteration;
  const uint64_t max_transfer_bytes = 2ULL << 34; 
  const uint64_t max_chunk_elements = std::min<uint64_t>(N, max_transfer_bytes / sizeof(uint32_t));
  uint32_t* d_input = nullptr;
  uint32_t* d_output = nullptr; 
  uint32_t* d_output_block = nullptr;
  cudaCheckError(cudaMalloc((void**)&d_input, max_chunk_elements * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc((void**)&d_output, max_chunk_elements * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc((void**)&d_output_block, h_num_blocks * sizeof(uint32_t)));

  cudaEvent_t start, stop, start_kernel, stop_kernel;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventCreate(&start_kernel);
  cudaEventCreate(&stop_kernel);
  float time = 0.0f, time_kernel = 0.0f;
  uint32_t h_base_value = 0;
  for (uint64_t chunk_start = 0; chunk_start < N; chunk_start += max_chunk_elements) {
    uint64_t h_chunk_size = std::min(N - chunk_start, max_chunk_elements);
    cudaEventRecord(start);
    cudaCheckError(cudaMemcpy(d_input, h_input + chunk_start, h_chunk_size * sizeof(uint32_t), cudaMemcpyHostToDevice));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float current_time = 0.0f;
    cudaEventElapsedTime(&current_time, start, stop);
    time += current_time;
    uint64_t chunk_iterations = (h_chunk_size + max_elements_per_iteration - 1) / max_elements_per_iteration;

    for (uint64_t i = 0; i < chunk_iterations; i++) {
      uint64_t offset = i * max_elements_per_iteration;
      uint64_t h_current_size = std::min(h_chunk_size - offset, max_elements_per_iteration);

      cudaEventRecord(start);
      cudaCheckError(cudaMemset(d_output + offset, 0, h_current_size * sizeof(uint32_t)));
      cudaCheckError(cudaMemset(d_output_block, 0, h_num_blocks * sizeof(uint32_t)));
      cudaCheckError(cudaMemcpyToSymbol(d_base_value, &h_base_value, sizeof(uint32_t)));
      cudaCheckError(cudaMemcpyToSymbol(d_current_size, &h_current_size, sizeof(uint32_t)));
      cudaCheckError(cudaMemcpyToSymbol(d_num_blocks, &h_num_blocks, sizeof(uint32_t)));

      cudaEventRecord(start_kernel);
      uint64_t h_num_iterations_per_block = ceil(log2((double)TPB));
      cudaCheckError(cudaMemcpyToSymbol(d_num_iterations_per_block, &h_num_iterations_per_block, sizeof(uint32_t)));
      size_t shared_mem_bytes = TPB * sizeof(uint32_t);
      cte_sum_per_block_before<<<h_num_blocks, TPB, shared_mem_bytes>>>(d_input + offset, d_output + offset, d_output_block);


      h_num_iterations_per_block = ceil(log2((double)h_num_blocks));
      cudaCheckError(cudaMemcpyToSymbol(d_num_iterations_per_block, &h_num_iterations_per_block, sizeof(uint32_t)));
      shared_mem_bytes = 2 * h_num_blocks * sizeof(uint32_t);
      cte_sum_block_addition<<<1, TPB, shared_mem_bytes>>>(d_output_block);


      cte_sum_per_block_after<<<h_num_blocks, TPB>>>(d_output + offset, d_output_block);
      cudaEventRecord(stop_kernel);
      cudaEventSynchronize(stop_kernel);
      
      cudaEventRecord(stop);
      cudaEventSynchronize(stop);

      float current_time = 0.0f;
      cudaEventElapsedTime(&current_time, start, stop);
      time += current_time;
      float current_kernel_time = 0.0f;
      cudaEventElapsedTime(&current_kernel_time, start_kernel, stop_kernel);
      time_kernel += current_kernel_time;
      cudaCheckError(cudaMemcpy(&h_base_value, d_output + offset + h_current_size - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    }
    cudaCheckError(cudaMemcpy(h_output_gpu + chunk_start, d_output, h_chunk_size * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }
  cudaCheckError(cudaFree(d_output_block));
  cudaCheckError(cudaFree(d_output));
  cudaCheckError(cudaFree(d_input));
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaEventDestroy(start_kernel);
  cudaEventDestroy(stop_kernel);

  cout << "------------------------\n";
  cout << "Time without UVM: " << time << " ms\n";
  cout << "Kernel time without UVM: " << time_kernel << " ms\n";
  cout << h_output_gpu[N - 1] << "\n";
  check_result(h_output_cpu, h_output_gpu, N);

  // kernel with UVM
  uint32_t* input_uvm;
  uint32_t* output_uvm;
  uint32_t* output_block_uvm;
  cudaCheckError(cudaMallocManaged((void**)&input_uvm, N * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged((void**)&output_uvm, N * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged((void**)&output_block_uvm, h_num_blocks * sizeof(uint32_t)));
  int device_id = 0;
  cudaCheckError(cudaGetDevice(&device_id));
  cudaCheckError(cudaMemAdvise(input_uvm, N * sizeof(uint32_t), cudaMemAdviseSetPreferredLocation, device_id));
  cudaCheckError(cudaMemAdvise(input_uvm, N * sizeof(uint32_t), cudaMemAdviseSetReadMostly, device_id));
  cudaCheckError(cudaMemAdvise(output_uvm, N * sizeof(uint32_t), cudaMemAdviseSetPreferredLocation, device_id));
  cudaCheckError(cudaMemAdvise(output_block_uvm, h_num_blocks * sizeof(uint32_t), cudaMemAdviseSetPreferredLocation, device_id));
  cudaCheckError(cudaMemcpy(input_uvm, h_input, N * sizeof(uint32_t), cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemPrefetchAsync(input_uvm, N * sizeof(uint32_t), device_id));
  cudaCheckError(cudaMemPrefetchAsync(output_uvm, N * sizeof(uint32_t), device_id));
  cudaCheckError(cudaMemPrefetchAsync(output_block_uvm, h_num_blocks * sizeof(uint32_t), device_id));
  cudaCheckError(cudaDeviceSynchronize());
  cudaCheckError(cudaMemset(output_uvm, 0, N * sizeof(uint32_t)));
  cudaCheckError(cudaMemset(output_block_uvm, 0, h_num_blocks * sizeof(uint32_t)));
  h_base_value = 0;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventCreate(&start_kernel);
  cudaEventCreate(&stop_kernel);
  time = 0.0f, time_kernel = 0.0f;
  for (uint64_t i = 0; i < num_iterations; i++) {
    uint64_t h_current_size = std::min(N - i * max_elements_per_iteration, max_elements_per_iteration);

    cudaEventRecord(start);
    cudaCheckError(cudaMemcpyToSymbol(d_base_value, &h_base_value, sizeof(uint32_t)));
    cudaCheckError(cudaMemcpyToSymbol(d_current_size, &h_current_size, sizeof(uint32_t)));
    cudaCheckError(cudaMemcpyToSymbol(d_num_blocks, &h_num_blocks, sizeof(uint32_t)));

    cudaEventRecord(start_kernel);
    uint64_t h_num_iterations_per_block = ceil(log2((double)TPB));
    cudaCheckError(cudaMemcpyToSymbol(d_num_iterations_per_block, &h_num_iterations_per_block, sizeof(uint32_t)));
    size_t shared_mem_bytes = TPB * sizeof(uint32_t);
    cudaCheckError(cudaMemset(output_block_uvm, 0, h_num_blocks * sizeof(uint32_t)));
    cte_sum_per_block_before<<<h_num_blocks, TPB, shared_mem_bytes>>>(input_uvm + i * max_elements_per_iteration, output_uvm + i * max_elements_per_iteration, output_block_uvm);

    h_num_iterations_per_block = ceil(log2((double)h_num_blocks));
    cudaCheckError(cudaMemcpyToSymbol(d_num_iterations_per_block, &h_num_iterations_per_block, sizeof(uint32_t)));
    shared_mem_bytes = 2 * h_num_blocks * sizeof(uint32_t); 
    cte_sum_block_addition<<<1, TPB, shared_mem_bytes>>>(output_block_uvm); 

    cte_sum_per_block_after<<<h_num_blocks, TPB>>>(output_uvm + i * max_elements_per_iteration, output_block_uvm); 
    cudaEventRecord(stop_kernel);
    cudaEventSynchronize(stop_kernel);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
  
    float current_time = 0.0f;
    cudaEventElapsedTime(&current_time, start, stop);
    time += current_time;

    float current_kernel_time = 0.0f;
    cudaEventElapsedTime(&current_kernel_time, start_kernel, stop_kernel);
    time_kernel += current_kernel_time;

    h_base_value = output_uvm[i * max_elements_per_iteration + h_current_size - 1];
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaEventDestroy(start_kernel);
  cudaEventDestroy(stop_kernel);

  cout << "------------------------\n";
  cout << "Time with UVM: " << time << " ms\n";
  cout << "Kernel time with UVM: " << time_kernel << " ms\n";
  cout << output_uvm[N - 1] << "\n";
  cudaCheckError(cudaMemPrefetchAsync(output_uvm, N * sizeof(uint32_t), cudaCpuDeviceId));
  cudaCheckError(cudaDeviceSynchronize());
  check_result(h_output_cpu, output_uvm, N);

  delete[] h_input;
  delete[] h_output_cpu;
  delete[] h_output_gpu;
  cudaCheckError(cudaFree(output_block_uvm));
  cudaCheckError(cudaFree(output_uvm));
  cudaCheckError(cudaFree(input_uvm));

  return EXIT_SUCCESS;
}

