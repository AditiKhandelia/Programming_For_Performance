#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <limits.h>
#include <x86intrin.h>
#include <cassert>
#include <mm_malloc.h> 
#include <fstream>
#include <string>

using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

uint32_t NX = 128;
uint32_t NY = 128;
uint32_t NZ = 128;
uint64_t TOTAL_SIZE = (NX * NY * NZ);

uint32_t N_ITERATIONS = 100;
const uint64_t INITIAL_VAL = 1000000;

void scalar_3d_gradient(const uint64_t* A, uint64_t* B) {
  const uint64_t stride_i = (NY * NZ);
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 0; j < NY; ++j) {
      for (int k = 0; k < NZ; ++k) {
        uint64_t base_idx = (i * NY * NZ) + j * NZ + k;
        // A[i+1, j, k]
        int A_right = A[base_idx + stride_i];
        // A[i-1, j, k]
        int A_left = A[base_idx - stride_i];
        B[base_idx] = A_right - A_left;
      }
    }
  }
}

void sse4_3d_gradient(const uint64_t* __restrict__ A, uint64_t* __restrict__ B) {
  const uint64_t stride_i = (NY * NZ);
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 0; j < NY; ++j) {
      for (int k = 0; k + 1 < NZ; k += 2) {
        uint64_t base_idx = (i * NY * NZ) + j * NZ + k;
        // A[i+1, j, k]
        __m128i A_right = _mm_load_si128((__m128i*)&A[base_idx + stride_i]);
        // A[i-1, j, k]
        __m128i A_left = _mm_load_si128((__m128i*)&A[base_idx - stride_i]);
        __m128i result = _mm_sub_epi64(A_right, A_left);
        _mm_store_si128((__m128i*)&B[base_idx], result);
      }
      
    }
  }
}

void avx2_3d_gradient(const uint64_t* __restrict__ A, uint64_t* __restrict__ B) {
  const uint64_t stride_i = (NY * NZ);
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 0; j < NY; ++j) {
      for (int k = 0; k < NZ; k += 4) {
        uint64_t base_idx = (i * NY * NZ) + j * NZ + k;
        // A[i+1, j, k]
        __m256i A_right = _mm256_load_si256((__m256i*)&A[base_idx + stride_i]);
        // A[i-1, j, k]
        __m256i A_left = _mm256_load_si256((__m256i*)&A[base_idx - stride_i]);
        __m256i result = _mm256_sub_epi64(A_right, A_left);
        _mm256_store_si256((__m256i*)&B[base_idx], result);
      }
    }
  }
}

long compute_checksum(const uint64_t* grid) {
  uint64_t sum = 0;
  for (int i = 1; i < (NX - 1); i++) {
    for (int j = 0; j < NY; j++) {
      for (int k = 0; k < NZ; k++) {
        sum += grid[i * NY * NZ + j * NZ + k];
      }
    }
  }
  return sum;
}

int main(int argc, char** argv) {
  if (argc == 5) {
    NX = static_cast<uint32_t>(std::atoi(argv[1]));
    NY = static_cast<uint32_t>(std::atoi(argv[2]));
    NZ = static_cast<uint32_t>(std::atoi(argv[3]));
    N_ITERATIONS = static_cast<uint32_t>(std::atoi(argv[4]));
    TOTAL_SIZE = (NX * NY * NZ);
  }   

  auto* i_grid = new uint64_t[TOTAL_SIZE];
   for (int i = 0; i < NX; i++) {
    for (int j = 0; j < NY; j++) {
      for (int k = 0; k < NZ; k++) {
        i_grid[i*NY*NZ+j*NZ+k] = (INITIAL_VAL + i +
                                  2 * j + 3 * k);
      }
    }
  }

  auto* o_grid1 = new uint64_t[TOTAL_SIZE];
  std::fill_n(o_grid1, TOTAL_SIZE, 0);

  auto start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    scalar_3d_gradient(i_grid, o_grid1);
  }
  auto end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();
  cout << "Scalar kernel time (ms): " << duration << "\n";

  uint64_t* i_grid2 = reinterpret_cast<uint64_t*>(_mm_malloc(TOTAL_SIZE * sizeof(uint64_t), 16));
  if (i_grid2 == nullptr) {
    perror("aligned allocation failed");
    return EXIT_FAILURE;
  }
  std::copy_n(i_grid, TOTAL_SIZE, i_grid2);
  uint64_t* o_grid2 = reinterpret_cast<uint64_t*>(_mm_malloc(TOTAL_SIZE * sizeof(uint64_t), 16));
  if (o_grid2 == nullptr) {
    perror("aligned allocation failed");
    return EXIT_FAILURE;
  }
  std::fill_n(o_grid2, TOTAL_SIZE, 0);
  start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    sse4_3d_gradient(i_grid2, o_grid2);
  }
  end = HR::now();
  auto duration_sse4 = duration_cast<milliseconds>(end - start).count();
  cout << "SSE4 kernel time (ms): " << duration_sse4 << "\n";

  uint64_t* i_grid3 = reinterpret_cast<uint64_t*>(_mm_malloc(TOTAL_SIZE * sizeof(uint64_t), 32));
  if (i_grid3 == nullptr) {
    perror("aligned allocation failed");
    return EXIT_FAILURE;
  }
  std::copy_n(i_grid, TOTAL_SIZE, i_grid3);
  uint64_t* o_grid3 = reinterpret_cast<uint64_t*>(_mm_malloc(TOTAL_SIZE * sizeof(uint64_t), 32));
  if (o_grid3 == nullptr) {
    perror("aligned allocation failed");
    return EXIT_FAILURE;
  }
  std::fill_n(o_grid3, TOTAL_SIZE, 0);
  start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    avx2_3d_gradient(i_grid3, o_grid3);
  }
  end = HR::now();
  auto duration_avx2 = duration_cast<milliseconds>(end - start).count();
  cout << "AVX2 kernel time (ms): " << duration_avx2 << "\n";

  // Compare checksum with vector versions
  uint64_t scalar_checksum = compute_checksum(o_grid1);
  cout << "Scalar Checksum: " << scalar_checksum << "\n";
  uint64_t sse4_checksum = compute_checksum(o_grid2);
  cout << "SSE4 Checksum: " << sse4_checksum << "\n";
  uint64_t avx2_checksum = compute_checksum(o_grid3);
  cout << "AVX2 Checksum: " << avx2_checksum << "\n";

  // Assert the checksum for vectors variants
  assert(scalar_checksum == sse4_checksum);
  assert(scalar_checksum == avx2_checksum);

  delete[] i_grid;
  delete[] o_grid1;
  _mm_free(i_grid2);
  _mm_free(o_grid2);
  _mm_free(i_grid3);
  _mm_free(o_grid3);

  std::string filename = "problem3_timings_" + std::to_string(NX) + "x" + std::to_string(NY) + "x" + std::to_string(NZ) + "_" + std::to_string(N_ITERATIONS) + "_iterations.csv";
  std::ofstream outfile;
  bool file_exists = std::ifstream(filename).good();
  outfile.open(filename, std::ios_base::app);
  if (!file_exists) {
    outfile << "Scalar_Time_ms,SSE4_Time_ms,AVX2_Time_ms\n";
  }
  outfile << duration << "," << duration_sse4 << "," << duration_avx2 << "\n";
  outfile.close();

  return EXIT_SUCCESS;
}
