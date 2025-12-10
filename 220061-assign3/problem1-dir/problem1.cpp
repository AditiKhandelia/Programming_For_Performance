#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits.h>
#include <omp.h>
#include <cassert>

using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint64_t TIMESTEPS = 100;

const double W_OWN = (1.0 / 7.0);
const double W_NEIGHBORS = (1.0 / 7.0);

const uint64_t NX = 258; // 64 interior points + 2 boundary points
const uint64_t NY = 258;
const uint64_t NZ = 258;
const uint64_t TOTAL_SIZE = NX * NY * NZ;

const static double EPSILON = 1e-5;

void stencil_3d_7pt(const double* curr, double* next) {
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      for (int k = 1; k < NZ - 1; ++k) {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_openmp(const double* __restrict__ curr, double* __restrict__ next) {
  #pragma omp parallel for schedule(static) 
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 1; j < NY - 1; ++j) {
      for (int k = 1; k < NZ - 1; ++k) {
        double neighbors_sum = 0.0;

        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] = W_OWN * curr[i * NY * NZ + j * NZ + k] + W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_openmp_collapse_blocking(const double* __restrict__ curr, double* __restrict__ next) {
  constexpr int TILE_I = 32;
  int muli = NY * NZ;
  #pragma omp parallel for collapse(3) schedule(static, TILE_I * (NY - 2)) 
  for (int i = 1; i < NX - 1; ++i) {
    int base = (i * muli);
    for (int j = 1; j < NY - 1; ++j) {
      base += (j * NZ);
      for (int k = 1; k < NZ - 1; ++k) {  
        base += k;
        double neighbors_sum = 0.0;

        neighbors_sum += curr[(base + NY * NZ)];
        neighbors_sum += curr[(base - NY * NZ)];
        neighbors_sum += curr[(base + NZ)];
        neighbors_sum += curr[(base - NZ)];
        neighbors_sum += curr[(base + 1)];
        neighbors_sum += curr[(base - 1)];

        next[base] = W_OWN * (curr[base] + neighbors_sum);

        base -= k;
      }
      base -= (j*NZ);
    }
  }
}

void stencil_3d_7pt_openmp_simd(const double* __restrict__ curr, double* __restrict__ next) {
  int muli = NY * NZ;
  #pragma omp parallel for schedule(static) collapse(2)
  for (int i = 1; i < NX - 1; ++i) {
    int base = (i * muli);
    for (int j = 1; j < NY - 1; ++j) {
      base += (j * NZ);
      #pragma omp simd aligned(curr, next : 64)
      for (int k = 1; k < NZ - 1; ++k) {
        base += k;

        double neighbors_sum = 0.0;

        neighbors_sum += curr[(base + muli)];
        neighbors_sum += curr[(base - muli)];
        neighbors_sum += curr[(base + NZ)];
        neighbors_sum += curr[(base - NZ)];
        neighbors_sum += curr[(base + 1)];
        neighbors_sum += curr[(base - 1)];

        next[base] = W_OWN * (curr[base] + neighbors_sum);

        base -= k;

      }
      base -= (j * NZ);
    }
  }
}


int main() {
  auto* grid1 = new double[TOTAL_SIZE];
  std::fill_n(grid1, TOTAL_SIZE, 0.0);
  grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  auto* grid2 = new double[TOTAL_SIZE];
  std::fill_n(grid2, TOTAL_SIZE, 0.0);
  grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  double* current_grid = grid1;
  double* next_grid = grid2;

  auto start = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  auto end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();
  cout << "Scalar kernel time: " << duration << " ms" << endl;

  double final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  double total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum += current_grid[i];
  }
  cout << "Total sum : " << total_sum << "\n";

  // --- OpenMP ---
  auto* grid1_omp = new double[TOTAL_SIZE];
  std::fill_n(grid1_omp, TOTAL_SIZE, 0.0);
  grid1_omp[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  auto* grid2_omp = new double[TOTAL_SIZE];
  std::fill_n(grid2_omp, TOTAL_SIZE, 0.0);
  grid2_omp[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  double* current_grid_omp = grid1_omp;;
  double* next_grid_omp = grid2_omp;

  auto start_omp = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_openmp(current_grid_omp, next_grid_omp);
    std::swap(current_grid_omp, next_grid_omp);
  }
  auto end_omp = HR::now();
  auto duration_omp = duration_cast<milliseconds>(end_omp - start_omp).count();
  cout << "OpenMP kernel time: " << duration_omp << " ms" << endl;

  double final_omp = current_grid_omp[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center (OpenMP): " << final_omp << "\n";
  double total_sum_omp = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum_omp += current_grid_omp[i];
  }
  cout << "Total sum (OpenMP): " << total_sum_omp << "\n";

  assert(fabs(final - final_omp) < EPSILON);
  assert(fabs(total_sum - total_sum_omp) < EPSILON);

  // --- Avoid index recomputation ---
  auto* grid1_openmp2 = (double*)aligned_alloc(64, TOTAL_SIZE*sizeof(double));
  std::fill_n(grid1_openmp2, TOTAL_SIZE, 0.0);
  grid1_openmp2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  auto* grid2_openmp2 = (double*)aligned_alloc(64, TOTAL_SIZE*sizeof(double));
  std::fill_n(grid2_openmp2, TOTAL_SIZE, 0.0);
  grid2_openmp2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  double* current_grid_openmp2 = grid1_openmp2;
  double* next_grid_openmp2 = grid2_openmp2;

  auto start_openmp2 = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_openmp_collapse_blocking(current_grid_openmp2, next_grid_openmp2);
    std::swap(current_grid_openmp2, next_grid_openmp2);
  }
  auto end_openmp2 = HR::now();
  auto duration_openmp2 = duration_cast<milliseconds>(end_openmp2 - start_openmp2).count();
  cout << "OpenMP with Block Distribution and Collapsing kernel time: " << duration_openmp2 << " ms" << endl;

  double final_openmp2 = current_grid_openmp2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center (OpenMP with Block Distribution and Collapsing): " << final_openmp2 << "\n";
  double total_sum_openmp2 = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum_openmp2 += current_grid_openmp2[i];
  }
  cout << "Total sum (OpenMP with Block Distribution and Collapsing): " << total_sum_openmp2 << "\n";

  assert(fabs(final - final_openmp2) < EPSILON);
  assert(fabs(total_sum - total_sum_openmp2) < EPSILON);

  // --- SIMD ---
  auto* grid1_simd = (double*)aligned_alloc(64, TOTAL_SIZE*sizeof(double));
  std::fill_n(grid1_simd, TOTAL_SIZE, 0.0);
  grid1_simd[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  auto* grid2_simd = (double*)aligned_alloc(64, TOTAL_SIZE*sizeof(double));
  std::fill_n(grid2_simd, TOTAL_SIZE, 0.0);
  grid2_simd[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

  double* current_grid_simd = grid1_simd;
  double* next_grid_simd = grid2_simd;

  auto start_simd = HR::now();
  for (int t = 0; t < TIMESTEPS; t++) {
    stencil_3d_7pt_openmp_simd(current_grid_simd, next_grid_simd);
    std::swap(current_grid_simd, next_grid_simd);
  }
  auto end_simd = HR::now();
  auto duration_simd = duration_cast<milliseconds>(end_simd - start_simd).count();
  cout << "SIMD kernel time: " << duration_simd << " ms" << endl;

  double final_simd = current_grid_simd[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center (SIMD): " << final_simd << "\n";
  double total_sum_simd = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++) {
    total_sum_simd += current_grid_simd[i];
  }
  cout << "Total sum (SIMD): " << total_sum_simd << "\n";

  assert(fabs(final - final_simd) < EPSILON);
  assert(fabs(total_sum - total_sum_simd) < EPSILON);

  delete[] grid1;
  delete[] grid2;

  delete[] grid1_omp;
  delete[] grid2_omp;

  free (grid1_openmp2);
  free (grid2_openmp2);

  free (grid1_simd);
  free (grid2_simd);

  return EXIT_SUCCESS;
}
