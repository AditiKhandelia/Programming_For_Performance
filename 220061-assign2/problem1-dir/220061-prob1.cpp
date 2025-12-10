#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <papi.h>
#include <chrono>
#include <immintrin.h>
#include <atomic>

using std::cerr;
using std::cout;
using std::endl;
using std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t;

using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::duration_cast;
using std::chrono::microseconds;
using std::chrono::milliseconds;

#define INP_H (1 << 7)
#define INP_W (1 << 7)
#define INP_D (1 << 7)
#define FIL_H (3)
#define FIL_W (3)
#define FIL_D (3)

#define NUM_RUNS (10)

uint64_t BLOCK_H;
uint64_t BLOCK_W;
uint64_t BLOCK_D;

static inline bool cpu_supports_clflushopt()
{
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_cpu_supports("clflushopt");
#else
  return false;
#endif
}
void clflush_range(void* addr, size_t len, bool use_opt)
{
  const size_t CL = 64;
  char* p = (char*)addr;
  if (use_opt)
  {
    for (size_t i = 0; i < len; i += CL) _mm_clflushopt(p + i);
    _mm_sfence();
  }
  else
  {
    for (size_t i = 0; i < len; i += CL) _mm_clflush(p + i);
    _mm_mfence();
  }
}

/** Cross-correlation without padding */
void cc_3d_no_padding(const uint64_t* input, const uint64_t (*kernel)[FIL_W][FIL_D], uint64_t* result, const uint64_t outputHeight, const uint64_t outputWidth, const uint64_t outputDepth) 
{
  for (uint64_t i = 0; i < outputHeight; i++) 
  {
    for (uint64_t j = 0; j < outputWidth; j++) 
    {
      for (uint64_t k = 0; k < outputDepth; k++) 
      {
        uint64_t sum = 0;
        for (uint64_t ki = 0; ki < FIL_H; ki++) 
        {
          for (uint64_t kj = 0; kj < FIL_W; kj++) 
          {
            for (uint64_t kk = 0; kk < FIL_D; kk++) 
            {
              sum += input[(i + ki) * INP_W * INP_D + (j + kj) * INP_D + (k + kk)] * kernel[ki][kj][kk];
            }
          }
        }
        result[i * outputWidth * outputDepth + j * outputDepth + k] = sum;
      }
    }
  }
}

void cc_3d_without_padding_blocked(const uint64_t* input, const uint64_t (*kernel)[FIL_W][FIL_D], uint64_t* result, const uint64_t outputHeight, const uint64_t outputWidth, const uint64_t outputDepth,
                                  const uint64_t blockHeight, const uint64_t blockWidth, const uint64_t blockDepth) 
{
  for (uint64_t i = 0; i < outputHeight; i += blockHeight) 
  {
    for (uint64_t j = 0; j < outputWidth; j += blockWidth) 
    {
      for (uint64_t k = 0; k < outputDepth; k += blockDepth) 
      {
        for (uint64_t bi = 0; bi < blockHeight && (i + bi) < outputHeight; ++bi) 
        {
          for (uint64_t bj = 0; bj < blockWidth && (j + bj) < outputWidth; ++bj) 
          {
            for (uint64_t bk = 0; bk < blockDepth && (k + bk) < outputDepth; ++bk) 
            {
              uint64_t sum = 0;
              for (uint64_t ki = 0; ki < FIL_H; ki++) 
              {
                for (uint64_t kj = 0; kj < FIL_W; kj++) 
                {
                  for (uint64_t kk = 0; kk < FIL_D; kk++) 
                  {
                    sum += input[(i + bi + ki) * INP_W * INP_D + (j + bj + kj) * INP_D + (k + bk + kk)] * kernel[ki][kj][kk];
                  }
                }
              }
              result[(i + bi) * outputWidth * outputDepth + (j + bj) * outputDepth + (k + bk)] = sum;
            }
          }
        }
      }
    }
  }
}

int main() 
{

  if (PAPI_library_init(PAPI_VER_CURRENT) != PAPI_VER_CURRENT) 
  {
    cerr << "PAPI library initialization error!" << endl;
    return EXIT_FAILURE;
  }

  bool use_clflushopt = cpu_supports_clflushopt();

  uint64_t* input = new uint64_t[INP_H * INP_W * INP_D];
  std::fill_n(input, INP_H * INP_W * INP_D, 1);

  uint64_t filter[FIL_H][FIL_W][FIL_D] = {{{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                          {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                          {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}}};

  uint64_t outputHeight = INP_H - FIL_H + 1;
  uint64_t outputWidth = INP_W - FIL_W + 1;
  uint64_t outputDepth = INP_D - FIL_D + 1;

  auto* result = new uint64_t[outputHeight * outputWidth * outputDepth]{0};
  uint64_t* resultBlocked;
  posix_memalign((void**)&resultBlocked, 64, outputHeight * outputWidth * outputDepth * sizeof(uint64_t));

  int events[3] = {PAPI_TOT_CYC, PAPI_L1_DCM, PAPI_L2_DCM};
  long long values[3] = {0};
  int event_set = PAPI_NULL;
  
  PAPI_create_eventset(&event_set);
  PAPI_add_events(event_set, events, 3);

  uint64_t total_time = 0;
  for (uint16_t i = 0; i < NUM_RUNS; i++)
  {
    if (i == 0)
    {
      clflush_range(input, INP_H * INP_W * INP_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(filter, FIL_H * FIL_W * FIL_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(result, outputHeight * outputWidth * outputDepth * sizeof(uint64_t), use_clflushopt);

      PAPI_start(event_set);
      HRTimer start = HR::now();
      cc_3d_no_padding(input, filter, result, outputHeight, outputWidth, outputDepth);
      HRTimer end = HR::now();
      PAPI_stop(event_set, values);

      total_time += duration_cast<milliseconds>(end - start).count();
    }
    else 
    {
      clflush_range(input, INP_H * INP_W * INP_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(filter, FIL_H * FIL_W * FIL_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(result, outputHeight * outputWidth * outputDepth * sizeof(uint64_t), use_clflushopt);

      HRTimer start = HR::now();
      cc_3d_no_padding(input, filter, result, outputHeight, outputWidth, outputDepth);
      HRTimer end = HR::now();

      total_time += duration_cast<milliseconds>(end - start).count();
    }
  }

  cout << "PAPI event counts:\n";
  cout << "PAPI_TOT_CYC: " << values[0] << "\n";
  cout << "PAPI_L1_DCM: " << values[1] << "\n";
  cout << "PAPI_L2_DCM: " << values[2] << "\n";
  cout << "Time taken: " << total_time / NUM_RUNS << " milliseconds\n";
  cout << endl;

  // --------------------
  // BLOCKED
  // -------------------- 

  uint64_t bestBlockHeight;
  uint64_t bestBlockWidth;
  uint64_t bestBlockDepth ;
  uint64_t bestTime = UINT64_MAX;

  // auto-tuning
  for(uint64_t i = 2; i <= (1 << 6); i = i*2)
  {
    for (uint64_t j = 2; j <= (1 << 6); j = j*2)
    {
      for (uint64_t k = 2; k <= (1 << 6); k = k*2)
      {

        uint64_t total_time = 0;
        for (uint16_t l = 0; l < NUM_RUNS; l++)
        {
          clflush_range(input, INP_H * INP_W * INP_D * sizeof(uint64_t), use_clflushopt);
          clflush_range(filter, FIL_H * FIL_W * FIL_D * sizeof(uint64_t), use_clflushopt);
          clflush_range(resultBlocked, outputHeight * outputWidth * outputDepth * sizeof(uint64_t), use_clflushopt);

          HRTimer start = HR::now();
          cc_3d_without_padding_blocked(input, filter, resultBlocked, outputHeight, outputWidth, outputDepth, i, j, k);
          HRTimer end = HR::now();

          total_time += duration_cast<milliseconds>(end - start).count();
        }
        total_time = total_time / NUM_RUNS;

        cout << "Block size (H x W x D): " << i << " x " << j << " x " << k << " | Time: " << total_time << " milliseconds\n";

        if(total_time < bestTime)
        {
          bestTime = total_time;
          bestBlockHeight = i;
          bestBlockWidth = j;
          bestBlockDepth = k;
        }
      }
    }
  }

  cout << "Best block size (H x W x D): " << bestBlockHeight << " x " << bestBlockWidth << " x " << bestBlockDepth << "\n";
  cout << "Best time: " << bestTime << " milliseconds\n";
  cout<<endl;

  BLOCK_H = bestBlockHeight;
  BLOCK_W = bestBlockWidth;
  BLOCK_D = bestBlockDepth;

  total_time = 0;
  for(uint16_t i = 0; i < NUM_RUNS; i++)
  {
    if (i == 0)
    {
      clflush_range(input, INP_H * INP_W * INP_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(filter, FIL_H * FIL_W * FIL_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(resultBlocked, outputHeight * outputWidth * outputDepth * sizeof(uint64_t), use_clflushopt);

      PAPI_start(event_set);
      HRTimer start = HR::now();
      cc_3d_without_padding_blocked(input, filter, resultBlocked, outputHeight, outputWidth, outputDepth, BLOCK_H, BLOCK_W, BLOCK_D);
      HRTimer end = HR::now();
      PAPI_stop(event_set, values);

      total_time += duration_cast<milliseconds>(end - start).count();
    }
    else
    {
      clflush_range(input, INP_H * INP_W * INP_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(filter, FIL_H * FIL_W * FIL_D * sizeof(uint64_t), use_clflushopt);
      clflush_range(resultBlocked, outputHeight * outputWidth * outputDepth * sizeof(uint64_t), use_clflushopt);

      HRTimer start = HR::now();
      cc_3d_without_padding_blocked(input, filter, resultBlocked, outputHeight, outputWidth, outputDepth, BLOCK_H, BLOCK_W, BLOCK_D);
      HRTimer end = HR::now();

      total_time += duration_cast<milliseconds>(end - start).count();
    }
  }

  cout << "PAPI event counts (blocked):\n";
  cout << "PAPI_TOT_CYC: " << values[0] << "\n";
  cout << "PAPI_L1_DCM: " << values[1] << "\n";
  cout << "PAPI_L2_DCM: " << values[2] << "\n";
  cout << "Time taken: " << total_time / NUM_RUNS << " milliseconds\n";

  for (uint64_t i = 0; i < outputHeight; i++) 
  {
    for (uint64_t j = 0; j < outputWidth; j++) 
    {
      for (uint64_t k = 0; k < outputDepth; k++) 
      {
        assert(result[i * outputWidth * outputDepth + j * outputDepth + k] == resultBlocked[i * outputWidth * outputDepth + j * outputDepth + k]);
      }
    }
  }

  delete[] result;
  free(resultBlocked);
  delete[] input;

  return EXIT_SUCCESS;
}
