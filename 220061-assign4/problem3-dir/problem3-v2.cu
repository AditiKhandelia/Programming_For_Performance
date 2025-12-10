#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda.h>
#include <fstream>

#define NSEC_SEC_MUL (1.0e9)
#define MAX_RESULTS 40000ULL
#define MAX_ITER_PER_LAUNCH (1ULL << 26)

// dd ~ dd
// coeff ~ c + d + ey
// d_kk ~ kk
// d_e ~ e
// d_s ~ s
__constant__ double dd[30];
__constant__ double coeff[10][12];
__constant__ double d_kk;
__constant__ double d_e[10];
__constant__ uint64_t d_s[10];
__device__ unsigned long long d_result_count = 0;
double* d_result;

__global__ void gridloopsearch(double* d_result, uint64_t launch_offset, uint64_t iterations_this_launch);
int compare_results(const void* lhs, const void* rhs);

int compare_results(const void* lhs, const void* rhs) {
    const double* a = static_cast<const double*>(lhs);
    const double* b = static_cast<const double*>(rhs);
    for (int i = 0; i < 10; ++i) {
        double diff = a[i] - b[i];
        if (diff < -1e-12) {
            return -1;
        }
        if (diff > 1e-12) {
            return 1;
        }
    }
    return 0;
}

int main() {
    int i, j;
    double a[120];
    double b[30];

    i = 0;
    FILE* fp = fopen("./problem3-dir/disp.txt", "r");
    if (fp == NULL) {
        printf("Error: could not open file disp\n");
        return 1;
    }

    while (!feof(fp)) {
        if (!fscanf(fp, "%lf", &a[i])) {
            printf("Error: fscanf failed while reading disp.txt\n");
            exit(EXIT_FAILURE);
        }
        i++;
    }
    fclose(fp);

    // read grid file
    j = 0;
    FILE* fpq = fopen("./problem3-dir/grid.txt", "r");
    if (fpq == NULL) {
        printf("Error: could not open file grid\n");
        return 1;
    }

    while (!feof(fpq)) {
        if (!fscanf(fpq, "%lf", &b[j])) {
            printf("Error: fscanf failed while reading grid.txt\n");
            exit(EXIT_FAILURE);
        }
        j++;
    }
    fclose(fpq);

    double h_kk = 0.3;
    double h_e[10];
    for (i = 0; i < 10; i++) {
        h_e[i] = h_kk * a[12 * i + 11];
    }
    uint64_t h_s[10];
    for (i = 0; i < 10; i++) {
        h_s[i] = floor((b[3 * i + 1] - b[3 * i]) / b[3 * i + 2]);
    }

    uint64_t total_iterations = 1;
    for (i = 0; i < 10; i++) {
        if (h_s[i] >= 0) {
            total_iterations *= h_s[i];
        }
    }

    unsigned long long h_result_count = 0;
    double* h_result = (double*)malloc(MAX_RESULTS * 10 * sizeof(double));
    if (h_result == NULL) {
        fprintf(stderr, "Error: host result allocation failed\n");
        exit(EXIT_FAILURE);
    }

    int TPB = 1024;

    cudaEvent_t start, stop, start_kernel, stop_kernel;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&stop_kernel);

    float time, time_kernel;
    time = 0.0f;
    time_kernel = 0.0f;

    cudaEventRecord(start);

    cudaMemcpyToSymbol(dd, b, 30 * sizeof(double));
    cudaMemcpyToSymbol(coeff, a, 10 * 12 * sizeof(double));
    cudaMemcpyToSymbol(d_kk, &h_kk, sizeof(double));
    cudaMemcpyToSymbol(d_e, h_e, 10 * sizeof(double));
    cudaMemcpyToSymbol(d_s, h_s, 10 * sizeof(uint64_t));

    if (total_iterations > 0) {
        cudaMalloc((void**)&d_result, MAX_RESULTS * 10 * sizeof(double));
        cudaMemset(d_result, 0, MAX_RESULTS * 10 * sizeof(double));
    } else {
        d_result = NULL;
    }

    cudaEventRecord(start_kernel);
    if (total_iterations > 0) {
        unsigned long long zero = 0;
        cudaMemcpyToSymbol(d_result_count, &zero, sizeof(unsigned long long));

        uint64_t remaining = total_iterations;
        uint64_t launch_offset = 0;

        // launch multiple kernels in chunks to handle very large grids
        while (remaining > 0) {
            uint64_t iterations_this_launch = remaining;
            if (iterations_this_launch > MAX_ITER_PER_LAUNCH) {
                iterations_this_launch = MAX_ITER_PER_LAUNCH;
            }
            uint64_t BPG = (iterations_this_launch + TPB - 1) / TPB;
            gridloopsearch<<<BPG, TPB>>>(d_result, launch_offset, iterations_this_launch);

            launch_offset += iterations_this_launch;
            remaining -= iterations_this_launch;
        }

        cudaDeviceSynchronize();
        cudaMemcpyFromSymbol(&h_result_count, d_result_count, sizeof(unsigned long long));
        if (h_result_count > MAX_RESULTS) {
            h_result_count = MAX_RESULTS;
        }

        if (h_result_count > 0) {
            cudaMemcpy(h_result, d_result, h_result_count * 10 * sizeof(double), cudaMemcpyDeviceToHost);
        }
    }
    cudaEventRecord(stop_kernel);
    cudaEventSynchronize(stop_kernel);

    if (h_result_count > 1) {
        qsort(h_result, h_result_count, 10 * sizeof(double), compare_results);
    }

    FILE* result_file = fopen("./problem3-dir/results-v2.txt", "w");
    if (result_file == NULL) {
        fprintf(stderr, "Error: could not open results-v2.txt for writing\n");
        exit(EXIT_FAILURE);
    }
    for (unsigned long long row = 0; row < h_result_count; ++row) {
        double* entry = h_result + row * 10;
        for (int col = 0; col < 10; ++col) {
            fprintf(result_file, "%lf", entry[col]);
            if (col < 9) {
                fputc('\t', result_file);
            }
        }
        fputc('\n', result_file);
    }
    fclose(result_file);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&time, start, stop);
    cudaEventElapsedTime(&time_kernel, start_kernel, stop_kernel);

    printf("Results:\n");
    printf("Total time (ms): %f\n", time);
    printf("Kernel time (ms): %f\n", time_kernel);
    printf("Total valid results: %llu\n", h_result_count);

    if (d_result != NULL) {
        cudaFree(d_result);
    }
    free(h_result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(stop_kernel);

    return EXIT_SUCCESS;
}


__global__ void gridloopsearch(double* d_result, uint64_t launch_offset, uint64_t iterations_this_launch) {

    uint64_t local_idx =
        (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (local_idx >= iterations_this_launch) {
        return;
    }
    uint64_t idx = launch_offset + local_idx;

    // shared memory tile to reduce repeated global/constant reads
    __shared__ uint64_t s_shared[10];
    __shared__ double dd_shared[30];

    if (threadIdx.x < 10) {
        s_shared[threadIdx.x] = d_s[threadIdx.x];
    }
    if (threadIdx.x < 30) {
        dd_shared[threadIdx.x] = dd[threadIdx.x];
    }
    __syncthreads();

    double x1, x2, x3, x4, x5, x6, x7, x8, x9, x10;
    double q[10];

    // calculate value of r1, r2, ..., r10 based on idx
    uint64_t s1 = s_shared[0];
    uint64_t s2 = s_shared[1];
    uint64_t s3 = s_shared[2];
    uint64_t s4 = s_shared[3];
    uint64_t s5 = s_shared[4];
    uint64_t s6 = s_shared[5];
    uint64_t s7 = s_shared[6];
    uint64_t s8 = s_shared[7];
    uint64_t s9 = s_shared[8];
    uint64_t s10 = s_shared[9];

    uint64_t r10 = idx % s10;
    uint64_t r9 = (idx / s10) % s9;
    uint64_t r8 = (idx / (s10 * s9)) % s8;
    uint64_t r7 = (idx / (s10 * s9 * s8)) % s7;
    uint64_t r6 = (idx / (s10 * s9 * s8 * s7)) % s6;
    uint64_t r5 = (idx / (s10 * s9 * s8 * s7 * s6)) % s5;
    uint64_t r4 = (idx / (s10 * s9 * s8 * s7 * s6 * s5)) % s4;
    uint64_t r3 = (idx / (s10 * s9 * s8 * s7 * s6 * s5 * s4)) % s3;
    uint64_t r2 = (idx / (s10 * s9 * s8 * s7 * s6 * s5 * s4 * s3)) % s2;
    uint64_t r1 = (idx / (s10 * s9 * s8 * s7 * s6 * s5 * s4 * s3 * s2)) % s1;

    x1 = dd_shared[0] + r1 * dd_shared[2];
    x2 = dd_shared[3] + r2 * dd_shared[5];
    x3 = dd_shared[6] + r3 * dd_shared[8];
    x4 = dd_shared[9] + r4 * dd_shared[11];
    x5 = dd_shared[12] + r5 * dd_shared[14];
    x6 = dd_shared[15] + r6 * dd_shared[17];
    x7 = dd_shared[18] + r7 * dd_shared[20];
    x8 = dd_shared[21] + r8 * dd_shared[23];
    x9 = dd_shared[24] + r9 * dd_shared[26];
    x10 = dd_shared[27] + r10 * dd_shared[29];

    for (int i = 0; i < 10; i++) {
        q[i] = fabs(coeff[i][0] * x1 + coeff[i][1] * x2 + coeff[i][2] * x3 +
                    coeff[i][3] * x4 + coeff[i][4] * x5 + coeff[i][5] * x6 +
                    coeff[i][6] * x7 + coeff[i][7] * x8 + coeff[i][8] * x9 +
                    coeff[i][9] * x10 - coeff[i][10]);
    }

    if (q[0] <= d_e[0] && q[1] <= d_e[1] && q[2] <= d_e[2] && q[3] <= d_e[3] &&
        q[4] <= d_e[4] && q[5] <= d_e[5] && q[6] <= d_e[6] && q[7] <= d_e[7] &&
        q[8] <= d_e[8] && q[9] <= d_e[9]) {

        unsigned long long pos = atomicAdd(&d_result_count, 1ULL);
        if (pos < MAX_RESULTS) {
            d_result[pos * 10 + 0] = x1;
            d_result[pos * 10 + 1] = x2;
            d_result[pos * 10 + 2] = x3;
            d_result[pos * 10 + 3] = x4;
            d_result[pos * 10 + 4] = x5;
            d_result[pos * 10 + 5] = x6;
            d_result[pos * 10 + 6] = x7;
            d_result[pos * 10 + 7] = x8;
            d_result[pos * 10 + 8] = x9;
            d_result[pos * 10 + 9] = x10;
        }
    }
}
