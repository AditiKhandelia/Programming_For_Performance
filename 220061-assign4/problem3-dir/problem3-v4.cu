#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda.h>
#include <fstream>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#define NSEC_SEC_MUL (1.0e9)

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
const unsigned long long MAX_RESULTS = 40000ULL;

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

struct HEScale {
    double kk;
    const double* a_ptr;
    __host__ double operator()(int idx) const {
        return kk * a_ptr[12 * idx + 11];
    }
};

struct SpanCompute {
    const double* b_ptr;
    __host__ uint64_t operator()(int idx) const {
        return static_cast<uint64_t>(floor((b_ptr[3 * idx + 1] - b_ptr[3 * idx]) / b_ptr[3 * idx + 2]));
    }
};

struct SpanRead {
    const uint64_t* s_ptr;
    __host__ uint64_t operator()(int idx) const {
        return s_ptr[idx];
    }
};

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

    thrust::host_vector<double> h_e_vec(10);
    HEScale he_transform{h_kk, a};
    thrust::transform(
        thrust::host,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(10),
        h_e_vec.begin(),
        he_transform);

    thrust::host_vector<uint64_t> h_s_vec(10);
    SpanCompute span_transform{b};
    thrust::transform(
        thrust::host,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(10),
        h_s_vec.begin(),
        span_transform);

    SpanRead span_read{h_s_vec.data()};
    uint64_t total_iterations = thrust::transform_reduce(
        thrust::host,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(10),
        span_read,
        1ULL,
        thrust::multiplies<uint64_t>());

    double h_e[10];
    uint64_t h_s[10];
    thrust::copy(h_e_vec.begin(), h_e_vec.end(), h_e);
    thrust::copy(h_s_vec.begin(), h_s_vec.end(), h_s);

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
        uint64_t iterations_this_launch = total_iterations;
        uint64_t BPG = (iterations_this_launch + TPB - 1) / TPB;
        unsigned long long zero = 0;
        cudaMemcpyToSymbol(d_result_count, &zero, sizeof(unsigned long long));

        gridloopsearch<<<BPG, TPB>>>(d_result, 0, iterations_this_launch);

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

    FILE* result_file = fopen("./problem3-dir/results-v4.txt", "w");
    if (result_file == NULL) {
        fprintf(stderr, "Error: could not open results-v4.txt for writing\n");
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

    double x1, x2, x3, x4, x5, x6, x7, x8, x9, x10;
    double q[10];

    // calculate value of r1, r2, ..., r10 based on idx
    uint64_t s1 = d_s[0];
    uint64_t s2 = d_s[1];
    uint64_t s3 = d_s[2];
    uint64_t s4 = d_s[3];
    uint64_t s5 = d_s[4];
    uint64_t s6 = d_s[5];
    uint64_t s7 = d_s[6];
    uint64_t s8 = d_s[7];
    uint64_t s9 = d_s[8];
    uint64_t s10 = d_s[9];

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

    x1 = dd[0] + r1 * dd[2];
    x2 = dd[3] + r2 * dd[5];
    x3 = dd[6] + r3 * dd[8];
    x4 = dd[9] + r4 * dd[11];
    x5 = dd[12] + r5 * dd[14];
    x6 = dd[15] + r6 * dd[17];
    x7 = dd[18] + r7 * dd[20];
    x8 = dd[21] + r8 * dd[23];
    x9 = dd[24] + r9 * dd[26];
    x10 = dd[27] + r10 * dd[29];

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
