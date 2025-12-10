#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>
#include <mm_malloc.h> 

#define NSEC_SEC_MUL (1.0e9)

void gridloopsearch(
    double dd1, double dd2, double dd3, double dd4, double dd5, double dd6, double dd7, double dd8,
    double dd9, double dd10, double dd11, double dd12, double dd13, double dd14, double dd15,
    double dd16, double dd17, double dd18, double dd19, double dd20, double dd21, double dd22,
    double dd23, double dd24, double dd25, double dd26, double dd27, double dd28, double dd29,
    double dd30, double c11, double c12, double c13, double c14, double c15, double c16, double c17,
    double c18, double c19, double c110, double d1, double ey1, double c21, double c22, double c23,
    double c24, double c25, double c26, double c27, double c28, double c29, double c210, double d2,
    double ey2, double c31, double c32, double c33, double c34, double c35, double c36, double c37,
    double c38, double c39, double c310, double d3, double ey3, double c41, double c42, double c43,
    double c44, double c45, double c46, double c47, double c48, double c49, double c410, double d4,
    double ey4, double c51, double c52, double c53, double c54, double c55, double c56, double c57,
    double c58, double c59, double c510, double d5, double ey5, double c61, double c62, double c63,
    double c64, double c65, double c66, double c67, double c68, double c69, double c610, double d6,
    double ey6, double c71, double c72, double c73, double c74, double c75, double c76, double c77,
    double c78, double c79, double c710, double d7, double ey7, double c81, double c82, double c83,
    double c84, double c85, double c86, double c87, double c88, double c89, double c810, double d8,
    double ey8, double c91, double c92, double c93, double c94, double c95, double c96, double c97,
    double c98, double c99, double c910, double d9, double ey9, double c101, double c102,
    double c103, double c104, double c105, double c106, double c107, double c108, double c109,
    double c1010, double d10, double ey10, double kk);

struct timespec begin_grid, end_main;

// to store values of disp.txt
double a[120];

// to store values of grid.txt
double b[30];

int main() {
  int i, j;

  i = 0;
  FILE* fp = fopen("./disp.txt", "r");
  if (fp == NULL) {
    printf("Error: could not open file\n");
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
  FILE* fpq = fopen("./grid.txt", "r");
  if (fpq == NULL) {
    printf("Error: could not open file\n");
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

  // grid value initialize
  // initialize value of kk;
  double kk = 0.3;

  clock_gettime(CLOCK_MONOTONIC_RAW, &begin_grid);
  gridloopsearch(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                 b[13], b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24],
                 b[25], b[26], b[27], b[28], b[29], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                 a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19],
                 a[20], a[21], a[22], a[23], a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31],
                 a[32], a[33], a[34], a[35], a[36], a[37], a[38], a[39], a[40], a[41], a[42], a[43],
                 a[44], a[45], a[46], a[47], a[48], a[49], a[50], a[51], a[52], a[53], a[54], a[55],
                 a[56], a[57], a[58], a[59], a[60], a[61], a[62], a[63], a[64], a[65], a[66], a[67],
                 a[68], a[69], a[70], a[71], a[72], a[73], a[74], a[75], a[76], a[77], a[78], a[79],
                 a[80], a[81], a[82], a[83], a[84], a[85], a[86], a[87], a[88], a[89], a[90], a[91],
                 a[92], a[93], a[94], a[95], a[96], a[97], a[98], a[99], a[100], a[101], a[102],
                 a[103], a[104], a[105], a[106], a[107], a[108], a[109], a[110], a[111], a[112],
                 a[113], a[114], a[115], a[116], a[117], a[118], a[119], kk);
  clock_gettime(CLOCK_MONOTONIC_RAW, &end_main);
  printf("Total time = %f seconds\n", (end_main.tv_nsec - begin_grid.tv_nsec) / NSEC_SEC_MUL +
                                          (end_main.tv_sec - begin_grid.tv_sec));

  return EXIT_SUCCESS;
}

// grid search function with loop variables

void gridloopsearch(
    double dd1, double dd2, double dd3, double dd4, double dd5, double dd6, double dd7, double dd8,
    double dd9, double dd10, double dd11, double dd12, double dd13, double dd14, double dd15,
    double dd16, double dd17, double dd18, double dd19, double dd20, double dd21, double dd22,
    double dd23, double dd24, double dd25, double dd26, double dd27, double dd28, double dd29,
    double dd30, double c11, double c12, double c13, double c14, double c15, double c16, double c17,
    double c18, double c19, double c110, double d1, double ey1, double c21, double c22, double c23,
    double c24, double c25, double c26, double c27, double c28, double c29, double c210, double d2,
    double ey2, double c31, double c32, double c33, double c34, double c35, double c36, double c37,
    double c38, double c39, double c310, double d3, double ey3, double c41, double c42, double c43,
    double c44, double c45, double c46, double c47, double c48, double c49, double c410, double d4,
    double ey4, double c51, double c52, double c53, double c54, double c55, double c56, double c57,
    double c58, double c59, double c510, double d5, double ey5, double c61, double c62, double c63,
    double c64, double c65, double c66, double c67, double c68, double c69, double c610, double d6,
    double ey6, double c71, double c72, double c73, double c74, double c75, double c76, double c77,
    double c78, double c79, double c710, double d7, double ey7, double c81, double c82, double c83,
    double c84, double c85, double c86, double c87, double c88, double c89, double c810, double d8,
    double ey8, double c91, double c92, double c93, double c94, double c95, double c96, double c97,
    double c98, double c99, double c910, double d9, double ey9, double c101, double c102,
    double c103, double c104, double c105, double c106, double c107, double c108, double c109,
    double c1010, double d10, double ey10, double kk) {
  // results values
  double x1, x2, x3, x4, x5, x6, x7, x8, x9, x10;

  // constraint values
  double q1, q2, q3, q4, q5, q6, q7, q8, q9, q10;
  double abs_q1, abs_q2, abs_q3, abs_q4, abs_q5, abs_q6, abs_q7, abs_q8, abs_q9, abs_q10;
  
  __m128d x10_vec, abs_q1_vec, abs_q2_vec, abs_q3_vec, abs_q4_vec, abs_q5_vec, abs_q6_vec,
      abs_q7_vec, abs_q8_vec, abs_q9_vec, abs_q10_vec;

  // results points
  long pnts = 0;

  // re-calculated limits
  double e1, e2, e3, e4, e5, e6, e7, e8, e9, e10;

  // opening the "results-v0.txt" for writing he results in append mode
  FILE* fptr = fopen("./results-v7.txt", "w");
  if (fptr == NULL) {
    printf("Error in creating file !");
    exit(1);
  }

  // initialization of re calculated limits, xi's.
  e1 = kk * ey1;
  e2 = kk * ey2;
  e3 = kk * ey3;
  e4 = kk * ey4;
  e5 = kk * ey5;
  e6 = kk * ey6;
  e7 = kk * ey7;
  e8 = kk * ey8;
  e9 = kk * ey9;
  e10 = kk * ey10;

  x1 = dd1;
  x2 = dd4;
  x3 = dd7;
  x4 = dd10;
  x5 = dd13;
  x6 = dd16;
  x7 = dd19;
  x8 = dd22;
  x9 = dd25;
  x10 = dd28;

  // for loop upper values
  int s1, s2, s3, s4, s5, s6, s7, s8, s9, s10;
  s1 = floor((dd2 - dd1) / dd3);
  s2 = floor((dd5 - dd4) / dd6);
  s3 = floor((dd8 - dd7) / dd9);
  s4 = floor((dd11 - dd10) / dd12);
  s5 = floor((dd14 - dd13) / dd15);
  s6 = floor((dd17 - dd16) / dd18);
  s7 = floor((dd20 - dd19) / dd21);
  s8 = floor((dd23 - dd22) / dd24);
  s9 = floor((dd26 - dd25) / dd27);
  s10 = floor((dd29 - dd28) / dd30);

  // grid search starts
  for (int r1 = 0; r1 < s1; ++r1) {
    x1 = dd1 + r1 * dd3;

    for (int r2 = 0; r2 < s2; ++r2) {
      x2 = dd4 + r2 * dd6;

      for (int r3 = 0; r3 < s3; ++r3) {
        x3 = dd7 + r3 * dd9;

        for (int r4 = 0; r4 < s4; ++r4) {
          x4 = dd10 + r4 * dd12;

          for (int r5 = 0; r5 < s5; ++r5) {
            x5 = dd13 + r5 * dd15;

            for (int r6 = 0; r6 < s6; ++r6) {
              x6 = dd16 + r6 * dd18;

              for (int r7 = 0; r7 < s7; ++r7) {
                x7 = dd19 + r7 * dd21;

                for (int r8 = 0; r8 < s8; ++r8) {
                  x8 = dd22 + r8 * dd24;

                  q1 = c11 * x1 + c12 * x2 + c13 * x3 + c14 * x4 + c15 * x5 + c16 * x6 +
                       c17 * x7 + c18 * x8 - d1;
                  q2 = c21 * x1 + c22 * x2 + c23 * x3 + c24 * x4 + c25 * x5 + c26 * x6 +
                        c27 * x7 + c28 * x8 - d2;
                  q3 = c31 * x1 + c32 * x2 + c33 * x3 + c34 * x4 + c35 * x5 + c36 * x6 +
                        c37 * x7 + c38 * x8 - d3;
                  q4 = c41 * x1 + c42 * x2 + c43 * x3 + c44 * x4 + c45 * x5 + c46 * x6 +
                        c47 * x7 + c48 * x8 - d4;
                  q5 = c51 * x1 + c52 * x2 + c53 * x3 + c54 * x4 + c55 * x5 + c56 * x6 +
                        c57 * x7 + c58 * x8 - d5;
                  q6 = c61 * x1 + c62 * x2 + c63 * x3 + c64 * x4 + c65 * x5 + c66 * x6 +  
                        c67 * x7 + c68 * x8 - d6;
                  q7 = c71 * x1 + c72 * x2 + c73 * x3 + c74 * x4 + c75 * x5 + c76 * x6 +
                        c77 * x7 + c78 * x8 - d7; 
                  q8 = c81 * x1 + c82 * x2 + c83 * x3 + c84 * x4 + c85 * x5 + c86 * x6 +
                        c87 * x7 + c88 * x8 - d8;
                  q9 = c91 * x1 + c92 * x2 + c93 * x3 + c94 * x4 + c95 * x5 + c96 * x6 +
                        c97 * x7 + c98 * x8 - d9;
                  q10 = c101 * x1 + c102 * x2 + c103 * x3 + c104 * x4 + c105 * x5 +
                         c106 * x6 + c107 * x7 + c108 * x8 - d10;

                  for (int r9 = 0; r9 < s9; ++r9) {
                    x9 = dd25 + r9 * dd27;

                    // time for SSE4 intrisics
                    for (int r10 = 0; r10 < s10; r10 = r10 + 2) {
                      __m128d x10_vec = _mm_set_pd(dd28 + (r10 + 1) * dd30, dd28 + r10 * dd30);

                      __m128d q1_vec = _mm_add_pd(_mm_set1_pd(q1), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c110), x10_vec),
                                                                       _mm_set1_pd(c19 * x9)));
                      __m128d q2_vec = _mm_add_pd(_mm_set1_pd(q2), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c210), x10_vec),
                                                                       _mm_set1_pd(c29 * x9)));
                      __m128d q3_vec = _mm_add_pd(_mm_set1_pd(q3), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c310), x10_vec),
                                                                       _mm_set1_pd(c39 * x9)));
                      __m128d q4_vec = _mm_add_pd(_mm_set1_pd(q4), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c410), x10_vec),
                                                                       _mm_set1_pd(c49 * x9)));
                      __m128d q5_vec = _mm_add_pd(_mm_set1_pd(q5), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c510), x10_vec),
                                                                       _mm_set1_pd(c59 * x9)));
                      __m128d q6_vec = _mm_add_pd(_mm_set1_pd(q6), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c610), x10_vec),
                                                                       _mm_set1_pd(c69 * x9)));
                      __m128d q7_vec = _mm_add_pd(_mm_set1_pd(q7), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c710), x10_vec),
                                                                       _mm_set1_pd(c79 * x9)));
                      __m128d q8_vec = _mm_add_pd(_mm_set1_pd(q8), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c810), x10_vec),
                                                                       _mm_set1_pd(c89 * x9)));
                      __m128d q9_vec = _mm_add_pd(_mm_set1_pd(q9), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c910), x10_vec),
                                                                       _mm_set1_pd(c99 * x9)));
                      __m128d q10_vec = _mm_add_pd(_mm_set1_pd(q10), _mm_add_pd(_mm_mul_pd(_mm_set1_pd(c1010), x10_vec),
                                                                       _mm_set1_pd(c109 * x9)));

                      // constraints
                      double abs_q1_0 = fabs(((double*)&q1_vec)[0]);
                      double abs_q1_1 = fabs(((double*)&q1_vec)[1]);
                      double abs_q2_0 = fabs(((double*)&q2_vec)[0]);
                      double abs_q2_1 = fabs(((double*)&q2_vec)[1]);
                      double abs_q3_0 = fabs(((double*)&q3_vec)[0]);
                      double abs_q3_1 = fabs(((double*)&q3_vec)[1]);
                      double abs_q4_0 = fabs(((double*)&q4_vec)[0]);
                      double abs_q4_1 = fabs(((double*)&q4_vec)[1]);
                      double abs_q5_0 = fabs(((double*)&q5_vec)[0]);
                      double abs_q5_1 = fabs(((double*)&q5_vec)[1]);
                      double abs_q6_0 = fabs(((double*)&q6_vec)[0]);
                      double abs_q6_1 = fabs(((double*)&q6_vec)[1]);
                      double abs_q7_0 = fabs(((double*)&q7_vec)[0]);
                      double abs_q7_1 = fabs(((double*)&q7_vec)[1]);
                      double abs_q8_0 = fabs(((double*)&q8_vec)[0]);
                      double abs_q8_1 = fabs(((double*)&q8_vec)[1]);
                      double abs_q9_0 = fabs(((double*)&q9_vec)[0]);
                      double abs_q9_1 = fabs(((double*)&q9_vec)[1]);
                      double abs_q10_0 = fabs(((double*)&q10_vec)[0]);
                      double abs_q10_1 = fabs(((double*)&q10_vec)[1]);

                      if ((abs_q1_0 <= e1) && (abs_q2_0 <= e2) && (abs_q3_0 <= e3) && (abs_q4_0 <= e4) &&
                          (abs_q5_0 <= e5) && (abs_q6_0 <= e6) && (abs_q7_0 <= e7) && (abs_q8_0 <= e8) &&
                          (abs_q9_0 <= e9) && (abs_q10_0 <= e10)) {
                        pnts = pnts + 1;

                        // xi's which satisfy the constraints to be written in file
                        fprintf(fptr, "%lf\t", x1);
                        fprintf(fptr, "%lf\t", x2);
                        fprintf(fptr, "%lf\t", x3);
                        fprintf(fptr, "%lf\t", x4);
                        fprintf(fptr, "%lf\t", x5);
                        fprintf(fptr, "%lf\t", x6);
                        fprintf(fptr, "%lf\t", x7);
                        fprintf(fptr, "%lf\t", x8);
                        fprintf(fptr, "%lf\t", x9);
                        fprintf(fptr, "%lf\n", ((double*)&x10_vec)[0]);
                      }

                      if ((abs_q1_1 <= e1) && (abs_q2_1 <= e2) && (abs_q3_1 <= e3) && (abs_q4_1 <= e4) &&
                          (abs_q5_1 <= e5) && (abs_q6_1 <= e6) && (abs_q7_1 <= e7) && (abs_q8_1 <= e8) &&
                          (abs_q9_1 <= e9) && (abs_q10_1 <= e10)) {
                        pnts = pnts + 1;

                        // xi's which satisfy the constraints to be written in file
                        fprintf(fptr, "%lf\t", x1);
                        fprintf(fptr, "%lf\t", x2);
                        fprintf(fptr, "%lf\t", x3);
                        fprintf(fptr, "%lf\t", x4);
                        fprintf(fptr, "%lf\t", x5);
                        fprintf(fptr, "%lf\t", x6);
                        fprintf(fptr, "%lf\t", x7);
                        fprintf(fptr, "%lf\t", x8);
                        fprintf(fptr, "%lf\t", x9);
                        fprintf(fptr, "%lf\n", ((double*)&x10_vec)[1]);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  fclose(fptr);
  printf("result pnts: %ld\n", pnts);

  // end function gridloopsearch
}
