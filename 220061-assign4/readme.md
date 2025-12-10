---
noteId: "9ecd2d70d59711f093da175a86d7dbde"
tags: []

---

# Assignment 4: CUDA Stencils & Scans
GPU implementations of 3D stencils, prefix sums, grid-search kernels, and small convolutions with CPU cross-checks and profiling hooks.

## Student Details
| Name           | Roll Number | Email                  |
|----------------|-------------|------------------------|
| Aditi Khandelia | 220061 | aditikh22@iitk.ac.in |

## Directory Contents
- `problem1-dir/problem1.cu`: 3D 7-point stencil on GPU (naive, shared-memory, tiled cube, pinned/optimized) with CPU reference and adaptive block sizing; includes `nsys_report.txt`.
- `problem2-dir/problem2.cu`: Inclusive prefix-sum over 2³⁰ elements with chunked GPU scan (per-block + block-prefix) and a UVM variant versus CPU baseline.
- `problem3-dir/problem3-v0.c`, `problem3-v1..v4.cu`: Grid-search kernel baseline in C and progressively optimized CUDA versions; uses `disp.txt` and `grid.txt`.
- `problem4-dir/problem4.cu`: 2D and 3D convolution kernels (basic vs shared-memory/constant-memory optimized) with validation.
- `Makefile`: Builds CUDA targets; default `make` builds problem1, problem2, problem3-v0, and problem4.
- `nsys-report.nsys-rep`, `nsys-report.sqlite`: Captured Nsight Systems traces.
- `220061_assign4.pdf`: Assignment statement.

## Build & Run
1. Build all or specific targets (requires CUDA toolkit):
   ```bash
   make
   make problem3-v2  # example individual build
   ```
2. Example executions (from repo root):
   ```bash
   ./220061-assign4/problem1-dir/problem1.out
   ./220061-assign4/problem2-dir/problem2.out
   ./220061-assign4/problem3-dir/problem3-v2.out
   ./220061-assign4/problem4-dir/problem4.out
   ```

## Techniques & Concepts
- CUDA shared-memory tiling with halo loading, constant-memory filters, and cube-based blocking to improve stencil arithmetic intensity.
- Dynamic shared-memory sizing and block-dimension adjustment to respect SM limits while maximizing occupancy.
- Two-level scan: intra-block prefix followed by block-prefix propagation; comparisons of explicit transfers vs unified memory with prefetch/advice.
- Grid-search kernel refactors: loop unrolling, reduced temporaries, and GPU porting from scalar C; timing/profiling via CUDA events and Nsight traces.
- CPU reference paths and asserts to validate GPU outputs before reporting runtimes.

## Usage Notes
- Makefile targets compile for `sm_80`; adjust `CUDAFLAGS` if your GPU differs.
- `problem1` uses `N=512` and `CUBE_SIZE=2` (tunable in source); uses pinned/shared memory—ensure sufficient shared memory per block.
- `problem2` chunk size is capped by `max_transfer_bytes`; outputs CPU and GPU timings along with final prefix-sum value checks.
- `problem3` and `problem4` expect input files in their own directories; run from repo root to honor relative paths used in the code.
- Clean artifacts with `make clean` in this directory.
