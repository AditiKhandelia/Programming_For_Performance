# Assignment 3: Vectorization & OpenMP
Stencil kernels, prefix scans, and grid-search microbenchmarks optimized with SIMD, OpenMP, and loop transformations.

## Student Details
| Name           | Roll Number | Email                  |
|----------------|-------------|------------------------|
| Aditi Khandelia | 220061 | aditikh22@iitk.ac.in |

## Directory Contents
- `problem1-dir/problem1.cpp`: 3D 7-point stencil heat diffusion with scalar, OpenMP, collapsed/blocking, and SIMD variants plus validation.
- `problem2-dir/problem2.cpp`: Inclusive prefix-sum across serial, OpenMP inscan, SSE4, and AVX2 implementations.
- `problem3-dir/problem3.cpp`: 3D gradient (∂/∂x) computed in scalar, SSE4, and AVX2 forms with CSV timing dumps.
- `problem4-part1/problem4-v0..v9.cpp`: Progressive optimizations of a grid-search kernel (baseline loops through vectorized/strength-reduced versions).
- `problem4-part2/problem4-v0_openmp.cpp`, `problem4-v1_openmp.cpp`: OpenMP-enhanced variants of the same grid-search.
- `220061-prob4-v1.cpp`, `220061-prob4-v2.cpp`: Additional grid-search experiments.
- `disp.txt`, `grid.txt`: Input data for grid-search kernels.
- `Makefile`: Builds all problem targets into local directories as `.out` files.
- `220061-assign3.pdf`, `assignment3.pdf`: Assignment statements.

## Build & Run
1. Build everything or a single target:
   ```bash
   make          # builds problem1, problem2, problem3, problem4-v0
   make problem1 # or any specific Makefile target
   ```
2. Example executions (from repo root):
   ```bash
   ./220061-assign3/problem1-dir/problem1.out
   ./220061-assign3/problem2-dir/problem2.out
   ./220061-assign3/problem3-dir/problem3.out [NX NY NZ ITER]  # optional args override defaults
   ./220061-assign3/problem4-part1/problem4-v4.out
   ```

## Techniques & Concepts
- OpenMP parallel for/collapse scheduling, SIMD pragmas, and manual index hoisting to reduce arithmetic in tight loops.
- SSE4/AVX2 intrinsics for vector prefix sums and gradients with aligned allocations to avoid penalties.
- Tile/block sizing and cache-aware access patterns for stencil and gradient kernels.
- Loop unrolling, strength reduction, and data reuse across progressive grid-search versions; CSV logging for timing studies.

## Usage Notes
- Many binaries assume aligned allocations (`aligned_alloc`, `_mm_malloc`)—run on hardware supporting SSE4/AVX2.
- `problem3` writes timing rows to `problem3_timings_<dims>_<iters>_iterations.csv`; file headers are added on first write.
- Grid-search programs expect `disp.txt` and `grid.txt` in the working directory; paths in some versions are relative to their folder.
- Makefile emits outputs alongside sources (e.g., `problem1-dir/problem1.out`); clean with `make clean`.
