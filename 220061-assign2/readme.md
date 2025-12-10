---
noteId: "828fb740d59711f093da175a86d7dbde"
tags: []

---

# Assignment 2: Parallel Profiling & Synchronization
Performance experiments across 3D convolution, multithreaded word counting, and lock benchmarking.

## Student Details
| Name           | Roll Number | Email                  |
|----------------|-------------|------------------------|
| Aditi Khandelia | 220061 | aditikh22@iitk.ac.in |

## Directory Contents
- `problem1-dir/220061-prob1.cpp`: 3D cross-correlation baseline plus auto-tuned cache-blocked variant with PAPI counters.
- `problem2-dir/220061-prob2.cpp`: Naive producer-style word counter highlighting false/true sharing and coarse locking.
- `problem2-dir/220061-prob2_efficient.cpp`: Cacheline-padded and reduced-lock version of the word counter.
- `problem2-dir/c2c_report_original.txt`, `c2c_report_efficient.txt`: False-sharing reports for the two versions.
- `problem3-dir/220061-prob3.cpp`: Microbenchmarks comparing multiple lock implementations (pthread mutex, filter, bakery, spin, ticket, array queue).
- `Makefile`: Builds individual binaries into `./bin/*.out`.
- `220061_assign2.pdf`: Assignment statement.

## Build & Run
1. Build everything or a specific target:
   ```bash
   make            
   make problem1   
   ```
2. Example executions:
   ```bash
   ./bin/problem1.out
   ./bin/problem2.out <num_threads> <input_list_file>
   ./bin/problem2_efficient.out <num_threads> <input_list_file>
   ./bin/problem3.out
   ```
   `problem2` expects a file containing one input filename per line; each worker processes one file.

## Techniques & Concepts
- PAPI instrumentation for total cycles and cache misses; cache blocking with auto-tuned 3D tile sizes; cache-flush warmup for fair timing.
- POSIX threads with coarse-grained queue locking and per-thread counters; false/true sharing analysis plus cacheline padding to isolate counters.
- Lock design comparison (filter, bakery, spin, ticket, array queue) under heavy contention with barriers for synchronized start.
- Use of aligned allocations, vectorized math intrinsics, and stride tuning to minimize cache pollution.

## Usage Notes
- Binaries are placed under `./bin`; create it via `make` if running targets manually.
- `problem1` auto-tunes block sizes up to 64³ and asserts correctness between baseline and blocked outputs.
- `problem2`/`problem2_efficient` print per-thread counts plus totals; adjust `MAX_THREADS` via CLI argument.
- `problem3` runs fixed `NUM_THREADS` from the source; adjust constants there if needed.
