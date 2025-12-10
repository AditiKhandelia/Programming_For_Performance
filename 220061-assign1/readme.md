# Assignment 1: Producer Consumer Problem
Implementation of a multi-threaded producer-consumer pipeline that reads lines from an input file and writes them to an output file using shared buffers and synchronization primitives.

## Student Details
| Name           | Roll Number | Email                  |
|----------------|-------------|------------------------|
| Aditi Khandelia | 220061 | aditikh22@iitk.ac.in |

## Directory Contents
- `problem3-dir/220061.cpp`: Main producer-consumer implementation using C++17 threads, mutexes, and condition variables.
- `problem3-dir/220061.h`: Class declarations for controller, input/output handlers, and buffer utilities.
- `Makefile`: Builds the binary into `bin/problem3.out`.
- `220061-assign1.pdf`: Assignment statement.

## Build & Run
1. Build the binary:
   ```bash
   make problem3
   ```
2. Execute:
   ```bash
   ./bin/problem3.out <input_file_path> <number_of_producer_threads> <min_num_of_lines> <max_num_of_lines> <buffer_size> <output_file_path>
   ```

## Techniques & Concepts
- Thread management via C++17 `std::thread` with separate producer/consumer pools tracked through atomic counters.
- Synchronization using mutexes and condition variables to protect the bounded buffer and coordinate access across threads.
- Randomized producer batching between configurable min/max line counts to simulate variable workload.
- Safe file handling with validation of input/output paths, line counting helpers, and automatic output directory creation.
- Graceful shutdown logic that exits consumers only after producers finish and the buffer drains.

## Usage Notes
- Validates input/output paths, thread counts, line chunk bounds, and buffer size before execution.
- Spawns the requested number of producers and `max(1, producers/2)` consumers.
- Producers grab random-sized batches between the provided min/max line counts and push them into a bounded queue.
- Consumers drain the shared buffer to the output file until all producers finish and the buffer empties.
- Output directories are created if they do not already exist; input and output files must be different.
