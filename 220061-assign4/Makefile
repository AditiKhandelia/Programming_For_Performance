CC=gcc
CXX=g++
NVCC=nvcc
CFLAGS=-O2 -std=c17 -D_POSIX_C_SOURCE=199309L
CXXFLAGS=-O2 -std=c++17
CPPFLAGS=
CUDAFLAGS=-O2 -std=c++17 -arch=sm_80 -lineinfo -res-usage -src-in-ptx 

# First target is the default target
all: problem1 problem2 problem3-v0 problem4

# $@ is a variable that contains the target name.
problem1: problem1-dir/problem1.cu
	$(NVCC) $(CUDAFLAGS) $< -o $(patsubst %.cu,%.out,$<)

problem2: problem2-dir/problem2.cu
	$(NVCC) $(CUDAFLAGS) $< -o $(patsubst %.cu,%.out,$<)

problem3-v0: problem3-dir/problem3-v0.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -o $(patsubst %.c,%.out,$<)
problem3-%: problem3-dir/problem3-%.cu
	$(NVCC) $(CUDAFLAGS) $< -o $(patsubst %.cu,%.out,$<)
problem3-all: problem3-v1 problem3-v2 problem3-v3 problem3-v4

problem4: problem4-dir/problem4.cu
	$(NVCC) $(CUDAFLAGS) $< -o $(patsubst %.cu,%.out,$<)

# The target is not a filename
clean:
	rm -rf problem1-dir/*.out problem2-dir/*.out problem3-dir/*.out problem3-dir/results* problem4-dir/*.out compile_commands.json


