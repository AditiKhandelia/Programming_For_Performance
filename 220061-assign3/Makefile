CC=gcc
CXX=g++

# Preprocessing flags, not C++ flags
CPPFLAGS=

# Reduce noise in the generated assembly for ease of reading
CFLAGS=-std=c17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fcf-protection=none

CXXFLAGS=-std=c++17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fno-rtti -fcf-protection=none

DEFS=
LIBS=-pthread

.DEFAULT_TARGET: all
# First target is the default target
all: problem1 problem2 problem3 problem4-v0

# $@ is a variable that contains the target name.
problem1: problem1-dir/problem1.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O2 $< -o $(patsubst %.cpp,%.out,$<)

problem2: problem2-dir/problem2.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O2 $< -o $(patsubst %.cpp,%.out,$<)

problem3: problem3-dir/problem3.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O2 $< -o $(patsubst %.cpp,%.out,$<) $(LIBS)

problem4-%: problem4-part1/problem4-%.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $^ -o $(patsubst %.cpp,%.out,$<)

problem4-%_openmp: problem4-part2/problem4-%_openmp.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $^ -o $(patsubst %.cpp,%.out,$<)

220061-prob4-v1: 220061-prob4-v1.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $^ -o $(patsubst %.cpp,%.out,$<)

220061-prob4-v2: 220061-prob4-v2.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $^ -o $(patsubst %.cpp,%.out,$<)

.PHONY: clean
clean:
	rm -f -- *.out *.s *.vect compile_commands.json output*
	rm -f -- problem1-dir/*.out
	rm -f -- problem2-dir/*.out
	rm -f -- problem3-dir/*.out
	rm -f -- problem4-part1/*.out
	rm -f -- problem4-part2/*.out
	rm -f -- results*
