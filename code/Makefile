CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra

HEADERS = common.hpp bootstrap_scalar.hpp bootstrap_simd.hpp baselines.hpp parallel.hpp

bench: bench.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) bench.cpp -o bench

run: bench
	./bench

clean:
	rm -f bench

.PHONY: run clean
