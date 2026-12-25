CXX ?= g++
CXXFLAGS = -O3 -march=native -std=c++17 -fopenmp-simd -fPIC

all: gls32_core.so neighbor32_core.so background32_renderer.so
gls32_core.so: gls32.cpp reference31/image31.cpp reference31/fit31.hpp reference31/safe31.hpp
	$(CXX) $(CXXFLAGS) -shared gls32.cpp -o $@
neighbor32_core.so: neighbor32.cpp reference31/image31.cpp reference31/fit31.hpp reference31/safe31.hpp
	$(CXX) $(CXXFLAGS) -shared neighbor32.cpp -o $@
background32_renderer.so: background32_renderer.cpp reference31/fit31.hpp
	$(CXX) $(CXXFLAGS) -shared background32_renderer.cpp -o $@
clean:
	rm -f gls32_core.so neighbor32_core.so background32_renderer.so
