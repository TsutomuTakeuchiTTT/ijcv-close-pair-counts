CXX ?= g++
CXXFLAGS = -O3 -march=native -std=c++17 -fopenmp-simd -fPIC

.PHONY: all reference clean
all: reference gls33_core.so hybrid33_core.so
reference:
	$(MAKE) -C reference32 all
gls33_core.so: gls33.cpp reference32/reference31/image31.cpp reference32/reference31/fit31.hpp reference32/reference31/safe31.hpp
	$(CXX) $(CXXFLAGS) -shared gls33.cpp -o $@
hybrid33_core.so: hybrid33.cpp reference32/reference31/image31.cpp reference32/reference31/fit31.hpp reference32/reference31/safe31.hpp
	$(CXX) $(CXXFLAGS) -shared hybrid33.cpp -o $@
clean:
	rm -f gls33_core.so hybrid33_core.so
	$(MAKE) -C reference32 clean
