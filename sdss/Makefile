REF := ../synthetic/d1/p75/reference33
CXXFLAGS := -O3 -march=native -std=c++17 -fopenmp-simd -fPIC
all: legacy/hybrid33_core.so
legacy/hybrid33_core.so: legacy/hybrid33.cpp $(REF)/reference32/reference31/image31.cpp $(REF)/reference32/reference31/fit31.hpp $(REF)/reference32/reference31/safe31.hpp
	$(CXX) $(CXXFLAGS) -I$(REF) -shared $< -o $@
