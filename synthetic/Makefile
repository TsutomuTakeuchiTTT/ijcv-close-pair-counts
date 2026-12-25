# GNU Make, Linux with GCC. Set CXXFLAGS explicitly for a target architecture.
R := d1/p75/reference33
B := $(R)/reference32
PYTHON ?= python3
WORKERS ?= 2
CXXFLAGS := -O3 -std=c++17 -fopenmp-simd -fPIC
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: all bank smoke
all:
	$(MAKE) -C $(R) CXXFLAGS="$(CXXFLAGS)" gls33_core.so hybrid33_core.so
	$(MAKE) -C $(B) CXXFLAGS="$(CXXFLAGS)" gls32_core.so background32_renderer.so

bank: all
	$(PYTHON) $(R)/background33.py --phase 401 --n 512 --workers $(WORKERS)

smoke: all
	$(PYTHON) smoke.py
