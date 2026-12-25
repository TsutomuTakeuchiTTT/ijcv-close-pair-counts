PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: tables build check sdss figures
tables:
	$(PYTHON) analysis/reproduce.py --output results/tables.md

build:
	$(MAKE) -C synthetic
	$(MAKE) -C sdss

check: tables build
	$(PYTHON) background/evaluate.py
	cd synthetic && $(PYTHON) d1/calibration.py
	cd synthetic && $(PYTHON) ij/sets.py
	$(PYTHON) synthetic/smoke.py
	$(PYTHON) variation/reproduce.py counts
	$(PYTHON) variation/reproduce.py smoke
	$(PYTHON) illustrations/plot.py --output results/figures

sdss: build
	$(PYTHON) sdss/patches.py --fetch
	$(PYTHON) sdss/replay.py --field all
	$(PYTHON) sdss/replay.py --one
	$(PYTHON) illustrations/plot.py --output results/figures --bank work/sdss/patches.npz

figures: build
	$(PYTHON) population/figure.py
	$(PYTHON) synthetic/figures.py
	$(PYTHON) illustrations/plot.py --output results/figures
