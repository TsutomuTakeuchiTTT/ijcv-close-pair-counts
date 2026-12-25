# Synthetic close-pair experiment

Use this directory for the main comparison in the article, its independent replication, and the additional analyses in Supplementary Sections S2 and S4. Run the commands below **inside `synthetic/`**. The simulation has no external inputs. The full pipeline regenerates the pixel arrays, fits them, calibrates the count sets, and writes new outputs under `artifacts/`. For the short analysis of the released counts, see [the table checks](../analysis/README.md).

## Build and test

Use Linux, GNU Make, a C++17 compiler, Python 3.12, NumPy and SciPy. Matplotlib is used for the two figures. Scikit-learn is only required for training. Keep Python assertions enabled. The reference environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8, OpenBLAS 0.3.30 and GCC 14.2. Training calls scikit-learn's internal Adam implementation, so the scikit-learn version matters.

```bash
make -j2 smoke
python d1/calibration.py
python ij/sets.py
python figures.py
```

The smoke test renders all 16 stamps of sample 2102, trial 0, population 0. It runs the six optical estimators and both neural predictors. The expected true count is 11. In the order below, the optical counts are 9, 9, 8, 11, 11 and 10. Both learned counts are 7. The test compares all optical separations and PSF perturbations to the original stored fits with an absolute tolerance of 0.00001, checks all threshold decisions, and verifies refit budgets and network probabilities. The calibration test covers ties, extreme counts and simultaneous inversion. The final numerical test checks the analytic network gradients in 16 directions.

The first figure command uses the published separations and primary summaries in [data](../data) and regenerates the image pixels for Fig. 2 from sample 2103, trial 0, population 4. It writes Figs. 2 and 3 as PDF and PNG under `artifacts/figures/`. The sample in Fig. 2 differs from the smoke test. Its truth and two estimates are 12, 12 and 11.

The default build avoids processor-specific instructions. The original x86-64 build used the following flags on AMD Zen 4 hardware. Use them only on a compatible CPU, starting in a clean checkout.

```bash
make -B -j2 smoke CXXFLAGS='-O3 -march=znver4 -std=c++17 -fopenmp-simd -fPIC'
```

The test prints the pixel hash comparison separately. With the reference compiler, hardware and numerical libraries the test reproduced the stored hash and separations exactly. Differences in vectorization, floating-point contraction, libraries and CPU can change the low bits of pixel values and change the path followed by a nonlinear optimizer. Compare the decisions and the trial-level statistics when changing environments. Build all stages with the same settings.

## Full optical analysis

```bash
make -j2 bank WORKERS=2
python run_ijcv.py 2101 --workers 8
python summarize.py --through 2101
python run_ijcv.py 2102 --workers 8
python summarize.py --through 2102
python run_ijcv.py 2103 --workers 8
python summarize.py
python figures.py --from-run artifacts
```

Choose the process count to fit the machine. The full native rerun can take several hours. Reserve at least 1 GB of free disk space and several GB of RAM. Background training generates approximately 160 MB under `d1/p75/reference33/study/`. The Gaussian fit uses the pooled full-background mean and covariance. The hybrid fit uses the pooled moments of light from sources at radii of at least three detector pixels. Both use sample 401, with 512 accepted fields per population. The training script also writes moments for a second width and radius for diagnostic use.

For one six-law trial, follow `make bank` with `python run_ijcv.py 2102 --start 0 --stop 1`. Each driver writes one compressed NumPy file per trial. The upper limit is exclusive. A rerun with the same settings resumes a partially completed sample. Use a fresh checkout or output directory after changing the program or numerical environment. The statistical analysis requires every trial in each requested sample. For separate output roots use `--out PATH` on the driver, summarizer and diagnostic programs, then `--from-run PATH` on the figure script.

| Sample | Trials | Use |
| --- | ---: | --- |
| 2101 | 1,024 | Calibration only |
| 2102 | 1,024 | Primary evaluation |
| 2103 | 512 | Independent replication |

Each trial has six fields. Their common simulation seed is 261214311001. Population indices 0, 1 and 2 give Poisson, independent-mark Cox and coupled-mark Cox fields at density 0.04 per pixel. Indices 3, 4 and 5 repeat that order at 0.08. The generator shares the optics and detector noise within a trial, as well as the point locations between the two versions of each Cox population. The independent unit for the paired interval is the trial.

In `artifacts/bank/PHASE/NNNN.npz`, the first axis is population. The remaining axes of `pred` and `eta` are estimator and stamp. The six estimators in order are Gaussian local, refined and shared, then hybrid local, refined and shared. The two channels of `probs` are MLP and Deep Sets. The other arrays store true separations, PSF draws, pixel hashes, refit diagnostics, timings and provenance. Regenerate the corresponding pixels with `run_ijcv.render(phase, trial, law_index)`. The optical estimators and networks take only pixels and fixed model parameters at prediction time.

The summarizer uses rank 998 separately in each population and takes the maximum of the six order statistics for each of 16 constructions. It writes `margins.json` and the count, paired, estimator, coverage, solver and trial CSVs to `artifacts/`. The supplied `reference_margins.json` is used only to report drift. The primary comparison subtracts the refined absolute count error from the shared absolute count error at threshold 0.45. The six differences are averaged within each trial. The two samples yield separate Student intervals. The published reference values are −0.0724284 for 2102 and −0.0826823 for 2103. Elapsed times depend on the system and workload.

## Neural training and exploratory diagnostics

The frozen classifiers in `ij/` are used automatically. Recreate the stage-801 training bank and fit the two primary networks with

```bash
python train_bank.py --workers 2
python train_models.py mlp 36036
python train_models.py sets 36036
```

The model input is a float32 copy of the synthetic stamps. The split uses the same 103 validation trial identifiers and 409 training trial identifiers in all six populations. Training standardizes pixels with the training mean and standard deviation, uses the eight square symmetries for augmentation and monitors validation pair log loss for up to 160 epochs. The seed-36036 models both selected epoch 160. The training code saves each best checkpoint in `artifacts/training/` and compares the MLP at epoch 40 with the earlier saved checkpoint. Compare new model arrays with `ij/mlp36036.npz` and `ij/sets36036.npz`. The inference routine keeps using the frozen files, including after training. The labels for the two networks are defined by the same strict threshold as for the optical counts.

For the exploratory comparison, the available model arguments are `mlp`, `sets` and `zero`. The available seeds are 36036, 36037 and 36038. Zero clamps the mean feature to zero during training and evaluation. All nine frozen predictors are included. After the full optical analysis run

```bash
python set_diagnostics.py
python network_diagnostics.py --workers 2
```

The first program recomputes the additional count-score calibration, size-stratified coverage and trial bootstrap intervals from the stored predictions. The second renders the two evaluation samples again, checks the pixel hashes against the corresponding bank, and measures paired network differences and optical errors by flux pair. Use the same build that generated the trial files. Compare `artifacts/diagnostics/` with [data/Diagnostics](../data/Diagnostics). The internal filenames with `v08` identify the review calculations carried into the supplement.

## Source and fixture provenance

- `SC_D1.json` and `ij/C4_lock.json` preserve the prespecified numerical choices and the model identifiers as recorded before evaluation. The status in the former describes that historical design lock. Its hashes also cover development reports and earlier studies outside this release. The driver verifies distributed frozen inputs against those lists. Preserve their original line endings.
- The original Python and C++ numerical kernels live in `d1/p75/`. The numbered subdirectories preserve the original dependency paths. Use the top-level drivers for the sample numbers above. The original survey routines also contain historical pilot entry points.
- `fixtures/background401.npz` contains the two training means and lower triangles of the symmetric pooled covariance matrices used at width factor 0.5. The smoke test restores them in an isolated temporary directory. A fresh bank can be compared with this fixture by running `make smoke` after `make bank`.
- `fixtures/field2102.npz` is the original first low-density Poisson field record restricted to the true separations, PSF, pixel hash, network probabilities, fitted values and optimization diagnostics. The full trial banks and timings are generated by the commands above.
