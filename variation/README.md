# Background selection and optical variation

These scripts cover Section 4.2 of the article and Supplementary Sections S2 and S3. The historical labels are **B = sample 2201** (background comparison) and **A = sample 2202** (PSF variation). Run the commands from the repository root. Keep Python assertions enabled.

## Check the published count results

```bash
python variation/reproduce.py counts
```

This uses only NumPy and SciPy. It reconstructs the six overall contrasts in 2201, the four method MAEs at all seven settings in 2202, and the changes in the shared-minus-refined contrast from the common-width setting. It verifies paired Student intervals, the seven- and thirteen-contrast Bonferroni limits where applicable, and percentile bootstrap limits against the published exports in `data/B` and `data/A`.

The input `field_counts.csv` contains integer counts from the original fitted separations. Each row gives a trial and a population code. The B and A columns refer to **independent samples**, which have separate truth columns. The suffix on A is 100 times the latent Gaussian correlation. Each field has 16 preassociated pairs. Its count uses the strict condition that separation is below 0.45 reference FWHM. The B columns cross random (R) and selected (S) far moments with local refinement and joint fitting. The A columns report the initial local, refined local, shared, and diagnostic known-width fit.

The codes P, I and C specify Poisson, independently marked Cox and coupled Cox populations. The suffixes 04 and 08 denote intensities of 0.04 and 0.08 per pixel. Average each paired error difference across the six laws within trial and use 256 independent trials for inference. Resample whole trials 20,000 times with seed 2201256 for B and 2202256 for A. The primary B difference is +0.004557 pairs per field. The A difference is -0.065104 at common width and +0.102214 at latent correlation 0.95.

## Regenerate images and fit selected fields

Use Linux, GNU Make, GCC with C++17, Python 3.12, NumPy and SciPy. The analysis and figure stage also uses Matplotlib. The native wrappers use Linux shared libraries and the fitting jobs use process forking. The original numerical environment used NumPy 2.3.5, SciPy 1.17.0 and GCC 14.2.

```bash
make -C synthetic
python variation/reproduce.py smoke
python variation/reproduce.py train --workers 2
python variation/reproduce.py check-fit
```

- `smoke` includes the count checks. It regenerates the C08 examples at trial 0, one field in B and seven renderings in A. It compares all 128 stamp centers with `central_pixels.csv`, which holds the original central pixels in units of detector noise. Stamp indices start at one.
- `train` uses seed 261214311001 and sample 401 to generate 512 accepted catalogs per law. The paired R and S centers use the same underlying catalogs. The estimated far moments pool all laws and use the full PSF footprints of neighbors whose centers have detector radius at least three pixels. The selected bank is shared across A and B. This command builds the banks independently and also checks the selected bank against the main synthetic bank when the latter exists.
- `check-fit` reruns the four B treatments and the four A estimators at each of the two endpoints on the C08 examples. Expected B counts are 12, 12, 12, 12. At common width the A counts are 11, 11, 11, 11. At independent widths they are 9, 9, 9, 10.

## Full regeneration

After training, run both commands below. Use `python variation/reproduce.py all --workers 2` to combine training, fitting, and analysis. Fitting all 1,536 B fields with both backgrounds and all 10,752 A renderings can take hours.

```bash
python variation/reproduce.py fit --workers 2
python variation/reproduce.py analyze
```

The launcher copies the study scripts and plans into `build/variation`. Use `--output PATH` consistently on all commands to choose a different run directory. The fitter writes compressed trial files atomically and resumes completed trials after checking their design identifiers. Use a fresh directory when changing executables, libraries or CPU settings. All images for the empirical analyses are regenerated locally. The observed-background experiments are separate.

- B fits both far distributions on the same selected images. For each background, the refined control schedules exactly the shared fit's number of refit calls. The primary comparison is S minus R at shared width. A separate audit uses latent far light to compute a diagnostic score and checks the input pixels of all 1,536 fields.
- A uses one common normal draw and sixteen independent innovations with key 220201 per trial. It holds catalog, pairing, offsets and noise fixed across settings. The original grid is 1, 0.75, 0.50 and 0. The secondary settings 0.95 and 0.90 preceded inspection of fits. The exploratory setting 0.99 followed inspection of 192 primary trials. All settings use the same 256 trials. For coverage transfer the original sample-2101 separation margins come from `data/D2/margins.json`. Empirical coverage at altered optical dependence measures transfer.
- The archived JSON plans describe the historical sequence, including identifiers and hashes of original development files. Paths in their provenance records describe that run. The launcher supplies the shared numerical modules from `synthetic/d1/p75` and the frozen settings from `synthetic/SC_D1.json`. Public wrappers adapt imports, paths and training-bank generation. The original optimizer, finite search, thresholds and trial plans are preserved.
- For the original AMD Zen 4 arithmetic, use `make -B -C synthetic CXXFLAGS="-O3 -march=znver4 -std=c++17 -fopenmp-simd -fPIC"` on a compatible CPU before training. The optional `--fast` switch on `fit`, `check-fit` or `all` builds the original AVX-512 batched hybrid kernel. The default uses the reference kernel. Small floating-point changes can move a threshold decision. Exact pixel hashes in the analysis compare regenerated pixels against the output of the same fitting run.

## Output map

| Result | Relative to the run directory |
|---|---|
| B estimates, contrasts and far diagnostics | `expB/cells.csv`, `expB/contrasts.csv`, `expB/far_summary.csv` |
| A estimates, intervals and coverage | `expA/IJCV_A_2202_summary.csv`, `expA/contrasts.csv`, `expA/coverage.csv` |
| A threshold diagnostics | `expA/error_profile.csv`, `expA/error_gaps.csv` |
| Figure 4 | `expB/IJCV_B_switches.pdf` |
| Figures 5 and 6 | `expA/IJCV_A_effect.pdf`, `expA/IJCV_A_profile.pdf` |
| Figures S2 and S3 | `expB/IJCV_B_far.pdf`, `expB/IJCV_B_field.pdf` |
| Figures S4 and S5 | `expA/IJCV_A_field.pdf`, `expA/IJCV_A_coverage.pdf` |

The compact count records support independent count checks. Recomputing separation errors, input panels and transferred coverage uses the individual fits generated by the full commands.
