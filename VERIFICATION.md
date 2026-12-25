# Verification record for version 1.0.0

The checks below were performed while preparing the reproducibility package. A full optical refit of every simulated field and every injection is a separate, longer calculation.

| Calculation | Extent checked |
|---|---|
| Main tables | All 25 rows agree at article precision. The 2102 and 2103 paired effects use 1,024 and 512 independent trial means. |
| Full and far background | The 201 and 401 training moments were regenerated from seed. The means and covariance matrices used in the analysis matched the archived inputs. The four Gaussian conditions were checked on the archived 301 and 302 fits and on representative new fits. |
| Primary calibration and scoring | All 16 frozen margins and all 11 D2 exports were recovered from the original prediction banks. A render and optical refit of primary trial 0 gave identical integer counts for the six methods under all six laws. |
| Learned estimates | Sample 801 was regenerated. Training both primary networks at seed 36036 reproduced the saved checkpoints. All nine fitted predictors were run on the regenerated 9,216 evaluation fields. Set and network diagnostics matched the five archived exports. |
| Background and PSF contrasts | The 2201 and 2202 estimates and paired intervals were checked across 256 trials each. The rendering and fitting tests use representative fields. The figure scripts reproduced Figs. 4–6 and S2–S5 from the original fits. |
| Population diagnostic | Random-pixel simulation reproduced the published Fig. S1. Independent quadrature gave neighbor probabilities 0.436878 and 0.359981. |
| Observed cutouts | The 19 upstream FITS files were retrieved by their pinned Git identifiers, checked by SHA-256 and decoded. The 1,539 ordered patches matched the archived array. The input images for all 19 cutouts matched the three archived injection sequences. |
| Injection analysis | All 912 evaluation records were checked using the original fit vectors, along with 228 calibration maxima in the two sequences. A representative three-method refit at multiplier 32 agreed to less than 3 × 10⁻¹¹ in separation. A separate eight-replicate calibration check recovered the robust maximum for sd02 at multiplier 32 to within 10⁻¹⁴. |

The field fits use a finite nonlinear search. Vectorization and compiler settings can change its path. The published numerical exports are preserved as a comparison target. The offline checks use no external services, and the native smoke tests build their libraries locally.
