# Full-background Gaussian comparison

Run `python background/evaluate.py` from the repository root with NumPy installed. It prints Supplementary Table S1 and the six paired size differences in Section 5.1. Each pair of letters specifies the mean first, then the covariance. R uses uniform locations in accepted catalogs. S uses selected pairs with both targets removed. The two crossed combinations are retrospective diagnostic substitutions.

## Archived statistics

The law-specific total and central pixel means in `training201.csv` were regenerated with the training command below. The pooled means and covariances were checked against the original fitting bank.

`field_sums.csv` is a compact export of the original fit arrays. Each law contributes 2,048 calibration fields (301) and 2,048 independent evaluation fields (302).

- For each cell and law, `rank_value` is the 1,982nd smallest calibration score. The adjacent columns record how many scores are strictly smaller and how many are at most that value. The script checks the rank and takes the maximum across the six laws in each cell separately.
- Each evaluation row stores integer sums of absolute count error, signed count error (estimate minus truth), number of candidate integers, and number of covered fields. Pooling equal numbers of fields per law gives the four rows of Table S1. The RR minus SS reduction in mean set size ranges from 3.226 to 4.222 within laws.
- P, I and C denote Poisson, independently marked Cox and coupled Cox populations. The suffixes 04 and 08 indicate intensities 0.04 and 0.08. Counts use all 16 pairs and a strict threshold of 0.45 reference FWHM.

## Regeneration from simulated pixels

Use the same Linux, GCC and Python environment as the main synthetic study. The reference renderer and Gaussian solver are shared with that study. Keep assertions enabled.

```bash
make -C synthetic
python background/refit.py train --workers 2
python background/refit.py check-fit
python background/refit.py fit --workers 2
```

Training regenerates 512 fields per law for sample 201. It prints the sum and central pixel of each mean background image, then writes the paired pooled moments to `build/background/bank201.npz`. The quick fit check compares both sample IDs at P04, trial 0, against the original integer predictions in `example_counts.csv`.

The final command performs the full, substantially longer calculation on 24,576 fields, with four fits per field. The controls use a 13 by 13 stamp, acquisition width 0.5, exposure 1024, local PSF widths, two angular starts and up to 28 steps. The historical experiment reused fitted RR and SS separations and fitted the crossed cases on the same images. The public runner recomputes all four from each rendered input. It uses the order statistics adjacent to the true count, including the endpoint counts 0 and 16. The set endpoints use strict and inclusive inequalities respectively. The script checks membership against the score inversion and produces `build/background/field_sums.csv`. Compare it with the archived file at published precision. Floating-point changes in optimization can shift decisions close to the threshold.
