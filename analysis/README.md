# Reproducing the main tables

From the repository root, run the following command with Python 3.10 or newer. The analysis uses the standard library and works offline.

```sh
python analysis/reproduce.py --output results/tables.md
```

Omit `--output` to print the Markdown report. The script compares all 25 rows against [reported.txt](reported.txt) at the precision of the article and exits with an error if a check fails. The reference file contains one line per row in table order, with the same method codes as the input files. It is used only after the estimates are computed.

## What the checks use

| Result | Inputs and calculations |
| --- | --- |
| Tables 1 and 4 | In `data/D2`, average the six law-specific method summaries, reconstruct coverage from hits and mean set size from histograms, and check margins against the six law-specific order statistics. The hybrid and constant-eight absolute-error sets also have direct checks from field counts. Network point estimates enter through summaries. |
| Paired effect of a shared PSF | Use the true, refined and shared counts in all 6,144 primary and 3,072 replication fields. Average the six paired differences within trial before computing the Student interval. Check the two samples separately, including all six law-specific estimates in each. |
| Table 2 | Recompute MAE from the false positives, misses and cancellations for each of six laws in `data/B/cells.csv`. Compute the factorial contrasts and use the paired standard errors in `contrasts.csv` for the intervals. |
| Table 3 | Use the seven grid summaries in `data/A` for count MAE and pointwise intervals. Recover the measured within-field RMS from the two shared-width mean squared errors. Check the error profiles and the change in misclassifications near the threshold. The secondary rows are the two supplementary settings. |
| Table 5 | Use all 912 fitted vectors in `inputs/` and 152 truth vectors. Recompute both calibration margins and both count intervals, including the all-eight event for each cutout. Compare unrounded results with `data/SDSS/injection43.csv`. |
| Figures 2 and 8 | Apply the strict threshold to the displayed 16 separations for each method in the example field. |

The calibration check takes the maximum of six supplied rank-998 statistics for each of 16 scores. It evaluates the binomial upper tail and rounds the two simultaneous confidence bounds downward. The table command starts with saved predictions and numerical summaries. Image rendering, estimation and model training are separate stages.

## Injection inputs

Each row of `truth.csv` identifies an observed cutout and one of eight simulated scenes on it. Columns `d01` to `d16` preserve stamp order. In `evaluation_32.csv` and `evaluation_128.csv`, the same columns give estimated separations for each fitted procedure. The keys `baseline`, `empirical` and `robust` denote the original hybrid, ordinary moments and robust moments. The analysis retains every solver status, including the iteration limit.

Folds F1, F2 and F3 use training, calibration and evaluation groups (A, B, C), (B, C, A) and (C, A, B), respectively. For each fold, multiplier and procedure, `scores_1201.csv` and `scores_1301.csv` supply the maximum field score over eight injections for each calibration cutout. Rank `ceil(0.8 * (n + 1))` selects the largest cutout score for both group sizes. The earlier sequence gives the transferred margin and the new sequence gives the recalibrated margin. Both are evaluated on the same new fits.

For margin `q` and threshold `t = 0.45`, the lower endpoint counts fitted separations strictly below `t - q`. The upper endpoint counts separations at or below `t + q`. Coverage requires the true count to be in this inclusive integer range. The all-eight column counts cutouts where every injection is covered.

## Optional checkpoint conversion

`export_injections.py` records how the CSV extracts were made from the original Pilot 42 and 43 checkpoints. This optional conversion needs NumPy and a local archive containing the directories `source_confusion_pilot_42` and `source_confusion_pilot_43` with their original study outputs, image banks and fit chunks. The public extracts are sufficient for the table command.

```sh
python analysis/export_injections.py "$CHECKPOINT_ROOT" results/injection_inputs
python analysis/reproduce.py --inputs results/injection_inputs --output results/rebuilt.md
```
