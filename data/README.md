# Numerical exports

The following directories preserve the column names of the original calculations. Rates are fractions unless explicitly marked as percentages. A width or separation uses the reference FWHM as its unit. Counts refer to one field of 16 pairs.

- **D2** contains the order-statistic margins from calibration sample 2101 and summaries for 2102 and 2103. The counts files list the trial identifier, law, truth, refined prediction and shared prediction. Law 0 through 5 corresponds to P04, I04, C04, P08, I08 and C08. P, I and C denote Poisson, independently marked Cox and coupled Cox populations. The suffix is the intensity in hundredths per pixel.
- **B** contains the four cells of the background and width comparison, contrasts and a diagnostic in which simulated far light is known. **A** contains the seven width settings and threshold-error diagnostics. The underlying field counts are in [the variation directory](../variation/).
- **Diagnostics** contains the exploratory count-set and network comparisons. The Zero control keeps the Deep Sets head and batching while suppressing the pooled mean feature. See [the synthetic guide](../synthetic/README.md).
- **SDSS** contains stress and recalibration summaries for sample 1101 and the six method-by-multiplier aggregates for 1301. [The fitted separation vectors](../analysis/inputs/) and [the stress records](../illustrations/counts_1101.csv) support independent reductions.
- **Fig2**, **Fig4** and **Fig8** CSVs give the numerical annotations of image examples. Figure-specific index conventions are preserved in their headers.

For endpoint conventions and calibration units, see [the table guide](../analysis/README.md). Working samples, figures and native libraries are created locally. No observed-image array is bundled.
