# Supplementary Section S1

Use `python population/figure.py` from the repository root. It integrates the typical-source neighbor probabilities and checks the tail ratios. It regenerates 131,072 random pixel values for each plotted population using the original seed and writes Figure S1 under `population/figures/`. The three random arrays are cached under `population/study/`. The histogram bins, Poisson reference moments and binomial intervals are read from the original numerical tables in `reference/`, restricted to density 0.04 and width 0.75.

To regenerate the entire diagnostic grid, including quadrature checks at more than one spacing, use `WORKERS=1 python population/simulate.py` followed by `python population/figure.py --regenerated`. Allow several GB of memory for the Fourier grids. The selected-pair study is separate from this fixed-pixel comparison. The offspring-mean-16 process is only used in the diagnostic.
