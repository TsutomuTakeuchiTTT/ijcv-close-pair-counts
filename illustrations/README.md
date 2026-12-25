# Observed backgrounds in Figures 7, 8 and S6

Run from the repository root with NumPy and Matplotlib 3.7 or newer.

```sh
python illustrations/plot.py --output results/figures
```

This offline command rebuilds the bundled `plot_inputs.csv` in the output directory and both PDF and PNG plots of Figures 7 and S6.

- Figure 7 uses `counts_1101.csv`, an extract of Pilot 39 with both predictors on the same 304 injections at five background multipliers. Each cutout contributes 16 injections. The script computes coverage, inclusive interval size and absolute count error from the stored endpoints and counts. It checks the hybrid averages against the fixed-margin rows of `data/SDSS/group40.csv`.
- Figure S6 uses the six rows of `data/SDSS/injection43.csv` with the earlier margins transferred to the new sequence. The numerical CSV stores coverage as a fraction. Panel (c) displays percentages. `python analysis/reproduce.py` separately verifies these means from the exported fits.

## Regenerating the image example

Build the renderer and prepare the verified SDSS patch bank by following the repository instructions. Then run the following command.

```sh
make -C synthetic
python illustrations/plot.py --output results/figures --bank work/sdss/patches.npz
```

Figure 8 uses phase 1301, cutout `sd00`, replicate 0 and multiplier 128. The renderer and the local patches supply the image pixels. The third panel uses the archived original and robust fit vectors. The script checks the patch order, true separations and both estimated vectors against `data/Fig8_separations.csv`. It requires counts 7, 9 and 8 at the strict threshold of 0.45. The two image panels use inverse hyperbolic sine scales with a common scale parameter of 80 detector units and separate color limits. The output is a new rendering of the numerical inputs.
