# Close-pair counts in confused images

**Selection-Conditioned Image Inference for Source Confusion: A Marked-Process Framework for Close-Pair Counts**  
Tsutomu T. Takeuchi · Reproducibility materials · Version 1.0.0

The input is a field of 16 preassociated image pairs, each observed in a 13 × 13 stamp. How many pairs are closer than a specified separation? The experiments test whether the background should reflect pair selection, when joint estimation of the point-spread function improves the count, and how to calibrate a set of possible integer counts. Artificial injections into 19 observed SDSS cutouts probe sensitivity to structured backgrounds.

## Start with the published estimates

From the repository root, run

```sh
python3 analysis/reproduce.py --output results/tables.md
```

This offline check requires Python 3.10 or later and uses only the standard library. It verifies all 25 rows of the five main tables against the reported precision. The report records its inputs. It calculates the two paired effects below from **field counts**, first averaging over the six population laws within each trial. It also computes Table 5 from 912 fitted separation vectors and cutout-level calibration scores. Some other columns use archived summaries. See the [table guide](analysis/README.md) for the distinction.

| Fixed comparison | Fields | Shared minus refined count MAE | 95% interval |
|---|---:|---:|---:|
| Primary, 2102 | 6,144 | −0.0724 | [−0.0883, −0.0565] |
| Replication, 2103 | 3,072 | −0.0827 | [−0.1054, −0.0600] |

The field is the unit of prediction. A negative difference favors the shared fit. The two samples use distinct trials. The article gives the prespecified intervals and the bootstrap checks separately.

## Compile and test

The reference setup is a Linux x86-64 system with Python 3.12, GNU Make and GCC 14.2 with C++17 support. Create an isolated environment with the scientific packages in [requirements.txt](requirements.txt).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make check
```

This builds the native renderers and fitters. The test covers calibration, an optical fit on a 16-stamp field, paired count comparisons, two image examples, and numerical inputs to the observed-background plots. No SDSS download is needed for this check. Use `make sdss` for the separate download, checksum, rendering, fitting and image example. Keep Python assertions enabled. Rebuild in a fresh checkout when changing compiler options. The [reference build instructions](synthetic/README.md) explain the sensitivity of the optimizer to floating-point arithmetic.

## Reproduce an experiment

| Article or supplement | Start here | What is regenerated |
|---|---|---|
| Section S1, Fig. S1 | [Population model](population/README.md) | Random-pixel histograms, tails and neighbor probabilities |
| Section 5.1, Table S1 | [Full background](background/README.md) | Training means, covariance substitutions, calibration and evaluation |
| Tables 1 and 4, Figs. 2 and 3, Sections S2 and S4 | [Synthetic pipeline](synthetic/README.md) | Field generation, neural training, optical fits, calibration, independent replication and diagnostics |
| Tables 2 and 3, Figs. 4–6 and S2–S5 | [Background and PSF experiments](variation/README.md) | Selected versus random far light, optical variation, threshold decisions and paired intervals |
| Table 5, Table S8, Figs. 7, 8 and S6 | [SDSS images](sdss/README.md) and [injection plots](illustrations/README.md) | Input pixels, cross-fitted models, transfer, recalibration and stress curves |
| All main tables | [Table calculations](analysis/README.md) | Offline reduction and verification at publication precision |

Figure 1 describes the method and Table S9 lists the design. The numerical work uses the [frozen specification](synthetic/SC_D1.json). Source code and checkpoints for the main estimators are in `synthetic/`. The earlier injection solver is isolated in `sdss/legacy/`. Its local starting penalty and iteration cap differ from the main comparison. The [verification record](VERIFICATION.md) states which stages were rerun for this version.

## Data and attribution

[Data guide](data/README.md) · [Citation metadata](CITATION.cff) · [MIT license](LICENSE)

The MIT license applies to the original software and its documentation. Please cite the companion article and identify the version and commit used in any analysis. The released numerical records are outputs of these experiments. The upstream SDSS images remain with their providers. The [image manifest](sdss/fields.csv) identifies each upstream file and revision. No FITS image, login credential or paid data service is needed for the offline analysis.
