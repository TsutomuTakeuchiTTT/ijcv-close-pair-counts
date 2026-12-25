# SDSS patch provenance and injection experiments

The data come from 19 galaxy-centered SDSS *r*-band cutouts in the [PawlikMorph-LSST sample](https://github.com/lewisfish/PawlikMorph-LSST/tree/f6e57d44b7824828f15dafd4b33b093c5f069bb9/sample). Credit the Sloan Digital Sky Survey and the PawlikMorph-LSST contributors. The [project description](https://github.com/lewisfish/PawlikMorph-LSST/blob/f6e57d44b7824828f15dafd4b33b093c5f069bb9/README.md) identifies the DR7 context. See [SDSS DR7](https://classic.sdss.org/dr7/) for the survey and its acknowledgment. The original FITS files remain at their source.

## Acquire the images

Run these commands from the repository root. The first command contacts GitHub. Each subsequent command works locally.

```sh
python sdss/patches.py --fetch
make build
python sdss/replay.py --phase 1101 --field all
python sdss/replay.py --phase 1201 --field all
python sdss/replay.py --phase 1301 --field all
python sdss/replay.py --one
```

[fields.csv](fields.csv) records identifiers, observing run, camera column, frame, sky coordinates, the original URL, the Git object ID and a SHA-256 digest for each cutout. For offline use, save each large cutout under the name in the `file` column in `work/sdss/` and omit `--fetch`. The smaller overlapping cutouts supplied header checks only. The 19 records represent nine images from run 756 and ten from 2141. The observational sample is conditioned on these particular galaxy-centered fields.

The decoder checks each file before interpreting its primary array as 231 by 231 big-endian floating-point values at byte offset 2,880. It keeps the central 225 by 225 pixels, including the sky and the pedestal. Splitting the result into a 9 by 9 grid of nonoverlapping 25 by 25 patches in row-major order produces 1,539 patches. A checksum on the ordered little-endian uint16 samples verifies that the field order and extraction agree with the experiment. Each patch is centered by subtracting the median at Chebyshev radius at least 9. We crop the central 13 by 13 pixels and divide by 5.930408874022408 DN.

## Render and refit

The simulator uses the independently marked Cox law at density 0.08, offspring mean 4, width factor 0.5 and exposure parameter 1,024. The zero-based field index is the row index in the manifest. In each replicate the generator draws 16 distinct patches without replacement. It applies all multipliers to the same synthetic sources, noise and patch choices.

| Sample | Replicates per cutout | Trial | Patch seed | Multipliers used for pixel checks |
|---|---:|---|---|---|
| 1101 | 16 | 16i + j | 38038 + 100i + j | 0, 1, 8, 32, 128 |
| 1201 | 8 | 8i + j | 41041 + 100i + j | 0, 32, 128 |
| 1301 | 8 | 8i + j | 43043 + 100i + j | 0, 32, 128 |

[scenes.csv](scenes.csv) contains a digest for each phase and cutout. Its input is the little-endian float32 array in replicate, multiplier, stamp and row-major pixel order. Pixels are checked before any comparison with the fitted vectors. Compiler settings can affect the last bits of rendered pixels. Use the reference build in [synthetic](../synthetic/README.md) for a strict comparison. If the digest differs, compare platform and numerical libraries before interpreting deviations.

The earlier SDSS solver in `legacy/` uses the coefficient 1,200 on the initial local width penalty. It then counts the common penalty once over the field, with up to four outer iterations and four backtracking trials. The main synthetic experiment starts with 75 per local image and also uses 1,200 per shared field. Both SDSS adaptations use only training cutouts. The robust path clips the radial displacement from the coordinate-wise median at the 90th percentile. Both paths shrink the population covariance by 10% toward its diagonal. The original far moments come from the training-only 401 fixture.

The split orders identifiers separately in each observing run and assigns A, B, C cyclically. The training, calibration and evaluation roles are ABC, BCA and CAB. Sample 1301 reuses the same sky cutouts with new injections. Use this sequence for the treatment comparison at 32 and 128.

```sh
python sdss/replay.py --field all --refit --output work/replayed.csv
python sdss/calibrate.py --phase 1201 --field all
python sdss/calibrate.py --phase 1301 --field all
python analysis/reproduce.py --output results/tables.md
```

The first three commands can take hours. They export new numerical results and compare with the frozen records in `analysis/inputs/`. For one calibration check, use `python sdss/calibrate.py --phase 1301 --field sd02 --method robust --alpha 32`. The last command always uses the archived exports. It recomputes the margins and Table 5, with explicit checks of joint success within each cutout. The initial multifactor stress sequence (1101) is supplied as rendered-image checks and archived predictions, including an earlier 40-epoch MLP. The refitting commands above cover the later cross-fitted SDSS comparisons.

See [illustrations](../illustrations/README.md) for plots and [analysis](../analysis/README.md) for column definitions and cutout weighting.
