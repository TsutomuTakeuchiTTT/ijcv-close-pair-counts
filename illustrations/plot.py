"""Reproduce the observed-background plots from numerical records and optional patches."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LEVELS = (0, 1, 8, 32, 128)
METHODS = ("baseline", "empirical", "robust")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(output / (name + ".png"), dpi=200)
    plt.close(fig)


def plot_data(output):
    rows = read(HERE / "counts_1101.csv")
    fixed = {int(r["alpha"]): r for r in read(DATA / "SDSS/group40.csv")
             if r["method"] == "pilot37_fixed" and r["evaluation_group"] == "all"}
    keys = {(r["field_name"], int(r["replicate"])) for r in rows}
    if len(rows) != 3040 or len(keys) != 304:
        raise ValueError("Unexpected number of phase 1101 records.")
    values = {}
    for alpha in LEVELS:
        for method in ("hybrid", "mlp"):
            selected = [r for r in rows if int(r["alpha"]) == alpha and r["method"] == method]
            if len(selected) != 304 or {(r["field_name"], int(r["replicate"])) for r in selected} != keys:
                raise ValueError(f"Unpaired field records for {method} at {alpha}.")
            counts = [[int(r[k]) for k in ("true_K", "count_estimate", "lower", "upper")]
                      for r in selected]
            true, point, lo, hi = np.asarray(counts).T
            coverage = np.mean((lo <= true) & (true <= hi))
            size = np.mean(hi-lo+1)
            error = np.mean(abs(point-true))
            if method == "hybrid":
                reference = [float(fixed[alpha][key]) for key in
                             ("mean_coverage", "mean_candidate_count", "mae")]
                np.testing.assert_allclose([coverage, size, error], reference, rtol=0, atol=1e-12)
            values["7", alpha, method] = (coverage, size, error, "")
    for row in read(DATA / "SDSS/injection43.csv"):
        values["S6", int(row["alpha"]), row["method"]] = tuple(
            float(row[k]) for k in ("transfer_covered", "transfer_size",
                                    "abs_K_error", "mean_abs_delta_error"))
    with (output / "plot_inputs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["figure", "alpha", "method", "coverage_fraction", "size",
                    "count_mae", "separation_mae"])
        for key, row in values.items():
            w.writerow([*key, *row])
    return values


def fig7(values, output):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4), constrained_layout=True)
    x = np.arange(len(LEVELS))
    labels = ("Empirical coverage", "Mean candidate count", r"Mean $|\widehat K-K|$")
    for i, ax in enumerate(axes):
        for method, label, color, marker in (("hybrid", "Hybrid shared-PSF", "#2166ac", "o"),
                                             ("mlp", "Shared MLP", "#b2182b", "s")):
            y = [values["7", a, method][i] for a in LEVELS]
            ax.plot(x, y, color=color, marker=marker, ms=5, lw=1.5, label=label)
        ax.set_xticks(x, LEVELS)
        ax.set(xlabel=r"SDSS background multiplier $\alpha$", ylabel=labels[i])
        ax.text(.04, .95, f"({'abc'[i]})", transform=ax.transAxes, va="top", weight="bold")
    axes[0].set_ylim(.55, 1.04)
    axes[0].axhline(.975, color=".6", ls=":", lw=1)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    axes[1].set_ylim(3.5, 12)
    save(fig, output, "Fig7_background")


def figs6(values, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    panels = [(2, r"Mean absolute error of count $K$"), (3, r"Mean absolute error of separation $\delta$"),
              (0, "Frozen-margin coverage (%)"), (1, "Frozen-margin mean candidate counts")]
    names = ("Original Hybrid", "Empirical moments", "Robust moments")
    colors = ("#3873a4", "#db9255", "#529476")
    x = np.arange(2)
    for i, (ax, (col, label)) in enumerate(zip(axes.flat, panels)):
        for j, method in enumerate(METHODS):
            y = [values["S6", a, method][col] * (100 if col == 0 else 1) for a in (32, 128)]
            ax.bar(x+(j-1)*.235, y, .235, color=colors[j], label=names[j])
        ax.set_xticks(x, ["$32$", "$128$"])
        ax.set(xlabel=r"Background multiplier $\alpha$", ylabel=label, axisbelow=True)
        ax.grid(axis="y", alpha=.2, lw=.6)
        ax.text(.025, .95, f"({'abcd'[i]})", transform=ax.transAxes, va="top",
                weight="bold", fontsize=12, bbox=dict(fc="white", ec="none", pad=1.3))
    axes[1, 0].set_ylim(0, 105)
    axes[1, 1].set_ylim(0, 18)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
               ncols=3, frameon=False)
    save(fig, output, "FigS6_fresh")


def mosaic(fig, left, values, cmap, ticks):
    # Apply identical asinh softening in detector units. The residual limits
    # are symmetric about zero and the composite limits span the actual image.
    data = np.arcsinh(values / 80.)
    low = -abs(data).max() if cmap == "coolwarm" else data.min()
    high = data.max()
    for k, stamp in enumerate(data.reshape(16, 13, 13)):
        row, col = divmod(k, 4)
        ax = fig.add_axes([left + col*49.76/758, (28.7 + (3-row)*49.76)/256, 48/758, 48/256])
        artist = ax.imshow(stamp, origin="lower", cmap=cmap, vmin=low, vmax=high,
                           interpolation="nearest")
        ax.set_axis_off()
        ax.text(.015, .99, str(k+1), transform=ax.transAxes, va="top", color="white",
                fontsize=6.5, bbox=dict(fc="#152333", ec="none", alpha=.72, pad=.45))
    cax = fig.add_axes([left+202/758, 28.7/256, 6.7/758, 197/256])
    bar = fig.colorbar(artist, cax=cax)
    bar.set_ticks(np.arcsinh(np.asarray(ticks)/80.), labels=[str(x).replace("-", "−") for x in ticks])
    bar.ax.tick_params(labelsize=7.3, length=2, width=.5, pad=2)
    bar.outline.set_linewidth(.6)


def fig8(bank, output):
    sys.path.insert(0, str(HERE.parent / "sdss"))
    from replay import inject, read_bank, vectors

    scene, residual, truth, ids = inject(read_bank(bank), 1301, 0, 0)
    example = read(DATA / "Fig8_separations.csv")
    np.testing.assert_array_equal(ids, [int(r["patch"]) for r in example])
    np.testing.assert_allclose(truth, [float(r["truth"]) for r in example], atol=1e-11, rtol=0)
    predictions = vectors("evaluation_128.csv")
    original, robust = (predictions["sd00", 0, model] for model in ("baseline", "robust"))
    for values, key in [(original, "original"), (robust, "robust")]:
        np.testing.assert_allclose(values, [float(r[key]) for r in example], atol=1e-11, rtol=0)
    result = [int(np.sum(v < .45)) for v in (truth, original, robust)]
    if result != [7, 9, 8]:
        raise ValueError(f"Unexpected counts {result}")
    print("Figure 8, truth, original and robust counts", *result)

    fig = plt.figure(figsize=(758/72, 256/72))
    background = 128*residual
    mosaic(fig, 2/758, background, "coolwarm", [-400, -200, -80, 0, 80, 200, 400])
    mosaic(fig, 256/758, scene+background, "magma", [-300, 0, 200, 1000, 5000, 15000])
    for tag, pos in zip("abc", (2, 256, 514)):
        fig.text(pos/758, .94, f"({tag})", weight="bold", va="center")

    ax = fig.add_axes([542/758, 28.7/256, 212/758, 197/256])
    y = np.arange(1, 17)
    ax.set(ylim=(16.5, .5), xlim=(.29, .53), yticks=y)
    ax.set_xlabel("Separation / reference FWHM", fontsize=9, labelpad=1.6)
    ax.grid(axis="y", color="#c7d1df", lw=.55)
    ax.axvspan(.29, .45, color="#ecf4f5", zorder=1.6)
    ax.axvline(.45, ls=(0, (2, 2)), color="#112d46", lw=.8)
    ax.plot(truth, y, "|", ms=9, color="#192f47", label="Truth")
    ax.plot(original, y-.18, "o", ms=2.4, color="#c3540b", label="Original")
    ax.plot(robust, y+.18, "D", ms=2.4, color="#00796f", label="Robust")
    ax.tick_params(labelsize=8, width=.6)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(.6)
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.057), ncols=3, frameon=False,
              fontsize=8.5, handlelength=1, handletextpad=.3, columnspacing=.95)
    save(fig, output, "Fig8_injection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    parser.add_argument("--bank", type=Path, help="Verified SDSS patch bank for Fig. 8")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = plot_data(args.output)
    fig7(data, args.output)
    figs6(data, args.output)
    if args.bank:
        fig8(args.bank, args.output)
    print("Saved figures and numerical inputs in", args.output)

