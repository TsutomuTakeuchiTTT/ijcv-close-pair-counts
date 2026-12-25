"""Independent trial-level checks from integer predictions of the published runs."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parent
LAWS = ("P04", "I04", "C04", "P08", "I08", "C08")
PERCENT = (100, 99, 95, 90, 75, 50, 0)
N = 256


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_counts():
    rows = read(ROOT / "field_counts.csv")
    rows.sort(key=lambda r: (int(r["trial"]), LAWS.index(r["law"])))
    assert [(int(r["trial"]), r["law"]) for r in rows] == [
        (t, law) for t in range(N) for law in LAWS
    ]
    table = {}
    for key in rows[0]:
        if key in ("trial", "law"):
            continue
        col = np.array([int(row[key]) for row in rows]).reshape(N, len(LAWS))
        assert np.all((0 <= col) & (col <= 16))
        table[key] = col
    return table


def bounds(d, multiplicity=1):
    radius = student.isf(.025 / multiplicity, N - 1) * d.std(ddof=1) / np.sqrt(N)
    return d.mean() + np.array([-radius, radius])


def compare(row, columns, values):
    reference = [float(row[c]) for c in columns.split()]
    np.testing.assert_allclose(values, reference, rtol=0, atol=2e-12)


def verify():
    counts = load_counts()
    data = ROOT.parent / "data"
    losses = {k: abs(v - counts[k[0] + "_truth"]) for k, v in counts.items()}
    rr, rs, sr, ss = [losses["B_" + key] for key in
                      ("random_refined", "random_shared", "selected_refined", "selected_shared")]
    contrasts = {
        "B_shared": ss - rs, "B_refined": sr - rr,
        "PSF_selected": ss - sr, "PSF_random": rs - rr,
        "interaction": (ss - sr) - (rs - rr), "combined": ss - rr,
    }
    draws = np.random.default_rng(2201256).integers(0, N, size=(20000, N))
    b = {r["contrast"]: r for r in read(data / "B/contrasts.csv") if r["group"] == "all"}
    assert set(b) == set(contrasts)
    for name, diff in contrasts.items():
        d = diff.mean(axis=1)
        compare(b[name], "difference lo hi", [d.mean(), *bounds(d)])
        compare(b[name], "boot_lo boot_hi", np.quantile(d[draws].mean(1), [.025, .975]))
        print(f"2201 {name:<16} {d.mean():+.6f} [{bounds(d)[0]:+.6f}, {bounds(d)[1]:+.6f}]")

    a = read(data / "A/IJCV_A_2202_summary.csv")
    assert tuple(round(100 * float(row["rho"])) for row in a) == PERCENT
    draws = np.random.default_rng(2202256).integers(0, N, size=(20000, N))
    for row, percent in zip(a, PERCENT):
        group = {k: losses[f"A{percent}_{k}"] for k in ("local", "refined", "shared", "known")}
        for method, errors in group.items():
            compare(row, method + "_mae", [errors.mean()])
        diff = group["shared"] - group["refined"]
        d = diff.mean(axis=1)
        compare(row, "delta ci_low ci_high", [d.mean(), *bounds(d)])
        compare(row, "ci_low_13 ci_high_13", bounds(d, 13))
        if row["grid"] == "main":
            compare(row, "ci_low_7 ci_high_7", bounds(d, 7))
        compare(row, "bootstrap_low bootstrap_high", np.quantile(d[draws].mean(1), [.025, .975]))
        if percent == 100:
            common = d
        else:
            change = d - common
            compare(row, "from_common from_common_low from_common_high", [change.mean(), *bounds(change)])
        print(f"2202 rho={percent/100:.2f} ({row['grid']}) {d.mean():+.6f} "
              f"[{bounds(d)[0]:+.6f}, {bounds(d)[1]:+.6f}]")
    print("Both samples passed. Each interval uses 256 paired trial summaries.")


if __name__ == "__main__":
    verify()
