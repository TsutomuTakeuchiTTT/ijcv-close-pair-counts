"""Compute Supplementary Table S1 and the Gaussian comparison in Section 5.1."""
import csv
from pathlib import Path

import numpy as np

CELLS = ("RR", "SR", "RS", "SS")
LAWS = ("P04", "I04", "C04", "P08", "I08", "C08")
CUT = .45
RANK = 1982


def score(y, x):
    """Smallest margin that includes the true count. Handle zero and sixteen."""
    z = np.sort(x, axis=-1)
    k = (y < CUT).sum(-1)[:, :, None]
    edge = np.zeros(z.shape[:-1] + (1,))
    lower = np.concatenate([edge, z - CUT], axis=-1)
    upper = np.concatenate([CUT - z, edge], axis=-1)
    return np.take_along_axis(np.maximum(lower, upper), k[..., None], axis=-1)[..., 0]


def summarize(truth301, fit301, truth302, fit302):
    """Input axes are law, trial, optional factorial cell, and pair."""
    for targets, fits in ((truth301, fit301), (truth302, fit302)):
        assert targets.shape == (6, 2048, 16) and fits.shape == (6, 2048, 4, 16)
        assert np.isfinite(fits).all() and np.isfinite(targets).all()
    scores = score(truth301, fit301)
    quantiles = np.sort(scores, axis=1)[:, RANK - 1]
    margins = quantiles.max(0)
    truth = (truth302 < CUT).sum(-1)[:, :, None]
    errors = (fit302 < CUT).sum(-1) - truth
    differences = fit302 - CUT
    lo = (differences < -margins[:, None]).sum(-1)
    hi = (differences <= margins[:, None]).sum(-1)
    covered = (lo <= truth) & (truth <= hi)
    assert np.array_equal(covered, score(truth302, fit302) <= margins)
    rows = []
    for i, law in enumerate(LAWS):
        for j, cell in enumerate(CELLS):
            q = quantiles[i, j]
            s = scores[i, :, j]
            error = errors[i, :, j]
            rows.append(dict(law=law, cell=cell, rank_value=q, below=(s < q).sum(),
                             at_or_below=(s <= q).sum(), fields=len(error),
                             absolute_error=abs(error).sum(), signed_error=error.sum(),
                             total_size=(hi[i, :, j] - lo[i, :, j] + 1).sum(),
                             covered=covered[i, :, j].sum()))
    return rows


def save(rows, target):
    with target.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def report(rows, check=True):
    assert [(r["law"], r["cell"]) for r in rows] == [(law, cell) for law in LAWS for cell in CELLS]
    assert all(int(r["below"]) < RANK <= int(r["at_or_below"]) <= 2048 for r in rows)
    assert all(int(r["fields"]) == 2048 for r in rows)
    published = {
        "RR": (0.043931, 1.7847, -0.4150, 11.261, 98.07),
        "SR": (0.042617, 1.7853, -0.2699, 11.184, 98.15),
        "RS": (0.113754, 6.8872, -6.8870, 13.668, 98.10),
        "SS": (0.021429, 1.0789, -0.2983, 7.574, 97.62),
    }
    values = {}
    print("Cell    Margin      MAE       Bias      Size   Coverage (%)")
    for cell in CELLS:
        subset = [r for r in rows if r["cell"] == cell]
        L = max(float(r["rank_value"]) for r in subset)
        values[cell] = np.array([[int(r[k]) for k in ("absolute_error", "signed_error",
                                                        "total_size", "covered")] for r in subset])
        means = values[cell].sum(0) / (6 * 2048)
        means[-1] *= 100
        if check:
            rounded = tuple(round(float(value), digits) for value, digits in
                            zip((L, *means), (6, 4, 4, 3, 2)))
            assert rounded == published[cell], (cell, rounded)
        print(f"{cell:4}  {L:.6f}   {means[0]:.4f}   {means[1]:+.4f}   {means[2]:7.3f}   {means[3]:.2f}")
    print("Law     Size RR   Size SS   Reduction   Coverage RR, SS (%)")
    rr, ss = values["RR"] / 2048, values["SS"] / 2048
    drops = rr[:, 2] - ss[:, 2]
    for law, r, s, drop in zip(LAWS, rr, ss, drops):
        print(f"{law:4}    {r[2]:7.3f}   {s[2]:7.3f}     {drop:.3f}       {100*r[3]:.2f}   {100*s[3]:.2f}")
    if check:
        intervals = [100 * x for x in (rr[:, 3].min(), rr[:, 3].max(), ss[:, 3].min(), ss[:, 3].max())]
        assert [round(v, 2) for v in intervals] == [96.63, 99.41, 96.53, 98.34]
        assert [round(v, 3) for v in (drops.min(), drops.max())] == [3.226, 4.222]


if __name__ == "__main__":
    with Path(__file__).with_name("training201.csv").open() as stream:
        training = list(csv.DictReader(stream))
    assert tuple(r["law"] for r in training) == LAWS
    m = np.array([[float(r[k]) for k in ("total_R", "total_S", "central_R", "central_S")]
                  for r in training])
    assert np.all(m[:, 2] > m[:, 3])
    avg = m.mean(0)
    assert [round(x, p) for x, p in zip(avg, (4, 4, 5, 5))] == [6.5971, 6.5984, .03888, .00445]
    print("Bank 201, R and S. Total:", avg[:2], "Central pixel:", avg[2:])
    with Path(__file__).with_name("field_sums.csv").open() as stream:
        report(list(csv.DictReader(stream)))
