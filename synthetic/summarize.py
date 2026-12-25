"""Calibrate on 2101 and evaluate on 2102 and 2103 with the frozen paired protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import t, ttest_rel

from d1 import calibration as ca

root = Path(__file__).resolve().parent
spec = json.loads((root / "SC_D1.json").read_text())
laws = ["low_Poisson", "low_Cox_independent", "low_Cox_coupled",
        "high_Poisson", "high_Cox_independent", "high_Cox_coupled"]
methods = spec["channels"] + ["constant8", "MLP36_extended", "DeepSets"]
groups = [("all", slice(None))] + [(label, slice(i, i + 1)) for i, label in enumerate(laws)]
order = spec["calibration"]["constructions"] + spec["auxiliary"]
spec_hash = hashlib.sha256((root / "SC_D1.json").read_bytes()).hexdigest()
lock_hash = hashlib.sha256((root / "ij/C4_lock.json").read_bytes()).hexdigest()


def read_bank(directory, phase, seen, backgrounds):
    n = spec["phases"][str(phase)]
    folder = directory / "bank" / str(phase)
    paths = sorted(folder.glob("*.npz"))
    assert paths == [folder / f"{i:04}.npz" for i in range(n)], f"Incomplete phase {phase}"
    rows = []
    numeric = ("pred", "eta", "truth", "eta0", "probs", "timing", "shared", "budget", "net_sec")
    for i, path in enumerate(paths):
        with np.load(path) as z:
            a = dict(z)
        assert a["phase"] == phase and a["trial"] == i
        assert a["spec"] == spec_hash and a["lock"] == lock_hash
        backgrounds.add(str(a.get("background", "original")))
        assert len(backgrounds) == 1, "Mixture of background training banks"
        assert all(np.isfinite(a[k]).all() for k in numeric)
        assert a["pred"].shape == a["eta"].shape == (6, 6, 16)
        assert a["probs"].shape == (6, 2, 16) and a["truth"].shape == (6, 16)
        assert ((a["probs"] >= 0) & (a["probs"] <= 1)).all()
        assert len(set(a["eta0"])) == 1
        shared, budget = a["shared"], a["budget"]
        np.testing.assert_equal(shared[..., 2], budget[..., 0])
        np.testing.assert_equal(budget[..., 0], budget[..., 1])
        assert (budget[..., 3] == 24).all() and (shared[..., 3] <= 16).all()
        assert (budget[..., 2] == 48 * budget[..., 1]).all()
        rows.append(a)
    data = {k: np.stack([x[k] for x in rows], axis=1) for k in (*numeric, "pixel_hash")}
    hashes = set(data["pixel_hash"].flat)
    assert len(hashes) == 6 * n and not hashes.intersection(seen)
    seen.update(hashes)
    for k in (1, 4):
        np.testing.assert_allclose(data["truth"][k], data["truth"][k+1], atol=1e-12, rtol=0)
    print(f"Validated {n} trials from sample {phase}", flush=True)
    return data


def counts_of(z):
    truth = (z["truth"] < .45).sum(-1)
    methods = np.concatenate(((z["pred"] < .45).sum(-1),
                              np.full_like(truth[..., None], 8),
                              np.floor(z["probs"].sum(-1) + .5).astype(int)), axis=-1)
    return truth, methods


def scores_of(z):
    x, y = z["pred"], z["truth"]
    n = x.shape[1]
    # The original SC-D1 function checks the exact calibration dimensions.
    if n == 512:
        physical = ca.scores(np.tile(x, (1, 2, 1, 1)), np.tile(y, (1, 2, 1)))[:, :n]
    else:
        physical = ca.scores(x, y)
    truth, counts = counts_of(z)
    extra = np.abs(counts[..., [5, 7, 8]] - truth[..., None])
    return np.concatenate([physical, extra], axis=-1)


def calibrate(z, out):
    scores = scores_of(z)
    assert scores.shape == (6, 1024, 16)
    rank = spec["calibration"]["rank"]
    by_law = np.sort(scores, axis=1)[:, rank-1]
    np.testing.assert_equal(by_law, np.partition(scores, rank-1, axis=1)[:, rank-1])
    margins = dict(phase=2101, n=1024, rank=rank, laws=spec["laws"], order=order,
                   rank_by_law=by_law.tolist(), common=by_law.max(0).tolist(),
                   pixel_manifest=hashlib.sha256(z["pixel_hash"].astype("S64").tobytes()).hexdigest(),
                   weights=lock_hash)
    (out / "margins.json").write_text(json.dumps(margins, indent=2))
    reference = json.loads((root / "reference_margins.json").read_text())
    print("Maximum common-margin drift:", abs(by_law.max(0) - reference["common"]).max())
    return by_law.max(0)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate(z, phase, out, margins):
    def write(name, rows):
        write_csv(out / f"IJCV_{phase}_{name}.csv", rows)

    x, y, p, eta, eta0, sd, tm = [z[k] for k in ("pred", "truth", "probs", "eta", "eta0", "shared", "timing")]
    n = y.shape[1]
    k, counts = counts_of(z)
    write("counts", [dict(trial=i, law=l, truth=k[l,i], refined=counts[l,i,4], shared=counts[l,i,5])
                     for i in range(n) for l in range(6)])
    e = counts - k[..., None]
    ae = abs(e)
    D = ae[..., 5] - ae[..., 4]
    primary, method_results, sets, diag = [], [], [], []
    for label, g in groups:
        d = D[g]
        v = d.mean(0)
        r, s = ae[g, :, 4], ae[g, :, 5]
        se = v.std(ddof=1) / np.sqrt(n)
        lo, hi = v.mean() + t.ppf([.025, .975], n-1)*se
        if label == "all":
            a, b, c = ca.paired_mae(x, y)
            np.testing.assert_allclose([a,b,*c], [v.mean(),se,lo,hi], atol=1.e-14)
            ci = ttest_rel(s.mean(0), r.mean(0)).confidence_interval()
            np.testing.assert_allclose(ci, [lo, hi], atol=1.e-14)
        primary.append(dict(law=label, fields=d.size, trials=n, refined=r.mean(), shared=s.mean(),
                            difference=v.mean(), se=se, lower=lo, upper=hi,
                            reduction_pct=-100*v.mean()/r.mean(), better=(d<0).sum(),
                            tie=(d==0).sum(), worse=(d>0).sum()))
        for j, name in enumerate(methods):
            row = dict(law=label, method=name, mae=ae[g,:,j].mean(), bias=e[g,:,j].mean(),
                       exact=(e[g,:,j]==0).mean(), separation_mae="", field_eta_rmse="",
                       stamp_eta_rmse="", fp="", fn="", cancelled_pairs="", seconds_standalone="")
            if j < 6:
                u, a, gt, v = x[g,:,j], eta[g,:,j], y[g], eta0[g]
                fp = ((u<.45) & (gt>=.45)).sum(-1)
                fn = ((u>=.45) & (gt<.45)).sum(-1)
                np.testing.assert_array_equal(fp - fn, e[g,:,j])
                base = j - j%3
                sec = tm[g,:,base].copy()
                if j%3:
                    sec += tm[g,:,base+2]
                if j%3 == 1:
                    sec += tm[g,:,base+1]
                row.update(separation_mae=abs(u-gt).mean(),
                           field_eta_rmse=np.sqrt(((a.mean(-1)-v)**2).mean()),
                           stamp_eta_rmse=np.sqrt(((a-v[...,None])**2).mean()),
                           fp=fp.sum(), fn=fn.sum(), cancelled_pairs=np.minimum(fp,fn).sum(),
                           seconds_standalone=sec.mean())
            method_results.append(row)
        for i, fam in enumerate(["Gaussian", "Hybrid"]):
            a = sd[g,:,i]
            st = np.bincount(a[...,4].astype(int).ravel(), minlength=5)
            assert len(st) == 5
            diag.append(dict(law=label, family=fam, mean_calls=a[...,2].mean(),
                             max_calls=a[...,2].max(), mean_steps=a[...,3].mean(), limit=st[0],
                             step_small=st[1], gain_small=st[2], no_descent=st[3],
                             invalid_curvature=st[4], seconds_both_networks=z["net_sec"][g].mean()))
    write("trials", [dict(trial=i, **dict(zip(laws,D[:,i])), mean_difference=D[:,i].mean()) for i in range(n)])
    score = scores_of(z)
    for j, key in enumerate(order):
        parts = []
        for tau in (spec["thresholds"] if 6 <= j < 12 else [.45]):
            target = (y < tau).sum(-1)
            if j < 12:
                lo, hi = ca.bounds(x[:,:,j%6], tau, margins[j])
            else:
                center = counts[:,:,[6,5,7,8][j-12]]
                lo = np.maximum(0, center - int(margins[j]))
                hi = np.minimum(16, center + int(margins[j]))
            parts.append((tau, (lo<=target) & (target<=hi), hi-lo+1))
        joint = np.logical_and.reduce([u for _,u,_ in parts])
        np.testing.assert_equal(joint, score[:,:,j] <= margins[j])
        for tau, hit, size in parts:
            for label, g in groups:
                h = np.bincount(size[g].ravel(), minlength=18)
                assert h[0] == 0 and len(h) == 18
                sets.append(dict(law=label, procedure=key, margin=margins[j], tau=tau,
                                 fields=hit[g].size, component_hits=hit[g].sum(),
                                 component_coverage=hit[g].mean(), all_threshold_hits=joint[g].sum(),
                                 coverage=joint[g].mean(), mean_size=size[g].mean(),
                                 full_rate=h[17]/hit[g].size, **{f"n{i}":h[i] for i in range(1,18)}))
    for name, rows in (("primary",primary), ("methods",method_results), ("sets",sets), ("solver",diag)):
        write(name, rows)
    print(phase, "shared minus refined", primary[0]["difference"], "95% CI",
          primary[0]["lower"], primary[0]["upper"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "artifacts")
    parser.add_argument("--through", type=int, choices=[2101,2102,2103], default=2103)
    args = parser.parse_args()
    seen, backgrounds = set(), set()
    for phase_id in range(2101, args.through+1):
        data = read_bank(args.out, phase_id, seen, backgrounds)
        if phase_id == 2101:
            L = calibrate(data, args.out)
        else:
            evaluate(data, phase_id, args.out, L)
