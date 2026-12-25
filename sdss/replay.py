"""Regenerate the SDSS injections and optionally rerun the four-iteration fitter."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from patches import FIELDS, normalize, read_bank, split

HERE = Path(__file__).resolve().parent
SYNTHETIC = HERE.parent / "synthetic"
INPUTS = HERE.parent / "analysis/inputs"
REF = SYNTHETIC / "d1/p75/reference33"
sys.path[:0] = [str(HERE / "legacy"), str(REF), str(REF / "reference32"),
                str(REF / "reference32/reference31")]
import background33
import field33
import gls32
import hybrid33
import survey31

if field33.ETA_PRECISION != 1200 or Path(hybrid33.__file__).parent != HERE / "legacy":
    raise RuntimeError("SDSS injections use the earlier local prior.")
FOLDS = (("F1", "A", "B", "C"), ("F2", "B", "C", "A"), ("F3", "C", "A", "B"))
METHODS = ("baseline", "empirical", "robust")
COLS = [f"d{k:02d}" for k in range(1, 17)]
AMPLITUDE = 576.386441052055 * np.sqrt(2 * 1024.) / 1.3


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def inject(bank, phase, field, replicate):
    count, seed = {1101: (16, 38038), 1201: (8, 41041), 1301: (8, 43043)}[phase]
    if not 0 <= replicate < count:
        raise ValueError("Invalid injection index.")
    trial = count * field + replicate
    args, info, _ = survey31.inputs(phase, trial, 1, 4, False)
    scene = gls32.render(args, .5, 1024)[:, 1]
    ids = np.random.default_rng(seed + 100 * field + replicate).choice(81, 16, replace=False)
    residual = normalize(bank[field, ids])
    return scene, residual, info["delta"], ids


def moments(x, method):
    if method == "robust":
        flat = x.reshape(-1, 169)
        center = np.median(flat, axis=0)
        diff = flat - center
        lengths = np.linalg.norm(diff, axis=1)
        r = np.quantile(lengths, .9, method="linear")
        factor = np.ones_like(lengths)
        factor[lengths > r] = r / lengths[lengths > r]
        y = center + factor[:, None] * diff
        mu = y.mean(axis=0)
        residual = y - mu
        cov = residual.T @ residual / len(y)
    elif method == "empirical":
        mu = x.mean(axis=1).mean(axis=0)
        residual = x - mu
        cov = np.einsum("fnp,fnq->pq", residual, residual, optimize=True) / (len(x) * 81)
    else:
        raise ValueError(method)
    cov = (cov + cov.T) * .5
    return mu, .9 * cov + .1 * np.diag(np.diag(cov))


def model_file(directory, bank, training, method, alpha):
    path = directory / f"{method}-{training}-{alpha}.npz"
    if path.exists():
        return path
    with np.load(SYNTHETIC / "fixtures/background401.npz", allow_pickle=False) as z:
        mu, lower = z["mean"][1].copy(), z["lower"][1]
    cov = np.zeros((169, 169))
    cov[np.tril_indices(169)] = lower
    cov += np.tril(cov, -1).T
    if method != "baseline":
        mean, scatter = moments(normalize(bank[split()[training]]), method)
        mu += alpha * mean / AMPLITUDE
        cov += alpha**2 * scatter / (AMPLITUDE * AMPLITUDE)
    np.savez(path, widths=[.5], laws=["far_R3"],
             pooled_mean=mu[None, None], pooled_cov=cov[None, None])
    return path


def fit(image, path):
    # The shared optimizer queries the model again during each profile step.
    # Keep its route fixed for the entire fit. Use one process per concurrent job.
    original = hybrid33.model

    def route(w=.5, E=1024, radius=3., model_path=None):
        return original(float(w), float(E), float(radius), str(path))

    hybrid33.model = route
    try:
        result, _, info = field33.fit_shared(
            image, .5, 1024, family="hybrid", radius=3., nmax=8, starts=4,
            local_steps=36, refit_steps=24, max_outer=4, max_backtrack=4,
            max_eta_step=.03, eta_tolerance=2.e-5)
        return result[:, 0].copy(), info["status"]
    finally:
        hybrid33.model = original


def vectors(path):
    return {(r["field_name"], int(r["replicate"]), r.get("method")):
            np.array([float(r[c]) for c in COLS]) for r in rows(INPUTS / path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("work/sdss/patches.npz"))
    parser.add_argument("--field", default="sd03", choices=[r["id"] for r in FIELDS] + ["all"])
    parser.add_argument("--phase", type=int, default=1301, choices=[1101, 1201, 1301])
    parser.add_argument("--refit", action="store_true", help="Fit all eight replicates of each evaluation cutout.")
    parser.add_argument("--one", action="store_true", help="Fit only replicate zero at multiplier 32.")
    parser.add_argument("--output", type=Path, default=Path("work/replayed.csv"))
    a = parser.parse_args()
    if a.phase != 1301 and (a.refit or a.one):
        parser.error("The comparison with fitted vectors uses phase 1301.")
    bank = read_bank(a.bank)
    groups = split()
    truth = vectors("truth.csv")
    estimates = {m: vectors(f"evaluation_{m}.csv") for m in (32, 128)}
    hashes = {(int(r["phase"]), r["field"]): r["sha256"] for r in rows(HERE / "scenes.csv")}
    result, largest = [], 0.
    alphas = (0, 1, 8, 32, 128) if a.phase == 1101 else (0, 32, 128)
    with TemporaryDirectory() as td:
        for idx, row in enumerate(FIELDS):
            name = row["id"]
            if a.field not in (name, "all"):
                continue
            fold, train, _, _ = next(f for f in FOLDS if idx in groups[f[3]])
            dig = hashlib.sha256()
            for j in range(16 if a.phase == 1101 else 8):
                scene, bg, delta, ids = inject(bank, a.phase, idx, j)
                if a.phase == 1301:
                    np.testing.assert_allclose(delta, truth[name, j, None], atol=1e-12, rtol=0)
                for scale in alphas:
                    image = (scene + scale * bg).astype("<f4")
                    dig.update(image.tobytes())
                    if not (a.one or a.refit) or scale == 0 or (a.one and (j or scale != 32)):
                        continue
                    for method in METHODS:
                        path = model_file(Path(td), bank, train, method, scale)
                        predicted, status = fit(image, path)
                        expected = estimates[scale][name, j, method]
                        err = float(np.max(np.abs(predicted - expected)))
                        largest = max(err, largest)
                        result.append([fold, name, j, scale, method, status, *predicted])
            if dig.hexdigest() != hashes[a.phase, name]:
                raise ValueError(f"Different rendered pixels for phase {a.phase}, {name}.")
            print(a.phase, name, fold, "pixels verified")
    if result:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["fold", "field_name", "replicate", "alpha", "method", "status", *COLS])
            writer.writerows(result)
        print(len(result), "fits. Maximum absolute separation difference", largest)
        if not np.isfinite(largest) or largest > 1e-6:
            raise RuntimeError("Check the exported fits for numerical drift from the archived solver.")


if __name__ == "__main__":
    main()
