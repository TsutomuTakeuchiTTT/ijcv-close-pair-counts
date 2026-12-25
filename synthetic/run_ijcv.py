"""Render and fit paired six-law trials. Run from a Linux checkout with Python 3.12."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / sub) for sub in ("d1/p75", "ij", "d1")]
import survey34 as sv
import controls34 as ct
import field33 as ff
import inference as nn

if not __debug__:
    raise RuntimeError("The frozen fitters require Python assertions. Remove -O or PYTHONOPTIMIZE.")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


spec = json.loads((root / "SC_D1.json").read_text())
lock = json.loads((root / "ij/C4_lock.json").read_text())
assert spec["seed"] == sv.SEED and ct.CHANNELS == spec["channels"]
assert ff.ETA_PRECISION == 75 and ff.FIELD_PRECISION == 1200
cfg = spec["fit_config"]
SPEC_HASH = sha(root / "SC_D1.json")
LOCK_HASH = sha(root / "ij/C4_lock.json")
MODEL = root / "d1/p75/reference33/study/background33_phase401.npz"
models = [nn.loadmodel(root / "ij" / lock[name]) for name in spec["auxiliary"][1:]]


def verify():
    """Verify the distributed files against the historical locks, excluding regenerated data."""
    for directory, catalog in ((root / "d1/p75", spec["frozen_inputs"]),
                               (root / "ij", lock["sha256"])):
        for key, digest in catalog.items():
            path = directory / key
            if path.exists() and "study" not in path.parts[len(directory.parts):]:
                assert sha(path) == digest, f"Changed frozen file: {key}. Check Git line endings."
    for key in spec["auxiliary"][1:]:
        assert sha(root / "ij" / lock[key]) == lock["sha256"][lock[key]]


def render(phase, trial, law_index, geometry=None):
    di, mu, coupled = spec["laws"][law_index]
    if geometry is None:
        geometry = sv.geometry(phase, trial, di, mu)
    args, info, _ = sv.inputs(phase, trial, di, mu, bool(coupled), geometry)
    pixels = np.ascontiguousarray(sv.render(args, *spec["settings"])[:, 1]).reshape(16, 169)
    return pixels, info, args[0][0, 5]


def fit_field(pixels):
    start = time.perf_counter()
    probs = np.array([nn.predict(m, pixels[None])[0] for m in models])
    elapsed = time.perf_counter() - start
    raw, _, shared, budget, timing, _ = ct.predict_all(pixels, cfg, *spec["settings"])
    assert np.array_equal(shared[:, 2], budget[:, 1])
    assert all(np.isfinite(w).all() for w in (pixels, raw, shared, budget, timing, probs))
    return dict(pred=raw[:, :, 0].T, eta=raw[:, :, 5].T, probs=probs, shared=shared,
                budget=budget, timing=timing, net_sec=elapsed)


def trial(key):
    phase, index, folder, background = key
    path = folder / f"{index:04}.npz"
    if path.exists():
        with np.load(path) as q:
            assert q["trial"] == index and q["phase"] == phase and q["pred"].shape == (6, 6, 16)
            assert q["spec"] == SPEC_HASH and q["lock"] == LOCK_HASH
            assert q["background"] == background, "Use a fresh output folder for a different bank."
            assert np.isfinite(q["pred"]).all()
        return "cached"
    fields, geometries = [], {}
    for j, (di, mu, _) in enumerate(spec["laws"]):
        if (di, mu) not in geometries:
            geometries[di, mu] = sv.geometry(phase, index, di, mu)
        pixels, info, eta0 = render(phase, index, j, geometries[di, mu])
        result = fit_field(pixels)
        result.update(truth=info["delta"], eta0=eta0,
                      pixel_hash=hashlib.sha256(pixels.tobytes()).hexdigest())
        fields.append(result)
    arrays = {k: np.stack([f[k] for f in fields]) for k in fields[0]}
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as file:
        np.savez_compressed(file, trial=index, phase=phase, spec=SPEC_HASH, lock=LOCK_HASH,
                            background=background, **arrays)
    tmp.replace(path)
    return "new"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", type=int, choices=(2101, 2102, 2103))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=root / "artifacts")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, help="Exclusive upper bound, defaults to the whole sample")
    a = p.parse_args()
    n = spec["phases"][str(a.phase)]
    stop = n if a.stop is None else a.stop
    if not (0 <= a.start < stop <= n and a.workers >= 1):
        p.error("Require 0 <= start < stop <= phase size and a positive number of workers")
    verify()
    if not MODEL.exists():
        p.error("Run make bank first.")
    with np.load(MODEL) as model:
        assert int(model["phase"]) == 401 and int(model["n_fields"]) == 512
    folder = a.out / "bank" / str(a.phase)
    folder.mkdir(parents=True, exist_ok=True)
    background = sha(MODEL)
    jobs = [(a.phase, i, folder, background) for i in range(a.start, stop)]
    ct.warm_models(cfg)
    start = time.monotonic()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, status in enumerate(pool.imap_unordered(trial, jobs), 1):
            if i < 5 or i % 16 == 0 or i == len(jobs):
                print(a.phase, i, "/", len(jobs), status, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main()
