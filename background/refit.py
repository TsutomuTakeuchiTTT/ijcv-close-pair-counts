"""Regenerate the full-background crossing with the shared Gaussian solver."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic/d1/p75/reference33/reference32"))
import background32 as bg
import gls32 as gls
from survey31 import inputs
from evaluate import CELLS, LAWS, summarize, report


def train(out, jobs):
    """Keep sums and cross-products from the original 32-trial training chunks."""
    keys = [(201, d, m, i, 32) for d in (0, 1) for m in (0, 4) for i in range(0, 512, 32)]
    sums = np.zeros((6, 2, 169))
    cross = np.zeros((6, 2, 169, 169))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for key, s, ss, *_ in pool.map(bg.chunk, keys):
            _, d, m, start, _ = key
            for v in range(len(s)):
                i = bg.POPS.index((d, m, v))
                sums[i] += s[v, 0]
                cross[i] += ss[v, 0]
            if start == 480:
                print(f"Completed training at density index {d}, offspring mean {m}.", flush=True)
    mean = sums / 8192
    outer = mean[..., None] * mean[..., None, :]
    cov = cross / 8192 - outer
    pooled = mean.mean(0)
    pooled_cov = (cov + outer).mean(0) - pooled[..., None] * pooled[..., None, :]
    np.savez_compressed(out, widths=[.5], laws=["selected", "random_position"],
                        mean=mean, pooled_mean=pooled[None], pooled_cov=pooled_cov[None])
    for law, means in zip(LAWS, mean):
        print(law, "total R, S", *means[::-1].sum(-1), "center R, S", *means[::-1, 84])
    print("All laws, R and S", pooled[::-1].sum(-1), pooled[::-1, 84])


def init_metrics(path):
    global metrics
    metrics = {k: bg.metric(path, .5, 1024, law=law)
               for k, law in [("R", "random_position"), ("S", "selected")]}


def fit(image, cell):
    """Letter 1 controls the background mean and letter 2 the precision."""
    m, c = [metrics[k] for k in cell]
    mean = np.stack([m["mean"]] * 3)
    precision = np.stack([c["precision"]] * 3)
    offset = np.zeros(3)
    index = np.ascontiguousarray(c["index"], dtype=np.int32)
    result, params = np.empty((16, 3)), np.empty((16, 7))
    gls.library().gls32_fit(16, .5, 1024., gls.ptr(image), 169, gls.ptr(index),
                            gls.ptr(mean), gls.ptr(precision), gls.ptr(offset),
                            2, 28, gls.ptr(result), gls.ptr(params))
    assert np.isfinite(result).all() and np.isfinite(params).all()
    return result[:, 0]


def field(key):
    phase, law, trial = key
    args, truth, _ = inputs(phase, trial, *bg.POPS[law])
    pixels = np.ascontiguousarray(gls.render(args)[:, 1])
    return truth["delta"], np.array([fit(pixels, c) for c in CELLS])


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["train", "check-fit", "fit"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "build/background")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    bank = args.output / "bank201.npz"
    if args.step == "train":
        train(bank, args.workers)
        return
    if not bank.exists():
        parser.error("Generate training bank 201 first with train.")
    if args.step == "check-fit":
        init_metrics(bank)
        results = []
        for phase in (301, 302):
            y, x = field((phase, 0, 0))
            results.append([(y < .45).sum(), *(x < .45).sum(-1)])
        reference = np.loadtxt(Path(__file__).with_name("example_counts.csv"),
                               skiprows=1, delimiter=",")[:, 1:]
        np.testing.assert_array_equal(results, reference)
        print("Verified P04 trial 0 truth and both matched and crossed counts in 301 and 302.")
        return

    phases = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_metrics, initargs=(bank,)) as pool:
        for phase in (301, 302):
            ys = np.empty((6, 2048, 16))
            xs = np.empty((6, 2048, 4, 16))
            for law in range(6):
                keys = [(phase, law, t) for t in range(2048)]
                for t, result in enumerate(pool.map(field, keys)):
                    ys[law, t], xs[law, t] = result
                print(phase, LAWS[law], "complete", flush=True)
            phases.extend([ys, xs])
    rows = summarize(*phases)
    report(rows, check=False)
    from evaluate import save
    save(rows, args.output / "field_sums.csv")


if __name__ == "__main__":
    run()
