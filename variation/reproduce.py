"""Reproduce samples 2201 and 2202. Run from any directory with Python 3.12."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
SYNTHETIC = ROOT / "synthetic"
DEFAULT = ROOT / "build" / "variation"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def stage(out):
    """Stage the original per-experiment layout apart from versioned files."""
    marker = out / ".ijcv-variation"
    if out.exists() and any(out.iterdir()) and not marker.is_file():
        raise SystemExit(f"Choose an empty output directory or a previous run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    marker.touch()
    for exp in ("expA", "expB"):
        (out / exp).mkdir(exist_ok=True)
        for item in (SOURCE / exp).iterdir():
            if item.suffix in (".json", ".py"):
                (out / exp / item.name).write_bytes(item.read_bytes().replace(b"\r\n", b"\n"))
    for src, dst in ((SYNTHETIC / "SC_D1.json", out / "SC_D1.json"),
                     (ROOT / "data/D2/margins.json", out / "expA/IJCV_2101_margins.json")):
        dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))


def run(out, *args):
    env = dict(os.environ, PYTHONPATH=str(SOURCE))
    print("+", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=out, env=env, check=True)


def smoke():
    """Check the actual C08 trial-zero fields used for supplementary examples."""
    import numpy as np
    from check_counts import load_counts, PERCENT, verify
    from expA import run as a
    from runtime_ijcv import spec, sv

    verify()
    counts = load_counts()
    pixels = []
    for sample in (2201, 2202):
        args, truth, _ = sv.inputs(sample, 0, *spec["laws"][5])
        label = "B" if sample == 2201 else "A"
        assert (truth["delta"] < .45).sum() == counts[label + "_truth"][0, 5]
        if sample == 2201:
            grid = [args[0][:, 5].copy()]
        else:
            a.seq = [pct / 100 for pct in PERCENT]
            grid = a.widths(0)
            np.testing.assert_allclose(grid[0], args[0][:, 5], rtol=0, atol=1e-15)
        for offsets in grid:
            args[0][:, 5] = offsets
            image = sv.render(args, *spec["settings"])[:, 1].reshape(16, 169)
            assert np.isfinite(image).all()
            pixels.append(image[:, 84])
    ref = np.loadtxt(SOURCE / "central_pixels.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(np.array(pixels).T, ref[:, 1:], rtol=1e-11, atol=1e-8)
    print("Verified the central pixels of 128 rendered stamps in the two C08 examples.")


def fit_check(out, fast):
    """Repeat both backgrounds and both endpoint widths on the two C08 examples."""
    for case in ("B", "A"):
        run(out, str(SOURCE / "check_fit.py"), case, *fast)


def main():
    if not __debug__:
        raise SystemExit("Run without -O. Assertions are part of the verification.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["counts", "smoke", "train", "check-fit", "fit", "analyze", "all"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--fast", action="store_true",
                   help="Optional AMD Zen 4 batched kernel for fit, check-fit or all.")
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    step = args.step
    if step == "counts":
        from check_counts import verify
        verify()
        return
    if step == "smoke":
        smoke()
        return

    out = args.output.resolve()
    stage(out)
    workers = str(args.workers)
    if step in ("train", "all"):
        run(out, "expB/training.py", workers)
        shutil.copyfile(out / "expB/selected.npz", out / "expA/selected.npz")
        training = json.loads((out / "expB/training.json").read_text())
        for tag, expected in [("selected", 5.9080864189603055), ("random", 5.507386228586342)]:
            assert abs(training[tag + "_total"] - expected) < 1.e-10

    if step == "train":
        return
    if not all((out / f).is_file() for f in ("expB/selected.npz", "expB/random.npz", "expA/selected.npz")):
        raise SystemExit("Run train with this output directory first.")
    if (out / "expB/selected.npz").read_bytes() != (out / "expA/selected.npz").read_bytes():
        raise SystemExit("A and B must share one selected background bank.")

    fast = ["--fast"] if args.fast else []
    if fast and step in ("fit", "all", "check-fit"):
        run(out, str(SOURCE / "build_fast.py"))
        for exp in ("expA", "expB"):
            shutil.copyfile(out / "hybrid33_core.so", out / exp / "hybrid33_core.so")
    if step == "check-fit":
        fit_check(out, fast)
    if step in ("fit", "all"):
        for script in ("expB/run.py", "expA/run.py", "expA/fine.py", "expA/small.py"):
            run(out, script, workers, *fast)
    if step in ("analyze", "all"):
        for script in ("analyze", "verify_tables", "render", "figures", "plot_far", "audit_pixels"):
            run(out, f"expB/{script}.py")
        for script in ("analyze", "verify", "visual_data", "figures", "profile_figure", "summary"):
            run(out, f"expA/{script}.py")
        print(f"Tables and plots written to {out}/expA and {out}/expB")


if __name__ == "__main__":
    main()
