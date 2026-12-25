"""Refit calibration cutouts and compare their eight-injection maxima."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import FIELDS, FOLDS, INPUTS, METHODS, rows, read_bank, split, fit, inject, model_file
import numpy as np


def score(distances, truth, tau=.45):
    d = np.sort(distances)
    k = int(np.sum(truth < tau))
    return max(0., d[k-1] - tau if k else 0., tau - d[k] if k < len(d) else 0.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=Path("work/sdss/patches.npz"))
    p.add_argument("--phase", type=int, default=1301, choices=(1201, 1301))
    p.add_argument("--field", default="sd02", choices=[r["id"] for r in FIELDS] + ["all"])
    p.add_argument("--alpha", type=int, choices=(32, 128))
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    bank = read_bank(args.bank)
    groups = split()
    path = f"scores_{args.phase}.csv"
    reference = rows(INPUTS / path)
    found = {(r["fold"], r["field_name"], int(r["alpha"]), r["method"]):
             float(r["max_score"]) for r in reference}
    out = args.output or Path("work") / path
    out.parent.mkdir(exist_ok=True, parents=True)
    max_diff = 0.
    with TemporaryDirectory() as tmp, out.open("w", newline="") as f:
        write = csv.writer(f)
        write.writerow(reference[0].keys())
        for fold, train, calibration, _ in FOLDS:
            for i in groups[calibration]:
                name = FIELDS[i]["id"]
                if args.field not in ("all", name):
                    continue
                inputs = [inject(bank, args.phase, i, j) for j in range(8)]
                for alpha in ([args.alpha] if args.alpha else [32, 128]):
                    for method in ([args.method] if args.method else METHODS):
                        frozen = model_file(Path(tmp), bank, train, method, alpha)
                        scores = []
                        for scene, bg, truth, _ in inputs:
                            pred, _ = fit((scene + alpha * bg).astype("float32"), frozen)
                            scores.append(score(pred, truth))
                        maximum = max(scores)
                        if not np.isfinite(scores).all():
                            raise ValueError("Nonfinite score.")
                        write.writerow([fold, alpha, method, name, maximum, len(scores)])
                        f.flush()
                        diff = abs(maximum - found[fold, name, alpha, method])
                        print(fold, name, alpha, method, maximum, diff, flush=True)
                        max_diff = max(diff, max_diff)
    print(out, "maximum score difference", max_diff)
    if max_diff > 1e-6:
        raise RuntimeError("Numerical drift detected. Inspect the refitted scores.")


if __name__ == "__main__":
    main()
