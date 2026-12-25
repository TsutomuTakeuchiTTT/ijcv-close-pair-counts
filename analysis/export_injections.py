"""Optional conversion from archived Pilot 42 and 43 checkpoints to analysis inputs."""

import argparse
import csv
import hashlib
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from reproduce import check, index, match, read

STAMPS = [f"d{i:02d}" for i in range(1, 17)]


def save(path, keys, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, keys, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export(root, out):
    p43 = root / "source_confusion_pilot_43"
    study = p43 / "study43"
    out.mkdir(parents=True, exist_ok=True)
    for pilot, phase in ((42, 1201), (43, 1301)):
        folder = root / f"source_confusion_pilot_{pilot}" / f"study{pilot}"
        rows = read(folder / f"calibration_scores{pilot}.csv")
        check(len(rows) == 114, f"Scores for {phase}")
        save(out / f"scores_{phase}.csv",
             ["fold", "alpha", "method", "field_name", "max_score", "n_replicates"], rows)
    rows = read(study / "evaluation_replicates43.csv")
    check(len(rows) == 912, "Evaluation record count")
    index(rows, "alpha", "method", "field_name", "replicate")

    # Only the 16 true and fitted separations are exported, with grouping metadata.
    @lru_cache(None)
    def bank(i):
        path = p43 / "bank43" / f"field43_{i:02d}.npz"
        with np.load(path, allow_pickle=False) as a:
            return str(a["field_name"]), a["delta"].copy(), hashlib.sha256(path.read_bytes()).hexdigest()

    @lru_cache(None)
    def chunk(i, alpha, method, fold, start):
        tag = "none_none" if method == "baseline" else f"{fold}_evaluation"
        path = p43 / "fit43_chunks" / f"fit43_{method}_{tag}_{i:02d}_a{alpha:03d}_{start:03d}.npz"
        with np.load(path, allow_pickle=False) as a:
            check(str(a["input_sha256"]) == bank(i)[2], f"Image bank mismatch in {path.name}")
            check(np.array_equal(a["trial_ids"], np.arange(start, start+4)), path.name)
            return a["fit"][:, :, 0].copy(), a["status"].copy()

    truths = {}
    results = {32: [], 128: []}
    for row in rows:
        i, rep, alpha = (int(row[k]) for k in ("field_index", "replicate", "alpha"))
        name, delta, _ = bank(i)
        check(name == row["field_name"], f"Cutout mismatch {i}")
        truth = delta[rep].tolist()
        true_k = sum(x < 0.45 for x in truth)
        match(true_k, row["true_K"], name)
        truths[i, rep] = dict(field_name=name, group=row["group"], replicate=rep,
                              **dict(zip(STAMPS, truth)))
        fits, status = chunk(i, alpha, row["method"], row["fold"], 4*(rep//4))
        x = fits[rep % 4].tolist()
        check(str(status[rep % 4]) == row["status"] and all(map(math.isfinite, x)), name)
        match(sum(v < 0.45 for v in x), row["estimate_K"], name)
        match(sum(abs(v-t) for v, t in zip(x, truth))/16, row["mean_abs_delta_error"], name)
        for prefix in ("", "transfer_"):
            q = float(row[prefix+"margin"])
            lo, hi = sum(v < 0.45-q for v in x), sum(v <= 0.45+q for v in x)
            match(lo, row[prefix+"lower"], name)
            match(hi, row[prefix+"upper"], name)
        results[alpha].append({**row, **dict(zip(STAMPS, x))})
    save(out / "truth.csv", ["field_name", "group", "replicate"] + STAMPS,
         [truths[k] for k in sorted(truths)])
    for alpha, rows in results.items():
        save(out / f"evaluation_{alpha}.csv",
             ["fold", "field_name", "replicate", "alpha", "method", "status"] + STAMPS, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    export(args.checkpoint_root, args.output_directory)

