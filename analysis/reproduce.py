"""Rebuild the five main tables and check selected results from exported data."""

import argparse
import csv
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAWS = ("low_Poisson", "low_Cox_independent", "low_Cox_coupled",
        "high_Poisson", "high_Cox_independent", "high_Cox_coupled")
OPTICAL = ("gaussian_local", "gaussian_refined", "gaussian_shared",
           "hybrid_local", "hybrid_refined", "hybrid_shared")
PREDICTORS = ("hybrid_shared", "MLP36_extended", "DeepSets", "constant8")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def match(value, reference, context):
    check(math.isclose(value, float(reference), rel_tol=1e-10, abs_tol=1e-11),
          f"{context}: calculated {value}, expected {reference}")


def index(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    check(len(result) == len(rows), f"Duplicate key in {keys}")
    return result


@lru_cache(None)
def student95(df):
    """Two-sided t critical value. Substitute t = sqrt(df) tan(theta)."""
    # The transformed density is proportional to cos(theta) ** (df - 1).
    def integral(x):
        n = df - 1
        s, c = math.sin(x), math.cos(x)
        area = s if n % 2 else x
        for i in range(2 + n % 2, n + 1, 2):
            area = (s * c ** (i - 1) + (i - 1) * area) / i
        return area

    lo, hi = 0.0, math.pi / 2
    target = 0.95 * integral(hi)
    for _ in range(55):
        mid = (lo + hi) / 2
        if integral(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan(mid)


def calibration(data, notes):
    cal = json.loads((data / "D2/margins.json").read_text(encoding="utf-8"))
    n, r = cal["n"], cal["rank"]
    check((n, r) == (1024, 998), "Unexpected calibration design")
    ranks = cal["rank_by_law"]
    check(len(ranks) == 6 and all(len(row) == 16 for row in ranks), "Calibration shape")
    common = list(map(max, zip(*ranks)))
    check(common == cal["common"], "Common margins do not equal maxima over laws")
    tail = sum(math.comb(n, k) * 0.95**k * 0.05**(n-k) for k in range(r, n+1))
    # Round lower bounds downward at the reported precision.
    bounds = [math.floor((1-k*tail)*1e6)/1e4 for k in (13, 16)]
    notes.append(f"Rank {r}/{n}. Binomial upper tail {tail:.6g}. "
                 f"Calibration confidence bounds for 13 and 16 constructions "
                 f"are {bounds[0]:.4f}% and {bounds[1]:.4f}%.")
    return dict(zip(cal["order"], common))


def paired_counts(prefix, trials, notes):
    rows = read(prefix("counts"))
    by_field = {(int(d["trial"]), int(d["law"])): d for d in rows}
    check(len(rows) == len(by_field) == 6*trials, "Duplicate or missing field")
    for row in rows:
        check(all(0 <= int(row[k]) <= 16 for k in ("truth", "refined", "shared")),
              f"Invalid count {row}")
    references = index(read(prefix("primary")), "law")
    for law in ("all", *LAWS):
        laws = range(6) if law == "all" else [LAWS.index(law)]
        fields = [by_field[t, j] for t in range(trials) for j in laws]
        errors = {m: [abs(int(d[m]) - int(d["truth"])) for d in fields]
                  for m in ("refined", "shared")}
        change = [s-r for s, r in zip(errors["shared"], errors["refined"])]
        # The six laws in one trial share image draws. Average within trial first.
        k = len(laws)
        paired = [sum(change[i:i+k])/k for i in range(0, len(fields), k)]
        delta = statistics.mean(paired)
        se = statistics.stdev(paired) / math.sqrt(trials)
        width = student95(trials-1) * se
        stats = {m: statistics.mean(values) for m, values in errors.items()}
        stats.update(difference=delta, se=se, lower=delta-width, upper=delta+width,
                     reduction_pct=-100*delta/stats["refined"], fields=len(fields),
                     trials=trials, better=sum(x < 0 for x in change),
                     tie=change.count(0), worse=sum(x > 0 for x in change))
        for key, value in stats.items():
            match(value, references[law,][key], f"{law} {key}")
        if law == "all":
            check(stats["upper"] < 0, "Replication criterion failed")
            sample = "primary" if trials == 1024 else "replication"
            notes.append(f"In {trials} {sample} trials the paired MAE change was "
                         f"{delta:+.4f} [{delta-width:.4f}, {delta+width:.4f}], "
                         f"a reduction of {stats['reduction_pct']:.2f}%. "
                         f"Error fell in {stats['better']:,} fields, stayed unchanged "
                         f"in {stats['tie']:,} and rose in {stats['worse']:,}.")
    return rows


def synthetic(data, sample, trials, margins, notes):
    def prefix(name):
        return data / f"D2/IJCV_{sample}_{name}.csv"

    rows = paired_counts(prefix, trials, notes)
    methods = index(read(prefix("methods")), "law", "method")
    sets = index(read(prefix("sets")), "law", "procedure", "tau")
    n = len(rows)

    def metric(model, key):
        value = statistics.mean(float(methods[law, model][key]) for law in LAWS)
        match(value, methods["all", model][key], f"{sample} {model} {key}")
        return value

    def prediction_set(proc):
        size = hits = 0
        for law in LAWS:
            r = sets[law, proc, "0.45"]
            match(margins[proc], r["margin"], proc)
            freq = [int(r[f"n{i}"]) for i in range(1, 18)]
            check(sum(freq) == int(r["fields"]) == trials, f"{law} {proc} histogram")
            size += sum(i*c for i, c in enumerate(freq, 1))
            hits += int(r["all_threshold_hits"])
        pooled = sets["all", proc, "0.45"]
        match(hits/n, pooled["coverage"], proc)
        match(size/n, pooled["mean_size"], proc)
        return hits/n, size/n

    table1, table4 = [], []
    for model in OPTICAL:
        mae, sep = metric(model, "mae"), metric(model, "separation_mae")
        # A false positive and a miss in one field cancel in the aggregate count.
        total = sum(int(methods[law, model]["fp"]) + int(methods[law, model]["fn"])
                    - 2*int(methods[law, model]["cancelled_pairs"]) for law in LAWS)
        match(total/n, mae, model)
        coverage, size = prediction_set(model + "_direct")
        table1.append([f"{mae:.4f}", f"{sep:.5f}", f"{100*coverage:.2f}", f"{size:.3f}"])

    for model in PREDICTORS:
        mae = metric(model, "mae")
        radius = int(margins[model+"_abs"])
        coverage, size = prediction_set(model+"_abs")
        if model in ("hybrid_shared", "constant8"):
            predictions = [int(r["shared"]) if model == "hybrid_shared" else 8 for r in rows]
            errors = [abs(p-int(r["truth"])) for p, r in zip(predictions, rows)]
            match(sum(errors)/n, mae, model)
            match(sum(e <= radius for e in errors)/n, coverage, model)
            match(sum(min(16, p+radius)-max(0, p-radius)+1 for p in predictions)/n,
                  size, model)
        table4.append([str(radius), f"{mae:.4f}", f"{coverage*100:.2f}", f"{size:.3f}"])
    return table1, table4


def far_background(data, notes):
    cells = index(read(data / "B/cells.csv"), "group", "method")
    contrasts = index(read(data / "B/contrasts.csv"), "group", "contrast")
    laws = ("P04", "I04", "C04", "P08", "I08", "C08")
    counts = {}
    for model in ("random_refined", "random_shared", "selected_refined", "selected_shared"):
        errors = 0
        for law in laws:
            r = cells[law, model]
            check(int(r["fields"]) == 256, "Unbalanced design")
            total = int(r["false_positive"]) + int(r["false_negative"]) - 2*int(r["cancellations"])
            match(total/256, r["mae"], f"{law} {model}")
            errors += total
        counts[model] = errors/1536
        match(counts[model], cells["all", model]["mae"], model)

    rr, rs = counts["random_refined"], counts["random_shared"]
    sr, ss = counts["selected_refined"], counts["selected_shared"]
    for key, change, label in (
        ("B_shared", ss-rs, "Selected minus random with shared PSF"),
        ("B_refined", sr-rr, "Selected minus random with refined PSF"),
        ("PSF_random", rs-rr, "Shared minus refined with random moments"),
        ("PSF_selected", ss-sr, "Shared minus refined with selected moments"),
        ("interaction", (ss-sr)-(rs-rr), "The interaction estimate"),
    ):
        row = contrasts["all", key]
        match(change, row["difference"], key)
        half = student95(255) * float(row["se"])
        match(change-half, row["lo"], key)
        match(change+half, row["hi"], key)
        notes.append(f"{label} was {change:+.4f} [{change-half:.4f}, {change+half:.4f}].")
    notes.append(f"Sharing reduced count MAE by {1-rs/rr:.2%} with random moments "
                 f"and {1-ss/sr:.2%} with selected moments.")
    return [[label, f"{ref:.4f}", f"{shared:.4f}", f"{shared-ref:.4f}"]
            for label, ref, shared in (("Random", rr, rs), ("Selected", sr, ss))]


def variation(data, notes):
    profile = index(read(data / "A/error_profile.csv"), "rho", "method", "band")
    table = []
    for r in read(data / "A/IJCV_A_2202_summary.csv"):
        rho = r["rho"]
        ref, shared = float(r["refined_mae"]), float(r["shared_mae"])
        check(int(r["fields"]) == 1536 and int(r["call_mismatches"]) == 0,
              f"Field or schedule mismatch at {rho}")
        # For the shared fit, MSE per image minus MSE for the field mean
        # equals the mean within-field variance of the true widths.
        rms = math.sqrt(float(r["shared_eta_rmse"])**2 - float(r["shared_field_mean_eta_rmse"])**2)
        match(100*rms, r["rms_pct_observed"], rho)
        match(shared-ref, r["delta"], rho)
        low, high = float(r["ci_low"]), float(r["ci_high"])
        match((low+high)/2, shared-ref, rho)
        table.append([f"{float(rho):.2f}", r["grid"], f"{100*rms:.3f}",
                      f"{ref:.4f}", f"{shared:.4f}", f"{shared-ref:.4f}",
                      f"{low:.4f}", f"{high:.4f}"])
        for method in ("shared", "refined"):
            overall = profile[rho, method, "all"]
            match(float(overall["width_rmse"]), r[method+"_eta_rmse"], method)
            match(int(overall["wrong"])/24576, r[method+"_pair_error"], method)
        if float(rho) == 0.95:
            def extra(band):
                return (int(profile[rho, "shared", band]["wrong"]) -
                        int(profile[rho, "refined", band]["wrong"]))

            net = round(1536*(shared-ref))
            cancelled = (extra("all")-net)//2
            check((extra("central"), extra("all"), net, cancelled) == (230, 301, 157, 72),
                  "Change in threshold errors at rho = 0.95")
            notes.append(f"At rho = 0.95, width RMSE fell from "
                         f"{float(r['refined_eta_rmse']):.3%} to {float(r['shared_eta_rmse']):.3%}. "
                         f"Of {extra('all')} extra errors, {extra('central')} fell in "
                         f"[0.44, 0.46). After {cancelled} more cancellations, summed "
                         f"absolute count error rose by {net}.")
    return table


def injection_margins(inputs, groups, folds, phase):
    scores = read(inputs / f"scores_{phase}.csv")
    check(len(scores) == 114, f"Calibration count in {phase}")
    keyed = index(scores, "fold", "alpha", "method", "field_name")
    margins = {}
    for fold, (cal, _) in folds.items():
        names = [name for name, group in groups.items() if group == cal]
        rank = math.ceil((len(names)+1)*0.8)
        for alpha in ("32", "128"):
            for method in ("baseline", "empirical", "robust"):
                rows = [keyed[fold, alpha, method, name] for name in names]
                check(all(int(r["n_replicates"]) == 8 for r in rows), f"Replicates in {phase}")
                margins[fold, alpha, method] = sorted(float(r["max_score"]) for r in rows)[rank-1]
    return margins


def separations(row):
    values = [float(row[f"d{i:02d}"]) for i in range(1, 17)]
    check(all(math.isfinite(v) for v in values), "Invalid separation")
    return values


def injections(data, inputs, notes):
    truth = index(read(inputs / "truth.csv"), "field_name", "replicate")
    groups = {name: r["group"] for (name, _), r in truth.items()}
    check(len(truth) == 152 and len(groups) == 19, "Truth records")
    folds = {"F1": ("B", "C"), "F2": ("C", "A"), "F3": ("A", "B")}  # calibration, evaluation
    margins = {"transfer_": injection_margins(inputs, groups, folds, 1201),
               "": injection_margins(inputs, groups, folds, 1301)}
    summary = index(read(data / "SDSS/injection43.csv"), "alpha", "method")
    table = []
    for alpha in ("32", "128"):
        fits = index(read(inputs / f"evaluation_{alpha}.csv"), "field_name", "replicate", "method")
        check(len(fits) == 456, f"Fit records for alpha {alpha}")
        cutout_errors = {}
        for method in ("baseline", "empirical", "robust"):
            r = summary[alpha, method]
            # Both calibration schemes use exactly the same fitted separations.
            sizes = {p: [] for p in margins}
            hits = {p: {name: 0 for name in groups} for p in margins}
            errors = {name: 0 for name in groups}
            sep_errors = {name: 0.0 for name in groups}
            limits = 0
            for name, group in groups.items():
                for rep in map(str, range(8)):
                    actual, fit = truth[name, rep], fits[name, rep, method]
                    fold = fit["fold"]
                    check(actual["group"] == group == folds[fold][1] and fit["alpha"] == alpha,
                          f"Incorrect fold or multiplier for {name}")
                    t, x = separations(actual), separations(fit)
                    k = sum(v < 0.45 for v in t)
                    limits += fit["status"] == "iteration_limit"
                    errors[name] += abs(sum(v < 0.45 for v in x) - k)
                    sep_errors[name] += sum(abs(a-b) for a, b in zip(t, x))/16
                    for prefix, by_fold in margins.items():
                        q = by_fold[fold, alpha, method]
                        low = sum(v < 0.45-q for v in x)
                        high = sum(v <= 0.45+q for v in x)
                        hits[prefix][name] += low <= k <= high
                        sizes[prefix].append(high-low+1)
            cutout_errors[method] = (errors, sep_errors)
            mae, sep = sum(errors.values())/152, sum(sep_errors.values())/152
            match(mae, r["abs_K_error"], method)
            match(sep, r["mean_abs_delta_error"], method)
            match(limits, r["limits"], method)
            match(sizes["transfer_"].count(17), r["full17"], method)
            row = [alpha, method, f"{mae:.3f}", f"{sep:.5f}"]
            for prefix in margins:
                coverage = sum(hits[prefix].values())/152
                all_eight = sum(n == 8 for n in hits[prefix].values())
                size = statistics.mean(sizes[prefix])
                match(coverage, r[prefix+"covered"], method)
                match(all_eight, r[prefix+"covered_all8"], method)
                match(size, r[prefix+"size"], method)
                row.extend([f"{100*coverage:.2f}", str(all_eight), f"{size:.3f}"])
            table.append(row)
        baseline, robust = cutout_errors["baseline"], cutout_errors["robust"]
        check(all(robust[1][name] < baseline[1][name] for name in groups),
              f"Cutout separation errors for alpha {alpha}")
        differences = [robust[0][name] - baseline[0][name] for name in groups]
        notes.append(f"At alpha {alpha}, robust moments lowered separation MAE on all 19 "
                     f"cutouts. Count MAE fell on {sum(d < 0 for d in differences)}, "
                     f"was unchanged on {differences.count(0)} and rose on "
                     f"{sum(d > 0 for d in differences)}.")
    return table


def examples(data, notes):
    for fig, models, expected in ((2, ["truth", "refined", "shared"], [12, 12, 11]),
                                  (8, ["truth", "original", "robust"], [7, 9, 8])):
        r = read(data / f"Fig{fig}_separations.csv")
        check(len(r) == 16, f"Figure {fig} stamp count")
        counts = [sum(float(d[m]) < 0.45 for d in r) for m in models]
        check(counts == expected, f"Figure {fig} threshold counts")
        notes.append(f"Figure {fig} gives " + ", ".join(
            f"{name} {n}" for name, n in zip(models, counts)) + ".")


def report(data, inputs):
    notes = []
    margins = calibration(data, notes)
    a1, a4 = synthetic(data, 2102, 1024, margins, notes)
    b1, b4 = synthetic(data, 2103, 512, margins, notes)
    t1 = [[m]+a+b for m, a, b in zip(OPTICAL, a1, b1)]
    t2 = far_background(data, notes)
    t3 = variation(data, notes)
    t4 = [[m]+a+b[1:] for m, a, b in zip(PREDICTORS, a4, b4)]
    t5 = injections(data, inputs, notes)
    examples(data, notes)

    sections = [
        ("Direct sets", "Method MAE_1 Sep_1 Cov%_1 Size_1 MAE_2 Sep_2 Cov%_2 Size_2", t1),
        ("Far moments", "Moments Refined Shared Difference", t2),
        ("Width variation", "rho Grid RMS% Refined Shared Difference Lower Upper", t3),
        ("Absolute-error sets", "Method Radius MAE_1 Cov%_1 Size_1 MAE_2 Cov%_2 Size_2", t4),
        ("Observed backgrounds", "Alpha Model MAE Sep Transfer% All8_T Size_T Recal% All8_R Size_R", t5),
    ]
    lines = ["# Close-pair counts", "",
             "All 25 rows match the reported values at the displayed precision. "
             "Subscripts 1 and 2 denote primary and replication samples. "
             "MAE is in pairs per field and Sep is separation MAE in reference FWHM units. "
             "Size counts candidate integers at the central threshold 0.45. "
             "Differences in Tables 2 and 3 are shared minus refined. "
             "Intervals are pointwise at 95%.", ""]
    expected = (HERE / "reported.txt").read_text(encoding="utf-8").splitlines()
    actual = []
    for number, (title, columns, rows) in enumerate(sections, 1):
        lines.extend([f"## Table {number}. {title}", "", " | ".join(columns.split()),
                      " | ".join(["---"] * len(columns.split()))])
        for row in rows:
            actual.append(" ".join(row))
            lines.append(" | ".join(row))
        lines.append("")
    check(len(actual) == len(expected), "Table row count changed")
    for result, reference in zip(actual, expected):
        check(result == reference, f"Table mismatch: {result} versus {reference}")
    lines.extend(["## Numerical checks", ""] + ["- " + line for line in notes])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "data")
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    parser.add_argument("--output", type=Path, help="Optional Markdown file. Default is stdout.")
    args = parser.parse_args()
    text = report(args.data, args.inputs)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")

