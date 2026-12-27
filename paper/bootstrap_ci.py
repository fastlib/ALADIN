"""
95% confidence intervals for the delineation summary metrics (mIoU, mBDSC, PR/QRS/QT MAE)
by a paired, patient-level bootstrap over the per_record_<algorithm>_<dataset>.csv files
written by benchmark_delineation.py.

- Patients (records, unless a record carries a patient id, e.g. ICENTIA segments in VAL) are
  resampled with replacement; beats within a record are never resampled individually, as they
  are strongly correlated.
- Every metric is recomputed exactly as in the benchmark: IoU/BDSC are averaged per wave over
  records (records where the wave is absent in both reference and prediction are left out),
  then over P, QRS and T; interval MAE is pooled over all matched beats.
- All methods use the same resamples, so the CI of a difference between two methods
  (e.g. ALADIN - Jimenez) is also reported, with a two-sided bootstrap p-value.

Usage:
    benchmark_results=./results python paper/bootstrap_ci.py --datasets LUDB RDB
"""
import argparse
import csv
import os

import numpy as np

WAVES = ["p", "qrs", "t"]
INTERVALS = ["pr", "qrs", "qt"]
METRICS = ["mIoU", "mBDSC", "PR MAE", "QRS MAE", "QT MAE"]
HIGHER_IS_BETTER = {"mIoU": True, "mBDSC": True, "PR MAE": False, "QRS MAE": False, "QT MAE": False}

METHODS = [
    ("martinez", "Martinez 2004 \\cite{martinez2004wavelet}"),
    ("DelineatorSwitchAndCompose", "Jimenez 2024 \\cite{jimenez2024delineation}"),
    ("SemiSegECG_vit_tiny_stpp", "Park 2025 \\cite{park2025semisegecg}"),
    ("OpenECG_codec_v7", "OpenECG 2026 \\cite{openecg2026}"),
    ("ALADIN", "ALADIN"),
]
IN_SAMPLE = {("DelineatorSwitchAndCompose", "LUDB"), ("SemiSegECG_vit_tiny_stpp", "LUDB"), ("OpenECG_codec_v7", "LUDB")}


def available_methods(folder, datasets, names=None, substitutes=None):
    """The METHODS entries (optionally only `names`) that have per-record results for every dataset."""
    substitutes = substitutes or {}
    chosen = [m for m in METHODS if names is None or m[0] in names]
    if names is not None:
        unknown = set(names) - {m[0] for m in METHODS}
        if unknown:
            raise SystemExit(f"ERROR: unknown method(s) {sorted(unknown)}; known: {[m[0] for m in METHODS]}")
    keep = []
    for m in chosen:
        missing = [d for d in datasets
                   if not os.path.exists(os.path.join(folder, f"per_record_{substitutes.get(d, {}).get(m[0], m[0])}_{d}.csv"))]
        if missing:
            print(f"Skipping {m[0]}: no per-record results for {', '.join(missing)}")
        else:
            keep.append(m)
    return keep


def read_id_list(path):
    """Record ids to exclude: a text file with one id per line, or a CSV with a record / rdb_record_id column."""
    with open(path) as f:
        if path.endswith(".csv"):
            rows = list(csv.DictReader(f))
            key = "record" if "record" in rows[0] else "rdb_record_id"
            return {r[key] for r in rows}
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def read_patient_map(path):
    """record -> patient id, from a CSV/XLSX with columns (record or rdb_record_id) and (patient or chapman_record_id).
    Used to treat RDB records that are the same Chapman recording as one patient."""
    import pandas as pd
    df = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path)
    rec = "record" if "record" in df else "rdb_record_id"
    pat = "patient" if "patient" in df else "chapman_record_id"
    return dict(zip(df[rec].astype(str), df[pat].astype(str)))


def load_per_record(folder, algorithm, dataset, condition=None, exclude=None, patient_map=None):
    path = os.path.join(folder, f"per_record_{algorithm}_{dataset}.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if exclude:
        rows = [r for r in rows if r["record"] not in exclude]
    if patient_map:
        for r in rows:
            r["patient"] = patient_map.get(r["record"], r["patient"])
    if condition is not None:
        rows = [r for r in rows if condition in r["conditions"].split(";")]
    rows.sort(key=lambda r: r["record"])
    data = {"record": np.array([r["record"] for r in rows]), "patient": np.array([r["patient"] for r in rows])}
    for wave in WAVES:
        data["iou_"+wave] = np.array([float(r["iou_"+wave]) for r in rows])
        data["bdsc_"+wave] = np.array([float(r["bdsc_"+wave]) for r in rows])
    for interval in INTERVALS:
        data[interval+"_sum"] = np.array([float(r[interval+"_abs_err_sum"]) for r in rows])
        data[interval+"_n"] = np.array([float(r[interval+"_n"]) for r in rows])
    return data


def metrics_for_weights(data, W):
    """W: (B, N) record weights (bootstrap counts). Returns {metric: (B,) values}."""
    out = {}
    for name, prefix in [("mIoU", "iou_"), ("mBDSC", "bdsc_")]:
        per_wave = []
        for wave in WAVES:
            x = data[prefix+wave]
            mask = ~np.isnan(x)
            with np.errstate(invalid="ignore", divide="ignore"):
                per_wave.append((W @ np.where(mask, x, 0.0)) / (W @ mask.astype(float)))
        out[name] = np.nanmean(np.stack(per_wave), axis=0) * 100
    for interval in INTERVALS:
        with np.errstate(invalid="ignore", divide="ignore"):
            out[interval.upper()+" MAE"] = (W @ data[interval+"_sum"]) / (W @ data[interval+"_n"])
    return out


def bootstrap_weights(patients, n_boot, rng):
    """Resample patients with replacement; returns (n_boot, n_records) record weights."""
    unique, group = np.unique(patients, return_inverse=True)
    counts = rng.multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=n_boot)
    return counts[:, group].astype(float)


def run(folder, dataset, methods, reference, n_boot, seed, condition=None, exclude=None, patient_map=None, substitutes=None):
    """substitutes: {method: other result name} for this dataset, e.g. the out-of-fold run of a method."""
    substitutes = substitutes or {}
    data = {a: load_per_record(folder, substitutes.get(a, a), dataset, condition, exclude, patient_map) for a, _ in methods}
    records = data[methods[0][0]]["record"]
    for a, _ in methods:
        assert np.array_equal(data[a]["record"], records), f"{a} has a different record set on {dataset}"

    rng = np.random.default_rng(seed)
    W = bootstrap_weights(data[methods[0][0]]["patient"], n_boot, rng)
    ones = np.ones((1, len(records)))

    point, boot = {}, {}
    for a, _ in methods:
        point[a] = {m: v[0] for m, v in metrics_for_weights(data[a], ones).items()}
        boot[a] = metrics_for_weights(data[a], W)

    results = []
    for a, _ in methods:
        for m in METRICS:
            lo, hi = np.nanpercentile(boot[a][m], [2.5, 97.5])
            row = {"dataset": dataset, "condition": condition or "ALL", "method": a, "results_of": substitutes.get(a, a), "metric": m,
                   "value": point[a][m], "ci_low": lo, "ci_high": hi,
                   "records": len(records), "patients": len(np.unique(data[a]["patient"]))}
            if a != reference:
                diff = boot[reference][m] - boot[a][m]
                d_lo, d_hi = np.nanpercentile(diff, [2.5, 97.5])
                p = 2*min(np.mean(diff <= 0), np.mean(diff >= 0))
                row.update({"diff_vs_"+reference: point[reference][m] - point[a][m],
                            "diff_ci_low": d_lo, "diff_ci_high": d_hi, "p_value": max(p, 1/n_boot)})
            results.append(row)
    return results


def significance_mark(by, d, a, m, methods, reference):
    """$^{*}$ on the reference when it is significantly better than every other method in the block,
    $^{\\ddagger}$ on a method significantly better than the reference (95% CI of the paired difference excludes 0)."""
    others = [o for o, _ in methods if o != reference and (d, o, m) in by]
    def ref_better(o):  # diff = reference - other
        r = by[(d, o, m)]
        return r["diff_ci_low"] > 0 if HIGHER_IS_BETTER[m] else r["diff_ci_high"] < 0
    def other_better(o):
        r = by[(d, o, m)]
        return r["diff_ci_high"] < 0 if HIGHER_IS_BETTER[m] else r["diff_ci_low"] > 0
    if a == reference:
        return "$^{*}$" if others and all(ref_better(o) for o in others) else ""
    return "$^{\\ddagger}$" if (d, a, m) in by and "diff_ci_low" in by[(d, a, m)] and other_better(a) else ""


def significance_note(reference, lines):
    used = "\n".join(lines)
    marks = [f"$^{{*}}$ {reference} significantly better than every other method" if "$^{*}$" in used else None,
             f"$^{{\\ddagger}}$ significantly better than {reference}" if "\\ddagger" in used else None]
    marks = [m for m in marks if m]
    return [f"\\item {'; '.join(marks)} (paired patient-level bootstrap, 95\\% CI of the difference excludes 0)."] if marks else []


def latex_table(results, datasets, methods, extra_notes=(), labels=None, out_of_sample=(), reference="ALADIN"):
    labels = labels or {}
    by = {(r["dataset"], r["method"], r["metric"]): r for r in results}
    ncols = len(METRICS)
    best = {}
    for d in datasets:
        for m in METRICS:
            vals = [round(by[(d, a, m)]["value"], 1) for a, _ in methods]
            best[(d, m)] = max(vals) if HIGHER_IS_BETTER[m] else min(vals)

    lines = ["\\begin{threeparttable}",
             "\\begin{tabular}{l|" + "|".join(["c" * ncols] * len(datasets)) + "}",
             "\\toprule",
             " & " + " & ".join(
                 f"\\multicolumn{{{ncols}}}{{c{'|' if i < len(datasets)-1 else ''}}}{{{labels.get(d, d)} (n={by[(d, methods[0][0], METRICS[0])]['records']})}}"
                 for i, d in enumerate(datasets)) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2+i*ncols}-{1+(i+1)*ncols}}}" for i in range(len(datasets))),
             "Method & " + " & ".join(["mIoU", "mBDSC", "PR", "QRS", "QT"] * len(datasets)) + " \\\\",
             " & " + " & ".join(["(\\%)", "(\\%)", "(ms)", "(ms)", "(ms)"] * len(datasets)) + " \\\\",
             "\\midrule"]
    for i, (a, label) in enumerate(methods):
        values, cis = [label], [""]
        for d in datasets:
            for j, m in enumerate(METRICS):
                r = by[(d, a, m)]
                cell = f"{r['value']:.1f}"
                if round(r["value"], 1) == best[(d, m)]:
                    cell = "\\textbf{" + cell + "}"
                cell += significance_mark(by, d, a, m, methods, reference)
                if (a, d) in IN_SAMPLE and d not in out_of_sample and j == 0:
                    cell += "$^{\\dagger}$"
                values.append(cell)
                cis.append(f"\\scriptsize[{r['ci_low']:.1f}, {r['ci_high']:.1f}]")
        lines.append(" & ".join(values) + " \\\\")
        lines.append(" & ".join(cis) + " \\\\" + (" \\addlinespace" if i < len(methods)-1 else ""))
    lines += ["\\bottomrule", "\\end{tabular}", "\\begin{tablenotes}",
              "\\item mIoU / mBDSC: intersection over union / boundary Dice similarity coefficient, averaged over the P, QRS and T waves. "
              "PR, QRS, QT: mean absolute error of the PR interval, QRS duration and QT interval over matched beats. "
              "Brackets: 95\\% confidence interval from a patient-level bootstrap (2,000 resamples). Best value per column in bold.",
              *(["\\item $^{\\dagger}$ LUDB was part of the training data of this method; its LUDB results are not out-of-sample."]
                if any((a, d) in IN_SAMPLE and d not in out_of_sample for a, _ in methods for d in datasets) else []),
              *significance_note(reference, lines),
              *[f"\\item {note}" for note in extra_notes],
              "\\end{tablenotes}", "\\end{threeparttable}"]
    return "\n".join(lines)


def latex_table_vertical(results, datasets, methods, extra_notes=(), labels=None, out_of_sample=(), reference="ALADIN"):
    """Datasets stacked vertically (one block of method rows per dataset), CI inline after each value."""
    labels = labels or {}
    by = {(r["dataset"], r["method"], r["metric"]): r for r in results}
    ncols = len(METRICS)
    lines = ["\\begin{threeparttable}",
             "\\begin{tabular}{l" + "c" * ncols + "}",
             "\\toprule",
             "Method & mIoU (\\%) & mBDSC (\\%) & PR MAE (ms) & QRS MAE (ms) & QT MAE (ms) \\\\",
             "\\midrule"]
    any_in_sample = False
    all_methods = methods
    for i, d in enumerate(datasets):
        methods = [(a, label) for a, label in all_methods if (d, a, METRICS[0]) in by]  # methods may differ per dataset
        best = {}
        for m in METRICS:
            vals = [round(by[(d, a, m)]["value"], 1) for a, _ in methods]
            best[m] = max(vals) if HIGHER_IS_BETTER[m] else min(vals)
        if i > 0:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{{1+ncols}}}{{l}}{{\\textit{{{labels.get(d, d)} (n={by[(d, methods[0][0], METRICS[0])]['records']})}}}} \\\\")
        for a, label in methods:
            cells = [label]
            for j, m in enumerate(METRICS):
                r = by[(d, a, m)]
                value = f"{r['value']:.1f}"
                if round(r["value"], 1) == best[m]:
                    value = "\\textbf{" + value + "}"
                value += significance_mark(by, d, a, m, methods, reference)
                if (a, d) in IN_SAMPLE and d not in out_of_sample and j == 0:
                    value += "$^{\\dagger}$"
                    any_in_sample = True
                cells.append(f"{value} [{r['ci_low']:.1f}, {r['ci_high']:.1f}]")
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\begin{tablenotes}",
              "\\item mIoU / mBDSC: intersection over union / boundary Dice similarity coefficient, averaged over the P, QRS and T waves. "
              "PR, QRS, QT: mean absolute error of the PR interval, QRS duration and QT interval over matched beats. "
              "Square brackets: 95\\% confidence interval from a patient-level bootstrap (2,000 resamples). Best value per dataset and metric in bold.",
              *(["\\item $^{\\dagger}$ LUDB was part of the training data of this method; its LUDB results are not out-of-sample."] if any_in_sample else []),
              *significance_note(reference, lines),
              *[f"\\item {note}" for note in extra_notes],
              "\\end{tablenotes}", "\\end{threeparttable}"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap 95% CIs for delineation summary metrics")
    parser.add_argument("--datasets", nargs="+", default=["LUDB", "RDB"])
    parser.add_argument("--reference", default="ALADIN", help="method the paired differences are computed against")
    parser.add_argument("--condition", default=None, help="restrict to records with this condition (e.g. AFIBAFL)")
    parser.add_argument("--exclude", action="append", default=[], metavar="DATASET=FILE",
                        help="leave records out of DATASET, e.g. RDB=results/rdb_aladin_training_overlap.csv (repeatable)")
    parser.add_argument("--patient-map", action="append", default=[], metavar="DATASET=FILE",
                        help="record->patient mapping for DATASET, e.g. RDB=rdb_chapman_mapping.xlsx (repeatable)")
    parser.add_argument("--substitute", action="append", default=[], metavar="DATASET:METHOD=RESULTS",
                        help="use other results for a method on one dataset, e.g. LUDB:DelineatorSwitchAndCompose=DelineatorSwitchAndCompose_OOF")
    parser.add_argument("--label", action="append", default=[], metavar="DATASET=TEXT", help="column header for a dataset")
    parser.add_argument("--note", action="append", default=[], help="table footnote (repeatable; replaces the automatic exclusion notes)")
    parser.add_argument("--out-of-sample", action="append", default=[], metavar="DATASET",
                        help="all methods are out-of-sample on DATASET (no in-sample marks)")
    parser.add_argument("--layout", default="horizontal", choices=["horizontal", "vertical"],
                        help="horizontal: datasets side by side, CI below each value; vertical: datasets stacked, CI inline")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="methods to include (default: every method with per-record results for all datasets)")
    parser.add_argument("--methods-for", action="append", default=[], metavar="DATASET=M1,M2,...",
                        help="methods for one dataset, overriding --methods (repeatable; vertical layout only)")
    parser.add_argument("--tag", default=None, help="suffix for the output file names")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    basefolder = os.environ.get("benchmark_results")
    if basefolder is None:
        raise SystemExit("ERROR: Please set the environment variable benchmark_results")
    folder = os.path.join(basefolder, "delineation")

    excludes = {}
    for d, f in (e.split("=", 1) for e in args.exclude):
        excludes.setdefault(d, set()).update(read_id_list(f))
    substitutes = {}
    for e in args.substitute:
        d, rest = e.split(":", 1); m, r = rest.split("=", 1)
        substitutes.setdefault(d, {})[m] = r
    labels = dict(e.split("=", 1) for e in args.label)
    patient_maps = {d: read_patient_map(f) for d, f in (e.split("=", 1) for e in args.patient_map)}
    for d, ids in excludes.items():
        print(f"{d}: excluding {len(ids)} records")

    methods_for = {d: v.split(",") for d, v in (e.split("=", 1) for e in args.methods_for)}
    per_dataset = {d: available_methods(folder, [d], methods_for.get(d, args.methods), substitutes) for d in args.datasets}
    if methods_for:
        if args.layout != "vertical":
            raise SystemExit("ERROR: --methods-for needs --layout vertical")
        methods = [m for m in METHODS if any(m in v for v in per_dataset.values())]
    else:
        methods = available_methods(folder, args.datasets, args.methods, substitutes)
        per_dataset = {d: methods for d in args.datasets}
    results = []
    for dataset in args.datasets:
        results += run(folder, dataset, per_dataset[dataset], args.reference, args.n_boot, args.seed, args.condition,
                       excludes.get(dataset), patient_maps.get(dataset), substitutes.get(dataset))

    tag = "_".join(args.datasets) + (f"_{args.condition}" if args.condition else "") + (f"_{args.tag}" if args.tag else "")
    keys = []
    for r in results:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(folder, f"bootstrap_ci_{tag}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

    for r in results:
        line = f"{r['dataset']:5s} {r['method']:28s} {r['metric']:8s} {r['value']:6.1f} [{r['ci_low']:.1f}, {r['ci_high']:.1f}]"
        if "p_value" in r:
            line += f"   {args.reference} - this: {r['diff_vs_'+args.reference]:+.1f} [{r['diff_ci_low']:+.1f}, {r['diff_ci_high']:+.1f}] p={r['p_value']:.4f}"
        print(line)

    notes = list(args.note)
    for d, ids in ({} if args.note else excludes).items():
        if d in args.datasets:
            notes.append(f"{d}: {len(ids)} records whose source recording was part of the ALADIN training data were excluded.")
    make_table = latex_table_vertical if args.layout == "vertical" else latex_table
    latex = make_table(results, args.datasets, methods, notes, labels, args.out_of_sample, reference=args.reference)
    with open(os.path.join(basefolder, f"table_{tag}_ci.tex"), "w") as f:
        f.write(latex + "\n")
    print()
    print(latex)
