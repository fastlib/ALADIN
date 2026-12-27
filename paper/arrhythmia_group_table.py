"""
Compact arrhythmia-specific delineation table for the internal validation set (VAL).

The ~70 condition codes of VAL are grouped into 14 clinically meaningful groups. A record belongs
to every group of which it carries a code (most records have several), so group sizes do not sum
to the number of records. For each group the table reports mIoU and one interval MAE per method,
computed exactly as in the summary metrics, and marks ALADIN with * when it is significantly
better than every competitor (paired, patient-level bootstrap; 95% CI of the difference excludes 0).

Usage:
    benchmark_results=./results python paper/arrhythmia_group_table.py [--dataset VAL] [--interval QT]
"""
import argparse
import csv
import os

import numpy as np

from bootstrap_ci import METHODS, available_methods, HIGHER_IS_BETTER, WAVES, load_per_record, metrics_for_weights, bootstrap_weights

WAVE_NAMES = {"p": "P", "qrs": "QRS", "t": "T"}
# column header per metric: (label, unit, higher is better)
METRIC_INFO = {"mIoU": ("mIoU", "\\%", True), "mBDSC": ("mBDSC", "\\%", True),
               "PR MAE": ("PR MAE", "ms", False), "QRS MAE": ("QRS MAE", "ms", False), "QT MAE": ("QT MAE", "ms", False)}
for _w, _n in WAVE_NAMES.items():
    METRIC_INFO[f"BDSC {_n}"] = (f"{_n} wave BDSC" if _n != "QRS" else "QRS BDSC", "\\%", True)
    METRIC_INFO[f"IoU {_n}"] = (f"{_n} wave IoU" if _n != "QRS" else "QRS IoU", "\\%", True)


def all_metrics(data, W):
    """Summary metrics plus per-wave IoU / boundary DSC (mean over records where the wave is defined, in %)."""
    out = metrics_for_weights(data, W)
    for wave in WAVES:
        for name, prefix in [("BDSC", "bdsc_"), ("IoU", "iou_")]:
            x = data[prefix + wave]
            mask = ~np.isnan(x)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{name} {WAVE_NAMES[wave]}"] = (W @ np.where(mask, x, 0.0)) / (W @ mask.astype(float)) * 100
    return out

# (section, group label, condition codes)
GROUPS = [
    # ICENTIA recordings without a label are normal (sinus) rhythm
    ("Rhythm", "Sinus rhythm (incl. ICENTIA ambulatory)", ["SR", ""]),
    ("Rhythm", "Sinus brady-/tachycardia, sinus arrhythmia/arrest", ["SB", "ST", "SA", "SSS"]),
    ("Rhythm", "Atrial fibrillation / flutter", ["AFIB", "AFL"]),
    ("Rhythm", "Other supraventricular and junctional rhythms", ["AT", "SVT", "AVRT", "AR", "AER", "AVJR", "JR", "AJR", "JE"]),
    ("Rhythm", "Ventricular, escape and paced rhythms", ["VT", "VEB", "PR", "AVPR"]),
    ("Rhythm", "Premature beats (PAC, PVC, PJC)", ["PAC", "BPAC", "SVPC", "PJC", "PVC", "FB"]),
    ("Conduction", "AV block (1st-3rd degree)", ["AVBI", "AVB II", "WENCK", "CHB", "AVD", "LongPR"]),
    ("Conduction", "Bundle branch / fascicular block, IVCD", ["RBBB", "CRBBB", "IRBBB", "LBBB", "BBB", "LAFB", "NSIVCD"]),
    ("Conduction", "Pre-excitation (WPW)", ["WPW-A", "WPW-B"]),
    ("Morphology", "Myocardial infarction / ischaemia", ["MI", "OldMI", "AcuteMI", "AMI", "MIS", "QAb"]),
    ("Morphology", "ST-T abnormalities, long QT", ["STA", "STD", "STE", "TAb", "TInv", "ER", "HighT", "LongQT", "BRU"]),
    ("Morphology", "Hypertrophy, voltage and P-wave changes", ["LVH", "LVHV", "RVH", "LAH", "RAH", "AH", "LowQRS", "PRWP", "TallP", "PChange"]),
    ("Morphology", "Axis deviation", ["LAD", "RAD"]),
]
SHORT = {"martinez": "Mart.", "DelineatorSwitchAndCompose": "Jim.", "SemiSegECG_vit_tiny_stpp": "Park", "OpenECG_codec_v7": "OECG", "ALADIN": "ALADIN"}


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def group_mask(conditions, codes):
    """Records carrying any of the codes; the code "" matches records without any condition code."""
    codes = set(codes)
    return np.array([("" in codes and c == "") or bool(codes & set(c.split(";")) - {""}) for c in conditions])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dataset", default="VAL")
    parser.add_argument("--metrics", nargs="+", default=["BDSC P", "BDSC QRS", "BDSC T"], choices=sorted(METRIC_INFO),
                        help="metric columns, each shown for every method (default: per-wave boundary DSC)")
    parser.add_argument("--tag", default=None, help="suffix for the output file names")
    parser.add_argument("--reference", default="ALADIN")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="methods to include (default: every method with per-record results)")
    parser.add_argument("--min-records", type=int, default=10, help="groups with fewer records are reported but not tested")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    basefolder = os.environ.get("benchmark_results")
    if basefolder is None:
        raise SystemExit("ERROR: Please set the environment variable benchmark_results")
    folder = os.path.join(basefolder, "delineation")
    metrics = args.metrics
    higher = {m: METRIC_INFO[m][2] for m in metrics}

    METHODS = available_methods(folder, [args.dataset], args.methods)
    data = {a: load_per_record(folder, a, args.dataset) for a, _ in METHODS}
    records = data[METHODS[0][0]]["record"]
    for a, _ in METHODS:
        assert np.array_equal(data[a]["record"], records), f"{a} has a different record set"
    with open(os.path.join(folder, f"per_record_{METHODS[0][0]}_{args.dataset}.csv")) as f:
        cond = {r["record"]: r["conditions"] for r in csv.DictReader(f)}
    conditions = [cond[r] for r in records]

    codes_used = {c for _, _, codes in GROUPS for c in codes}
    unmapped = sorted({c for cs in conditions for c in cs.split(";") if c} - codes_used)
    if unmapped:
        print("WARNING: condition codes not in any group:", unmapped)

    # size of each category (section): distinct records carrying any code of its groups
    section_n = {}
    for section, _, codes in GROUPS:
        m = group_mask(conditions, codes)
        section_n[section] = section_n.get(section, np.zeros(len(records), bool)) | m
    section_n = {k: int(v.sum()) for k, v in section_n.items()}

    rng = np.random.default_rng(args.seed)
    rows = []
    # the aggregated row over all records goes at the bottom of the table
    for section, label, codes in GROUPS + [("", "All records", None)]:
        mask = np.ones(len(records), bool) if codes is None else group_mask(conditions, codes)
        n = int(mask.sum())
        if n == 0:
            continue
        sub = {a: subset(data[a], mask) for a, _ in METHODS}
        point = {a: {m: v[0] for m, v in all_metrics(sub[a], np.ones((1, n))).items()} for a, _ in METHODS}
        sig = {}
        if n >= args.min_records:
            W = bootstrap_weights(sub[args.reference]["patient"], args.n_boot, rng)
            boot = {a: all_metrics(sub[a], W) for a, _ in METHODS}
            for m in metrics:
                sign = 1 if higher[m] else -1
                lows = [np.nanpercentile(sign * (boot[args.reference][m] - boot[a][m]), 2.5) for a, _ in METHODS if a != args.reference]
                sig[m] = all(lo > 0 for lo in lows)
        rows.append({"section": section, "group": label, "n": n, "point": point, "sig": sig,
                     "codes": "" if codes is None else " ".join(c or "none" for c in codes)})

    # CSV with all values
    tag = f"_{args.tag}" if args.tag else ""
    with open(os.path.join(folder, f"arrhythmia_groups_{args.dataset}{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "group", "codes", "n"] + [f"{a} {m}" for m in metrics for a, _ in METHODS] + [f"{args.reference} sig. better {m}" for m in metrics])
        for r in rows:
            w.writerow([r["section"], r["group"], r["codes"], r["n"]] + [f"{r['point'][a][m]:.2f}" for m in metrics for a, _ in METHODS]
                       + [r["sig"].get(m, "") for m in metrics])

    # LaTeX
    k = len(METHODS)
    head = " & ".join(SHORT.get(a, a) for a, _ in METHODS)
    nm = len(metrics)
    ncol = 2 + nm * k
    lines = ["\\begin{threeparttable}", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{lr" + "r" * (nm * k) + "}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{METRIC_INFO[m][0]} ({METRIC_INFO[m][1]}) ${'\\uparrow' if higher[m] else '\\downarrow'}$}}" for m in metrics) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{3+i*k}-{2+(i+1)*k}}}" for i in range(nm)),
             "Group & $n$ & " + " & ".join([head] * nm) + " \\\\", "\\midrule"]
    section = None
    for r in rows:
        if r["group"] == "All records":
            lines.append("\\midrule")
        if r["section"] and r["section"] != section:
            section = r["section"]
            lines.append(f"\\addlinespace\\textit{{{section}}} & \\textit{{{section_n[section]}}} & \\multicolumn{{{ncol-2}}}{{l}}{{}} \\\\")
        cells = [r["group"] if not r["section"] else "\\quad " + r["group"], str(r["n"])]
        for m in metrics:
            vals = [round(r["point"][a][m], 1) for a, _ in METHODS]
            finite = [v for v in vals if not np.isnan(v)]
            best = (max(finite) if higher[m] else min(finite)) if finite else None
            for (a, _), v in zip(METHODS, vals):
                cell = "--" if np.isnan(v) else f"{v:.1f}"
                if best is not None and v == best:
                    cell = "\\textbf{" + cell + "}"
                if a == args.reference and r["sig"].get(m):
                    cell += "$^{*}$"
                cells.append(cell)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\begin{tablenotes}\\footnotesize",
              f"\\item Mart.: Martinez 2004; Jim.: Jimenez 2024; Park: Park 2025 (ViT-Tiny ST++)"
              + ("; OECG: OpenECG 2026 (codec\\_v7)" if any(a.startswith("OpenECG") for a, _ in METHODS) else "") + ". "
              f"Sinus rhythm includes the ICENTIA ambulatory recordings without a rhythm label (normal rhythm). "
              f"Records with several diagnoses count in every matching group, so group sizes do not add up to the total; "
              f"category sizes (italic) are the number of distinct records in the category. "
              + (f"Per-wave scores are averaged over the records in which the wave is annotated or predicted (e.g.\\ no P waves in atrial fibrillation). "
                 if any(m.split()[0] in ("BDSC", "IoU") for m in metrics) else "") +
              f"Best value per row and metric in bold. $^{{*}}$ALADIN significantly better than every other method "
              f"(paired patient-level bootstrap, 2,000 resamples, 95\\% CI of the difference excludes 0; groups with $n\\geq{args.min_records}$).",
              "\\end{tablenotes}", "\\end{threeparttable}"]
    latex = "\n".join(lines)
    out = os.path.join(basefolder, f"table_{args.dataset}_arrhythmia_groups{tag}.tex")
    with open(out, "w") as f:
        f.write(latex + "\n")
    for r in rows:
        print(f"{r['group'][:48]:48s} n={r['n']:4d}  " + "  ".join(
            f"{m}: " + " ".join(f"{r['point'][a][m]:5.1f}" for a, _ in METHODS) + ("*" if r["sig"].get(m) else " ") for m in metrics))
    print()
    print(latex)


if __name__ == "__main__":
    main()
