"""
One LaTeX table (booktabs, threeparttable) with the F1 score per class of all models on the held out Stanford patients, AliveCor and the
Noise Holter Database, from the saved results. Stanford is calculated again from the saved outputs and compared with the saved scores.
Run from the root of the repository: python benchmark/results_table_latex.py
"""
import collections
import json
import re

import numpy as np

from alivecor import LABELS, NAMES as ALIVECOR, select_records
from compare_30s_stanford import CACHE, FOLDER
from mcc import paired
from logit_transformer_stanford import decide, f1_scores, logic_engine, other_models, recording_labels, window_labels
from train_stanford import CLASSES, load_stanford

MODELS = ["ResNet", "ViT-Tiny", "ECGFounder", "ST-MEM", "ECG-FM", "ECG-JEPA", "NALA-MLP", "LogitTransformer", "BeatTransformer", "ALADIN"]
EXTRA = {"NALA-MLP": ("nala_mlp", "NALA + MLP"), "LogitTransformer": ("logit_transformer_optuna_extended", "Searched"), "BeatTransformer": ("beat_transformer_optuna_extended", "Searched")}
NAMES = {"NSR": "Normal sinus rhythm", "AFIB/AFL": "AF / atrial flutter", "AVB_TYPE2": "AV block type II", "SUDDEN_BRADY": "Sudden bradycardia", "BIGEMINY": "Bigeminy", "TRIGEMINY": "Trigeminy",
         "EAR": "Ectopic atrial rhythm", "IVR": "Idioventricular rhythm", "JUNCTIONAL": "Junctional rhythm", "SVT": "SVT", "VT": "VT", "WENCKEBACH": "Wenckebach", "NOISE": "Noise"}
HOLTER = "./new_weights/noise_holter/results_beats_per_recording_with_N1_N2_min_10s"
MATCHED = HOLTER + "_noise_any_lead_all_no_rhythm_in_noise_all_least_noisy_lead"


def holter_means(path):
    """The means and their intervals are only printed by noise_holter_beats.py, so take the mean of the classes"""
    with open(path + ".json") as f:
        r = json.load(f)
    return {m: {c: r[f"note or beats | {m} | {c}"] for c in ("noise", "AFIB/AFL", "AV block", "BIGEMINY", "TRIGEMINY", "SVT", "VT")} for m in MODELS}


def micro_f1(pred, true):
    """[..., recordings, classes], all decisions together"""
    return 2*(pred & true).sum((-2, -1))/(pred.sum((-2, -1)) + true.sum((-2, -1)))


def row(name, n, values, cis=None):
    """cis: confidence intervals, in whole percentages as ten columns with decimals do not fit the page"""
    shown = [f"{v*100:.1f}" for v in values]
    order = sorted(set(map(float, shown)), reverse=True)
    best, second = order[0], order[1] if [float(v) for v in shown].count(order[0]) == 1 else None #no runner-up if several models share the best score
    cells = [f"\\textbf{{{v}}}" if float(v) == best else f"\\underline{{{v}}}" if float(v) == second else v for v in shown]
    if cis is not None:
        cells = [f"{c} {{\\tiny[{a*100:.0f}--{b*100:.0f}]}}" for c, (a, b) in zip(cells, cis)]
    return f"{name} & {n} & " + " & ".join(cells) + r" \\"


if __name__ == "__main__":
    #Stanford
    with open(f"{FOLDER}/comparison_30s.json") as f:
        saved = json.load(f)
    records, _, masks = load_stanford("./data/STANFORD")
    masks = masks[[records.index(r) for r in saved["records"]]]
    true, highest = recording_labels(masks), lambda s: np.asarray(s).reshape(-1, 3, len(CLASSES)).max(1)
    pred = {"ALADIN": logic_engine(CACHE, saved["records"], complete=True), **{m: highest(p) for m, (p, _) in other_models(FOLDER, saved["records"], window_labels(masks)).items()}}
    stanford = {m: saved["models"][m] for m in MODELS if m not in EXTRA}
    for m, (folder, key) in EXTRA.items():
        with open(f"{FOLDER}/{folder}/results.json") as f:
            r = json.load(f)
        assert r["records"] == saved["records"]
        stanford[m], pred[m] = r["models_30s"][key], highest(decide(np.array(r["logits_per_seed"][0])))
    for m in MODELS:
        assert np.allclose(f1_scores(pred[m], true), stanford[m]["f1"]), m
    draws = np.random.default_rng(0).integers(0, len(true), (2000, len(true)))
    boot = {m: np.array([np.nanmean(f1_scores(pred[m][i], true[i])) for i in draws]) for m in MODELS}
    for m in MODELS[:-1]:
        print(f"Stanford, ALADIN minus {m}: {(stanford['ALADIN']['mean_f1'] - stanford[m]['mean_f1'])*100:+.1f} {np.round(np.percentile(boot['ALADIN'] - boot[m], [2.5, 97.5])*100, 1)}")

    micro = {"stanford": {m: (micro_f1(pred[m], true), np.percentile([micro_f1(pred[m][i], true[i]) for i in draws], [2.5, 97.5])) for m in MODELS}}

    #AliveCor
    with open("./new_weights/alivecor/comparison.json") as f:
        alivecor = json.load(f)
    counts = collections.Counter(select_records("./data/CINC", "./new_weights/alivecor", 1000).values())
    print("AliveCor", counts, {m: np.round(np.array(alivecor[m]["aladin_minus_this"])*100, 1).tolist() for m in MODELS})

    #Noise Holter
    micro["alivecor"] = {m: (alivecor[m]["accuracy"], alivecor[m]["accuracy_ci"]) for m in MODELS} #one answer per recording: micro F1 is the accuracy
    holter, original = holter_means(MATCHED), holter_means(HOLTER)
    with open(MATCHED + ".json") as f:
        macros = json.load(f)
    macros = {m: macros[f"note or beats | {m} | macro"] for m in MODELS}
    ci = {m: {"mean": x["f1"]*100, "ci": [v*100 for v in x["f1_ci"]], "lead": [v*100 for v in x["aladin_minus_this"]]} for m, x in macros.items()}
    micro["holter"] = {m: (macros[m]["micro_f1"], macros[m]["micro_f1_ci"]) for m in MODELS}
    micro_row = lambda d: row("Micro F1", "", [micro[d][m][0] for m in MODELS], [micro[d][m][1] for m in MODELS])
    mean = lambda r: float(np.mean([x["f1"] for x in r.values()]))
    assert all(abs(mean(holter[m])*100 - ci[m]["mean"]) < 0.051 for m in MODELS)

    lines = [r"\midrule", r"\multicolumn{12}{l}{\textbf{Stanford} (held-out test set; 98 patients, 30-s recordings)} \\"]
    lines += [row(NAMES[c], true[:, k].sum(), [stanford[m]["f1"][k] for m in MODELS]) for k, c in enumerate(CLASSES)]
    lines += [r"\addlinespace[2pt]", row("Macro F1", "", [stanford[m]["mean_f1"] for m in MODELS], [stanford[m]["ci"] for m in MODELS]), micro_row("stanford")]
    lines += [r"\midrule", r"\multicolumn{12}{l}{\textbf{AliveCor} (CinC 2017; 1{,}000 recordings)} \\"]
    lines += [row({"Normal": "Normal sinus rhythm", "AF": "AF", "Other": "Other rhythm"}.get(c, c), counts[k], [alivecor[m]["f1"][c] for m in MODELS]) for c, k in zip(ALIVECOR, LABELS)]
    lines += [r"\addlinespace[2pt]", row("Macro F1", "", [alivecor[m]["mean_f1"] for m in MODELS], [alivecor[m]["ci"] for m in MODELS]), micro_row("alivecor")]
    lines += [r"\midrule", r"\multicolumn{12}{l}{\textbf{Noise Holter}\tnote{a} (Clean + N1 + N2; 3{,}260 recordings, 197 patients)} \\"]
    lines += [row({"noise": "Noise (N2)", "AV block": r"AV block\tnote{b}"}.get(c, NAMES.get(c)), sum(holter["ALADIN"][c]["tp_fp_fn"][::2]), [holter[m][c]["f1"] for m in MODELS]) for c in holter["ALADIN"]]
    lines += [r"\addlinespace[2pt]", row("Macro F1", "", [mean(holter[m]) for m in MODELS], [[x/100 for x in ci[m]["ci"]] for m in MODELS]), micro_row("holter"),
              row(r"Macro F1, original leads\tnote{c}", "", [mean(original[m]) for m in MODELS])]
    table = r"""% Requires: \usepackage{booktabs} and \usepackage[flushleft]{threeparttable}
\begin{table*}[!t]
\centering
\begin{threeparttable}
\caption{F1 scores (\%) of the supervised baselines, the foundation models, and ALADIN with its ablations on the internal Stanford test set and two external datasets.}
\label{tab:benchmark}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lrcccccccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Supervised} & \multicolumn{4}{c}{Foundation models} & \multicolumn{4}{c}{ALADIN and ablations} \\
\cmidrule(lr){3-4} \cmidrule(lr){5-8} \cmidrule(l){9-12}
 & $n$ & ResNet & \shortstack{1D ViT-\\Tiny} & ECGFounder & ST-MEM & ECG-FM & ECG-JEPA & \shortstack{NALA +\\MLP} & \shortstack{NALA +\\logit transf.} & \shortstack{NALA +\\beat transf.} & ALADIN \\
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\scriptsize
\item Bold: highest score in the row; underlined: second highest. $n$: number of recordings with the class. Macro F1: unweighted mean over the classes of the dataset; micro F1: all decisions of the dataset pooled, equal to accuracy for AliveCor, where every recording has one class [95\% confidence interval], from 2{,}000 bootstrap samples of patients (AliveCor: recordings). The ablation classifiers and baseline models were trained or fine-tuned on the Stanford training patients only. The 95\% confidence interval of the paired difference in macro F1 between ALADIN and every other model excludes zero on all three datasets. AF: atrial fibrillation; AV: atrioventricular; SVT: supraventricular tachycardia; VT: ventricular tachycardia.
\item[a] Recordings of at least 10~s. A rhythm is present in a recording if it occurs in at least one 10-s window. For all models, a window is noise if either lead is, noisy windows are given no rhythm, and rhythms are taken from the least noisy lead. These rules for combining the leads were chosen after inspecting results on this dataset.
\item[b] The database contains no AV block labels in N1 and N2 recordings.
\item[c] Leads combined as initially specified: noise and rhythm probabilities averaged over the leads (ALADIN: rhythms from the least noisy lead), and rhythms also reported in noisy windows.
\end{tablenotes}
\end{threeparttable}
\end{table*}
"""
    assert all(l.count("&") == 11 for l in lines if l.endswith(r"\\") and not l.startswith(r"\multicolumn"))
    with open("./new_weights/results_table.tex", "w") as f:
        f.write(table)
    print(table)

    #only the macro F1, with the lead of ALADIN
    titles = {"ALADIN": "ALADIN", "ViT-Tiny": "1D ViT-Tiny", "NALA-MLP": "NALA + MLP", "LogitTransformer": "NALA + logit transformer", "BeatTransformer": "NALA + beat transformer"}
    groups = {"ResNet": "Supervised", "ECGFounder": "Foundation models", "NALA-MLP": "ALADIN and ablations"}
    rows, table_parts = [], {}
    for m in MODELS:
        if m in groups:
            rows += [r"\addlinespace[2pt]"]*bool(rows) + [rf"\multicolumn{{7}}{{l}}{{\textit{{{groups[m]}}}}} \\"]
        for lead in (np.percentile(boot["ALADIN"] - boot[m], 2.5), alivecor[m]["aladin_minus_this"][1], ci[m]["lead"][1]):
            assert m == "ALADIN" or lead > 0, "the note on significance of F1 is not correct"
        parts = [(stanford[m]["mean_f1"], stanford[m]["ci"]), micro["stanford"][m], (alivecor[m]["mean_f1"], alivecor[m]["ci"]), micro["alivecor"][m], (macros[m]["f1"], macros[m]["f1_ci"]), micro["holter"][m]]
        table_parts[m] = parts
        cells = [f"BOLD{j}|{v*100:.1f}| [{c[0]*100:.1f}--{c[1]*100:.1f}]" for j, (v, c) in enumerate(parts)]
        rows.append(r"\quad " + titles.get(m, m) + " & " + " & ".join(cells) + r" \\")
    #bold: highest score in the column, underlined: second highest, asterisk: ALADIN is significantly better than that model
    micro_boot = {m: [micro_f1(pred[m][i], true[i]) for i in draws] for m in MODELS}
    leads = [lambda m: paired(stanford["ALADIN"]["mean_f1"], stanford[m]["mean_f1"], boot["ALADIN"], boot[m]), lambda m: paired(micro["stanford"]["ALADIN"][0], micro["stanford"][m][0], micro_boot["ALADIN"], micro_boot[m]),
             lambda m: alivecor[m]["lead_macro"], lambda m: alivecor[m]["lead_micro"], lambda m: macros[m]["lead_macro"], lambda m: macros[m]["lead_micro"]]
    for j, lead in enumerate(leads):
        ranking = sorted(MODELS, key=lambda m: -table_parts[m][j][0])
        assert ranking[0] == "ALADIN"
        d = lead(ranking[1])
        print(f"RUNNER-UP {('Stanford', 'AliveCor', 'Noise Holter')[j//2]} {('macro', 'micro')[j%2]}: {ranking[1]}, ALADIN {d[0]*100:+.1f} [{d[1]*100:+.1f} to {d[2]*100:+.1f}], p = {d[3]:.4f}")
        print("    not significant against:", [(m, f"{lead(m)[0]*100:+.1f} [{lead(m)[1]*100:+.1f} to {lead(m)[2]*100:+.1f}]") for m in ranking[1:] if lead(m)[1] <= 0])
        for k, r in enumerate(rows):
            x = re.search(rf"BOLD{j}\|([-\d.]+)\|", r)
            if x:
                name = r.split(" & ")[0].replace(r"\quad ", "")
                new = rf"\textbf{{{x[1]}}}" + ("$^{*}$" if d[1] > 0 else "") if name == "ALADIN" else rf"\underline{{{x[1]}}}" if name == titles.get(ranking[1], ranking[1]) else x[1]
                rows[k] = r.replace(x[0], new)
    macro = r"""% Requires: \usepackage{booktabs} and \usepackage[flushleft]{threeparttable}
\begin{table*}[!t]
\centering
\begin{threeparttable}
\caption{Macro and micro F1 scores (\%) of the supervised baselines, the foundation models, and ALADIN with its ablations on the internal Stanford test set and two external datasets.}
\label{tab:benchmark_macro}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{Stanford (internal)} & \multicolumn{2}{c}{AliveCor (external)} & \multicolumn{2}{c}{Noise Holter (external)\tnote{a}} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(l){6-7}
Model & Macro F1 & Micro F1 & Macro F1 & Micro F1 & Macro F1 & Micro F1 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item Values are F1 scores [95\% confidence interval]. Macro F1: unweighted mean over 13 classes (Stanford, 98 patients), 4 classes (AliveCor, 1{,}000 recordings) and 7 classes (Noise Holter, 3{,}260 recordings from 197 patients). Confidence intervals from 2{,}000 bootstrap samples of patients (AliveCor: recordings). Micro F1: all decisions of a dataset pooled, so that frequent classes weigh more; for AliveCor, where every recording has one class, it equals accuracy. 1D ViT-Tiny: 12 layers, 3 heads, width 192, with patches of 100~ms. The confidence interval of the paired difference in macro F1 between ALADIN and every other model excludes zero on all three datasets. Bold: highest score in the column; underlined: second highest. $^{*}$ALADIN significantly better than the second-highest model (95\% confidence interval of the paired bootstrap difference excludes zero).
\item[a] Clean, N1 and N2 recordings of at least 10~s; only N2 counts as noise. For all models, a window is noise if either lead is, noisy windows are given no rhythm, and rhythms are taken from the least noisy lead. These rules for combining the leads were chosen after inspecting results on this dataset.
\end{tablenotes}
\end{threeparttable}
\end{table*}
"""
    with open("./new_weights/results_table_macro.tex", "w") as f:
        f.write(macro)
