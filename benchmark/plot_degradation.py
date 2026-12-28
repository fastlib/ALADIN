"""
Figure of the signal degradation experiment (degradation_stanford.py): 3 types of noise (columns) x macro F1, noise rate and
false positives (rows) against the SNR. Lines: mean over the repeats that are finished, bands: +- 1 standard deviation.

Per recording of 30 s, with the decisions of compare_30s_stanford.py (any of the 3 windows; ALADIN: at least 1 s).
- Macro F1: mean over the 12 rhythms. The class noise is left out, as a model that calls an ECG with added noise noise is not wrong.
- Noise rate: % of the 98 recordings that get the label noise (possibly next to a rhythm). 12 have this label without added noise.
- False positives: number of rhythm labels in the 98 recordings that are not in the annotation, noise not included.
The macro F1 with noise as 13th class (clean: the values of the Stanford table) is saved as well.

Run from the root of the repository: python benchmark/plot_degradation.py
"""
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from degradation_stanford import ABLATIONS, CLASSES, FOLDER, NETWORKS, NOISES, REPEATS, SNRS, WINDOW, load_aladin_outputs
from logit_transformer_stanford import ALADIN_NAMES, decide, f1_scores, recording_labels
from train_stanford import load_stanford

MODELS = ["ALADIN", *ABLATIONS, *NETWORKS]
TITLES = {"ALADIN": "ALADIN", "NALA-MLP": "NALA + MLP", "LogitTransformer": "NALA + logit transformer", "BeatTransformer": "NALA + beat transformer",
          "ResNet": "ResNet (supervised)", "ECGFounder": "ECGFounder (foundation model)"}
STYLE = {"ALADIN": ("#2a78d6", "o", "-"), "NALA-MLP": ("#eb6834", "s", "-"), "LogitTransformer": ("#1baf7a", "^", "-"), "BeatTransformer": ("#eda100", "D", "-"),
         "ResNet": ("#e87ba4", "v", "--"), "ECGFounder": ("#008300", "P", "--")}
NOISE_TITLES = {"bw": "Baseline wander", "em": "Electrode motion", "ma": "Muscle artefact"}
METRICS = {"macro_f1": "Macro F1 (%)", "noise_rate": "Noise rate (% of recordings)", "false_positives": "False positives (per 98 recordings)"}
NOISE = CLASSES.index("NOISE")


def aladin_labels(outputs):
    masks = np.zeros((len(outputs), len(CLASSES), 3*WINDOW), dtype=bool)
    for i, o in enumerate(outputs):
        for name, onset, offset in o["diagnosis"]:
            name = ALADIN_NAMES.get(name, name)
            if name in CLASSES:
                masks[i, CLASSES.index(name), max(0, onset):offset] = True
    return recording_labels(masks)


def network_labels(p):
    p = np.clip(p.reshape(-1, len(CLASSES)), 1e-12, 1 - 1e-12)
    return decide(np.log(p/(1 - p))).reshape(-1, 3, len(CLASSES)).any(1)


def scores(pred, true):
    f1, rhythms = f1_scores(pred, true), np.arange(len(CLASSES)) != NOISE
    return {"macro_f1": 100*np.nanmean(f1[rhythms]), "noise_rate": 100*pred[:, NOISE].mean(), "false_positives": int((pred & ~true)[:, rhythms].sum()),
            "macro_f1_13_classes": 100*np.nanmean(f1), "missed_rhythms": int((~pred & true)[:, rhythms].sum())}


if __name__ == "__main__":
    records, _, masks = load_stanford("./data/STANFORD")
    with open("./new_weights/stanford/split.json") as f:
        names = json.load(f)["held_out"]
    true = recording_labels(masks[[records.index(r) for r in names]])
    predictions = {"ALADIN": {c: aladin_labels(o) for c, o in load_aladin_outputs(names).items()}}
    for m in MODELS[1:]:
        path = os.path.join(FOLDER, f"probabilities_{m}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                saved = pickle.load(f)
            assert saved["names"] == names
            predictions[m] = {c: network_labels(p) for c, p in saved["p"].items()}
    models = [m for m in MODELS if m in predictions]
    #the same repeats for all models
    repeats = [r for r in range(REPEATS) if all((n, s, r) in predictions[m] for m in models for n in NOISES for s in SNRS)]
    print("repeats:", repeats, "models:", models)
    with open("./new_weights/stanford/comparison_30s.json") as f:
        table = json.load(f)["models"]
    results = {m: {"clean": scores(predictions[m][None, None, 0], true), **{n: {s: [scores(predictions[m][n, s, r], true) for r in repeats] for s in SNRS} for n in NOISES}} for m in models}
    for m in models:
        c = results[m]["clean"]
        print(f"{m:18s} clean: " + ", ".join(f"{k} {v:.1f}" for k, v in c.items()) + (f" | table {table[m]['mean_f1']*100:.1f}" if m in table else ""))
        if m in table:
            assert abs(table[m]["mean_f1"]*100 - c["macro_f1_13_classes"]) < 0.01, m
    with open(os.path.join(FOLDER, "results.json"), "w") as f:
        json.dump({"repeats": repeats, "results": results}, f, indent=1)

    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.8), sharex=True, sharey="row")
    x, clean = np.arange(len(SNRS)) + 1, 0
    for j, n in enumerate(NOISES):
        for i, (metric, label) in enumerate(METRICS.items()):
            ax = axes[i, j]
            for m in reversed(models): #ALADIN on top
                color, marker, line = STYLE[m]
                v = np.array([[q[metric] for q in results[m][n][s]] for s in SNRS])
                mean, sd = v.mean(1), v.std(1, ddof=1) if len(repeats) > 1 else np.zeros(len(SNRS))
                width = 2.2 if m == "ALADIN" else 1.3
                ax.plot([clean, *x], [results[m]["clean"][metric], *mean], line, color=color, marker=marker, ms=4.5 if m == "ALADIN" else 3.5, lw=width, mec="white", mew=0.5, label=TITLES[m])
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
            ax.grid(axis="y", color="#e6e6e3", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_ylim(0, 100 if metric == "noise_rate" else None)
            ax.set_xticks([clean, *x], ["Clean", *[f"{s}".replace("-", "\N{MINUS SIGN}") for s in SNRS]])
            if i == 0:
                ax.set_title(NOISE_TITLES[n], fontsize=9, fontweight="bold")
            if i == 2:
                ax.set_xlabel("SNR (dB)")
            if j == 0:
                ax.set_ylabel(label)
            ax.text(0.02, 1.02, "abcdefghi"[3*i+j], transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right")
    handles = dict(zip(*axes[0, 0].get_legend_handles_labels()[::-1]))
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend([handles[TITLES[m]] for m in models], [TITLES[m] for m in models], loc="lower center", ncol=3, frameon=False)
    for kind in ("pdf", "png"):
        fig.savefig(os.path.join(FOLDER, f"degradation.{kind}"), dpi=300)
    for metric in METRICS:
        print(f"\n{metric} (mean of {len(repeats)} repeats)\n{'':18s} clean " + " ".join(f"{n}{s:>4d}" for n in NOISES for s in SNRS))
        for m in models:
            print(f"{m:18s} {results[m]['clean'][metric]:5.1f} " + " ".join(f"{np.mean([q[metric] for q in results[m][n][s]]):6.1f}" for n in NOISES for s in SNRS))
