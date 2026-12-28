"""
Plot the AP of every trial of search_transformers_stanford.py and the best AP so far.
Run from the root of the repository: python benchmark/plot_optuna_history.py beat (or logit)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, BLUE = "#1f1f1d", "#77756e", "#2563a8"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimization history of an Optuna search")
    parser.add_argument("kind", choices=["beat", "logit"])
    parser.add_argument("--extended", action="store_true", help="the search that was continued")
    args = parser.parse_args()
    folder = f"./new_weights/stanford/{args.kind}_transformer_optuna{'_extended' if args.extended else ''}"
    with open(f"{folder}/selection.json") as f:
        saved = json.load(f)
    trials = saved["trials"]
    complete = [(t["number"], t["ap"]*100) for t in trials if t["state"] == "COMPLETE"]
    #stopped trials: AP at the last fold that was finished, so on fewer patients
    stopped = [(t["number"], list(t["ap_per_fold_so_far"].values())[-1]*100) for t in trials if t["state"] == "PRUNED"]
    best = np.maximum.accumulate([t["ap"]*100 if t["state"] == "COMPLETE" else -np.inf for t in trials])
    low, high = np.floor(np.percentile([a for _, a in complete], 5)) - 1, max(a for _, a in complete + stopped) + 1.2

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.axhline(complete[0][1], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(len(trials) + 0.3, complete[0][1], f"current network\n{complete[0][1]:.1f}", fontsize=8.5, color=MUTED, va="center")
    ax.step(range(len(trials)), best, where="post", color=INK, lw=2, zorder=2, label="Best so far")
    ax.scatter(*zip(*complete), s=42, color=BLUE, edgecolor="white", lw=1, zorder=3, label=f"Complete trial, all 3 folds ({len(complete)})")
    ax.scatter(*zip(*stopped), s=30, marker="x", color=MUTED, lw=1.3, zorder=3, label=f"Stopped early, AP on the first 1 or 2 folds ({len(stopped)})")
    for number, ap in complete + stopped:
        if ap < low:
            ax.annotate(f"trial {number}\n{ap:.1f}", (number, low + 0.05), (number, low + 0.9), fontsize=8, color=MUTED, ha="center", arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9})
    ax.text(len(trials) + 0.3, best[-1], f"best\n{best[-1]:.1f}", fontsize=8.5, color=INK, va="center", weight="bold")
    ax.set(xlim=(-1.5, len(trials) + 0.2), ylim=(low, high), xlabel="Trial")
    ax.set_ylabel("Mean AP (%), cross-validation, seed 0")
    ax.set_title(f"Optuna search of the {args.kind} transformer", loc="left", fontsize=13, weight="bold", color=INK, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, frameon=False, fontsize=8.5, handletextpad=0.4)
    ax.grid(axis="y", color="#e6e4df", lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{folder}/optimization_history.png", dpi=160)
