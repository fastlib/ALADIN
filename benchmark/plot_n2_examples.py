"""
Random examples of severe noise (N2, at least 10 s) of the Noise Holter Database with the delineations of ALADIN: recognised as
noise, not recognised, and with a false SVT. One recording per patient in a group, both leads, one window of 10 s: the first, or
the first with SVT. Run from the root of the repository: python benchmark/plot_n2_examples.py
"""
import glob
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb

from noise_holter import load_annotations
from noise_holter_aladin import NAMES, windows_with
from plot_segmentation import COLORS, INK, MUTED, draw, waves
from train_stanford import FS, WINDOW

NOISE = "#8a8880"
OUT = "./new_weights/noise_holter/n2_examples"

if __name__ == "__main__":
    folder, = glob.glob("./data/noise-holter-database-a*")
    with open("./new_weights/noise_holter/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    outputs = {}
    for path in glob.glob("./new_weights/noise_holter/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    groups = {"recognised as noise": [], "not recognised as noise": [], "false SVT": []}
    coverage = {k: [] for k in groups}
    for s in load_annotations(folder):
        if s["quality"] != "N2" or s["length"] < WINDOW:
            continue
        leads = [outputs[s["record"], k] for k in range(s["leads"])]
        used = int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads]))
        noise = np.mean([windows_with(o, NAMES["NOISE"], s["windows"]) for o in leads]) > 0.5
        svt = windows_with(leads[used], NAMES["SVT"], s["windows"]) & ~np.array(s["labels"]["SVT"]) & ~np.array(s["ignore"]["SVT"])
        names = ["recognised as noise" if noise else "not recognised as noise"] + ["false SVT"]*bool(svt.any())
        for g in names:
            groups[g].append((s, used, int(np.argmax(svt)) if g == "false SVT" else 0))
            coverage[g].append(np.mean([beats[s["record"], k]["delineations"]["noise"]["binary_mask"].mean() for k in range(s["leads"])]))
    rng = np.random.default_rng(0)
    for g, items in groups.items():
        print(f"{g}: {len(items)} recordings, {len({s['patient'] for s, *_ in items})} patients, ALADIN marks {np.mean(coverage[g])*100:.0f}% of the signal as noise")
        chosen, seen = [], set()
        for i in rng.permutation(len(items)):
            if items[i][0]["patient"] not in seen:
                seen.add(items[i][0]["patient"])
                chosen.append(items[i])
            if len(chosen) == 4:
                break
        rows = [(s, used, w, k) for s, used, w in chosen for k in range(s["leads"])]
        fig, axes = plt.subplots(len(rows), 1, figsize=(16, 1.5*len(rows) + 1.2), squeeze=False)
        for ax, (s, used, w, k) in zip(axes[:, 0], rows):
            d, signal = beats[s["record"], k], wfdb.rdrecord(f"{folder}/segments/{s['record']}")
            start, end = w*WINDOW, (w + 1)*WINDOW
            draw(ax, signal.p_signal[:, k], waves(d), start, end)
            low, high = ax.get_ylim()
            ax.set_ylim(low, high + 0.25*(high - low))
            edges = np.flatnonzero(np.diff(np.r_[0, d["delineations"]["noise"]["binary_mask"].astype(int), 0])).reshape(-1, 2)
            for a, b in edges:
                if a < end and b > start:
                    ax.plot([max(a, start)/FS, min(b, end)/FS], [high + 0.02*(high - low)]*2, color=NOISE, lw=5, solid_capstyle="butt")
            a = wfdb.rdann(f"{folder}/segments/{s['record']}", "atr")
            for r, symbol in zip(a.sample, a.symbol):
                if start <= r < end:
                    ax.text(r/FS, high + 0.17*(high - low), symbol, ha="center", va="center", fontsize=7, color=INK)
            found = sorted({x["name"] for x in outputs[s["record"], k]["diagnosis"] if x["onset"] < end and x["offset"] > start})
            ax.set_ylabel(f"Lead {signal.sig_name[k]}" + ("\n(used)" if k == used else ""), rotation=0, ha="right", va="center", fontsize=8, color=INK)
            events = signal.comments[0].split("EVENTS:")[1].strip()
            ax.set_title((f"{s['record']} · database events: {events} · " if k == 0 else "") + f"ALADIN: {', '.join(found) or 'no diagnosis'}", loc="left", fontsize=8.5, color=INK, pad=3)
            ax.set_xlim(start/FS, end/FS)
        axes[-1, 0].set_xlabel("Time (s)", fontsize=8, color=MUTED)
        height = fig.get_figheight()
        fig.text(0.012, 1 - 0.1/height, f"N2, {g} by ALADIN" if g != "false SVT" else "N2 with a false SVT by ALADIN", fontsize=13, weight="bold", color=INK, va="top")
        fig.text(0.012, 1 - 0.4/height, "Letters: beats in the database", fontsize=8.5, color=MUTED, va="top")
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.45, lw=0, label=m) for m, c in COLORS.items()] + [plt.Line2D([], [], color=NOISE, lw=5, label="Noise (bar on top)")], loc="upper right", ncols=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.55/height), h_pad=0.5)
        name = f"{OUT}_{g.replace(' ', '_')}"
        fig.savefig(name + ".pdf")
        fig.savefig(name + ".png", dpi=80)
        print(name, [s["record"] for s, *_ in chosen])
