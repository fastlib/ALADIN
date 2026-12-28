"""
Plot Noise Holter windows where ALADIN calls SVT without finding P waves, both leads, with the P waves it finds (blue) and its
probability for a P wave (line under each ECG, dotted: threshold 0.25). The lead that was used for the rhythm is marked.
Run from the root of the repository: python benchmark/plot_missing_p.py
"""
import glob
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

from noise_holter import load_annotations
from noise_holter_aladin import windows_with

INK, MUTED, BLUE = "#1f1f1d", "#77756e", "#2563a8"
PATIENTS = ["149", "152", "178", "017"]


if __name__ == "__main__":
    folder, = glob.glob("./data/noise-holter-database-a*")
    outputs = {}
    for path in glob.glob("./new_weights/noise_holter/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    with open("./new_weights/noise_holter/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    found = {}
    for s in load_annotations(folder):
        if str(s["patient"]) not in PATIENTS or s["quality"] != "Clean" or s["length"] < 2000 or s["leads"] < 2:
            continue
        leads = [outputs[s["record"], k] for k in range(2)]
        chosen = int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads]))
        svt = windows_with(leads[chosen], ["SVT"], s["windows"])
        for w in range(s["windows"]):
            q = [[b for b in beats[s["record"], k]["qrs"] if w*2000 <= b["r"] < (w + 1)*2000] for k in range(2)]
            if min(len(x) for x in q) < 5 or s["labels"]["AFIB/AFL"][w] or s["labels"]["SVT"][w]:
                continue
            share, rate = [np.mean([bool(b["p"]) for b in x]) for x in q], 12000/np.median(np.diff([b["r"] for b in q[chosen]]))
            group = "missing" if svt[w] and share[chosen] < 0.5 else "slow" if rate < 95 and min(share) > 0.8 else None
            if group:
                found.setdefault((str(s["patient"]), group), []).append((s["record"], w, chosen, share, rate))
    #the window in the middle of every list, sorted by heart rate, so that it is not a selected example
    middle = lambda x: sorted(x, key=lambda r: r[4])[len(x)//2]
    panels = [(p, g, middle(found[p, g])) for p in PATIENTS for g in (("slow", "missing") if p == "152" else ("missing",)) if (p, g) in found]
    fig, axes = plt.subplots(2*len(panels), 1, figsize=(15, 4.1*len(panels)), gridspec_kw={"hspace": 0.5})
    sos = butter(2, [0.5, 40], "bandpass", fs=200, output="sos")
    for j, (patient, group, (record, w, chosen, share, rate)) in enumerate(panels):
        ecg = wfdb.rdrecord(f"{folder}/segments/{record}").p_signal
        for k in range(2):
            ax, t = axes[2*j + k], np.arange(2000)/200
            x = sosfiltfilt(sos, np.nan_to_num(ecg[:, k]))[w*2000:(w + 1)*2000]
            low, high = np.percentile(x, [0.3, 99.7])
            x, d = (x - low)/(high - low), beats[record, k]
            ax.plot(t, x, color=INK, lw=0.9)
            for p in d["p"]:
                a, b = int(p["onset"]) - w*2000, int(p["offset"]) - w*2000
                if b > 0 and a < 2000:
                    ax.axvspan(max(a, 0)/200, min(b, 2000)/200, color=BLUE, alpha=0.28, lw=0)
            probability = np.asarray(d["delineations"]["p"]["logits"], dtype=float)[w*2000:(w + 1)*2000]
            ax.plot(t, -0.5 + 0.35*probability, color=BLUE, lw=1)
            ax.axhline(-0.5 + 0.35*0.25, color=MUTED, lw=0.7, ls=":")
            ax.set(xlim=(0, 10), ylim=(-0.55, 1.12), yticks=[])
            ax.set_xticks(np.arange(0, 10.1, 1), [f"{v:.0f} s" for v in np.arange(0, 10.1, 1)] if k else [])
            ax.grid(axis="x", color="#e6e4df", lw=0.6)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.set_ylabel(f"Lead {'AB'[k]}" + ("\n(used)" if k == chosen else ""), rotation=0, ha="right", va="center", color=INK, weight="bold" if k == chosen else "normal")
            title = f"Patient {patient}, {record}, {rate:.0f} bpm, " + ("P waves found, for comparison" if group == "slow" else "called SVT")
            ax.set_title((title + "   |   " if k == 0 else "") + f"P wave in {share[k]*100:.0f}% of beats", loc="left", fontsize=10.5, color=INK)
    fig.savefig("./new_weights/noise_holter/missing_p_waves.png", dpi=110, bbox_inches="tight")
    print([(p, g, x[0], len(found[p, g])) for p, g, x in panels])
