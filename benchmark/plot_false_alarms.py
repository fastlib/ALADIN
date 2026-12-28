"""
Plot windows of the Noise Holter Database (clean segments) in which ALADIN finds VT, SVT or trigeminy but the annotation
does not. Selection without looking at the ECG: the 6 patients with the most of these windows, and of each the middle one.
Run from the root of the repository, after cache_aladin_batches.py: python benchmark/plot_false_alarms.py
"""
import glob
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb

from noise_holter import load_annotations
from noise_holter_aladin import NAMES, windows_with
from train_stanford import FS, WINDOW

OUTPUT = "./new_weights/noise_holter/false_alarms"
INK, MUTED, SHADE, ABNORMAL = "#1f1f1e", "#6b6a66", "#f3d9c4", "#c2410c"


def false_alarms(segments, outputs, rhythm):
    found = {}
    for s in segments:
        if s["quality"] != "Clean" or s["length"] < WINDOW:
            continue
        leads = [outputs[s["record"], k] for k in range(s["leads"])]
        lead = int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads])) #as noise_holter_aladin.py
        pred = windows_with(leads[lead], NAMES[rhythm], s["windows"])
        for j in np.flatnonzero(pred & ~np.array(s["labels"][rhythm]) & ~np.array(s["ignore"][rhythm])):
            found.setdefault(s["patient"], []).append((s["record"], int(j), lead))
    return dict(sorted(found.items(), key=lambda kv: -len(kv[1])))


def short(symbol, note):
    note = note.strip().split(" C.I.")[0].replace("PR ", "").replace("CP ", "").strip()
    return symbol if note == "" else note


def plot(folder, outputs, rhythm, found, n=6):
    chosen = [(p, w, w[len(w)//2]) for p, w in list(found.items())[:n]]
    fig, axes = plt.subplots(len(chosen), 1, figsize=(15, 2.35*len(chosen) + 0.9), dpi=130)
    for ax, (patient, windows, (record, j, lead)) in zip(np.atleast_1d(axes), chosen):
        path = os.path.join(folder, "segments", record)
        signal, o = wfdb.rdrecord(path), outputs[record, lead]
        a, b = j*WINDOW, (j + 1)*WINDOW
        x = signal.p_signal[a:b, lead]
        x = x - np.median(x)
        low, high = np.percentile(x, 0.2), np.percentile(x, 99.8)
        span = max(high - low, 0.5)
        ax.set_ylim(low - 0.12*span, high + 0.44*span)
        spans = [d for d in o["diagnosis"] if d["name"] in NAMES[rhythm] and d["onset"] < b and d["offset"] > a]
        for d in spans:
            ax.axvspan((max(a, d["onset"]) - a)/FS, (min(b, d["offset"]) - a)/FS, color=SHADE, lw=0)
        ax.plot(np.arange(len(x))/FS, x, color=INK, lw=0.9)
        for r, abnormal in zip(o["r"], o["abnormal"]):
            if a <= r < b:
                ax.text((r - a)/FS, high + 0.13*span, "Abn" if abnormal else "N", fontsize=7.5, ha="center", va="center",
                        color=ABNORMAL if abnormal else MUTED, weight="bold" if abnormal else "normal")
                ax.plot([(r - a)/FS]*2, [high + 0.02*span, high + 0.065*span], color=ABNORMAL if abnormal else MUTED, lw=1.2)
        for y, row in ((0.31, "Database"), (0.13, "ALADIN")):
            ax.text(-0.008, high + y*span, row, transform=ax.get_yaxis_transform(), fontsize=8, color=INK, ha="right", va="center", weight="bold")
        annotation, free = wfdb.rdann(path, "atr"), -1 #free: where the next text fits
        for sample, symbol, note in zip(annotation.sample, annotation.symbol, annotation.aux_note):
            t = (sample - a)/FS
            width = 0.05*len(short(symbol, note)) + 0.08
            if 0 <= t < 10 and t - width/2 > free:
                ax.text(t, high + 0.31*span, short(symbol, note), fontsize=7.5, color=INK, ha="center", va="center")
                free = t + width/2
        events = signal.comments[0].split("EVENTS:")[1].strip()
        others = sorted({d["name"] for d in o["diagnosis"] + o["subdiagnosis"] if d["name"] not in NAMES[rhythm] and min(d["offset"], b) - max(d["onset"], a) >= FS})
        rate = [f"{60*FS/np.median(np.diff(r)):.0f} bpm" for d in spans for r in [np.array([r for r in o["r"] if d["onset"] <= r <= d["offset"]])] if len(r) > 1][:1]
        ax.set_title(f"Patient {patient} ({len(windows)} false alarms) · {record}, {j*10}-{(j+1)*10} s · {rhythm} at {' '.join(rate)}, lead {signal.sig_name[lead]}" +
                     (f" · ALADIN also: {', '.join(others)}" if others else "") + f" · Annotated in this segment: {events}", fontsize=8.5, loc="left", color=INK)
        ax.set_xlim(0, 10)
        ax.set_xticks(range(11))
        ax.tick_params(labelsize=7.5, colors=MUTED, length=2)
        ax.grid(axis="x", color="#e6e4df", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cfcdc6")
    axes[-1].set_xlabel("Time (s)", fontsize=8.5, color=MUTED)
    fig.suptitle(f"ALADIN finds {rhythm}, the annotation does not", x=0.012, y=0.995, ha="left", fontsize=13, color=INK, weight="bold")
    fig.text(0.012, 0.995 - 0.38/fig.get_figheight(), "Shaded: ALADIN's episode. ALADIN row: N = normal QRS, Abn (orange) = abnormal QRS. Database row: N = normal, V = ventricular, A/SV = supraventricular, BBB = bundle branch block; some left out if there is no room.",
             fontsize=8.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62/fig.get_figheight()), h_pad=0.9)
    path = os.path.join(OUTPUT, f"{rhythm.lower()}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    folder, = glob.glob("./data/noise-holter-database-a*")
    outputs = {}
    for path in glob.glob("./new_weights/noise_holter/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    segments = load_annotations(folder)
    os.makedirs(OUTPUT, exist_ok=True)
    for rhythm in ("VT", "SVT", "TRIGEMINY"):
        found = false_alarms(segments, outputs, rhythm)
        print(plot(folder, outputs, rhythm, found), sum(map(len, found.values())), "windows,", len(found), "patients")
