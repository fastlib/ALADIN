"""
Plot complete recordings of the Noise Holter Database (clean segments) in which ALADIN finds VT, SVT or trigeminy in a window
of 10 s where the database does not, with the labels of noise_holter_beats.py. One PDF per rhythm and one page per patient:
the recording of the middle false alarm, chosen without looking at the ECG. Rows of 10 s are the scored windows.
With --all-svt: every recording in which ALADIN finds SVT and the database does not, one page per recording, with both leads and
the P waves that ALADIN finds.
Run from the root of the repository: python benchmark/plot_mismatches.py
"""
import argparse
import glob
import os
import pickle
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from matplotlib.backends.backend_pdf import PdfPages

from noise_holter import RHYTHMS, decisions, load_annotations
from noise_holter_aladin import NAMES, windows_with
from noise_holter_beats import PATTERNS, episodes
from plot_false_alarms import ABNORMAL, INK, MUTED, SHADE, short
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW

OUTPUT = "./new_weights/noise_holter/mismatches"
DATABASE = "#2563a8"
PWAVE = "#1a8f5a"


def load_segment(folder, s, outputs, rhythm):
    """Lead used, and per window whether ALADIN and the database have the rhythm (None: not scored); mask of the database"""
    a = wfdb.rdann(f"{folder}/segments/{s['record']}", "atr")
    size = max(s["length"], WINDOW)
    note, pattern = np.zeros(size, dtype=bool), np.zeros(size, dtype=bool)
    borders = np.append(a.sample, s["length"])
    for i, text in enumerate(a.aux_note):
        if re.search(RHYTHMS[rhythm][0], text):
            note[borders[i]:borders[i+1]] = True
    for onset, offset in episodes(rhythm, a.sample, a.symbol) if rhythm in PATTERNS else []:
        pattern[onset:offset] = True
    per_window = lambda m: m[:s["windows"]*WINDOW].reshape(-1, WINDOW).sum(1)
    true = np.array(s["labels"][rhythm]) | (per_window(pattern) >= MIN_OVERLAP)
    skip = (np.array(s["ignore"][rhythm]) | (per_window(pattern) > 0)) & ~true
    leads = [outputs[s["record"], k] for k in range(s["leads"])]
    lead = int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads]))
    return lead, windows_with(leads[lead], NAMES[rhythm], s["windows"]), true, skip, note | pattern, a


def regions(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2)


def page(folder, s, outputs, rhythm, info, n_false, beats=None, title=None):
    """beats: also show the other lead and the P waves of ALADIN"""
    lead, pred, true, skip, mask, a = info
    signal, o = wfdb.rdrecord(f"{folder}/segments/{s['record']}"), outputs[s["record"], lead]
    x = signal.p_signal[:, lead]
    rows = int(np.ceil(len(x)/WINDOW))
    fig, axes = plt.subplots(rows, 1, figsize=(16, (2.2 if beats else 1.55)*rows + 1.3), squeeze=False)
    found = [d for d in o["diagnosis"] if d["name"] in NAMES[rhythm]]
    for j, ax in enumerate(axes[:, 0]):
        start, end = j*WINDOW, min((j + 1)*WINDOW, len(x))
        y = x[start:end] - np.median(x[start:end])
        low, high = np.percentile(y, 0.2), np.percentile(y, 99.8)
        span = max(high - low, 0.5)
        ax.set_ylim(low - (1.35 if beats else 0.1)*span, high + 0.6*span)
        for k in range(s["leads"]) if beats else []:
            base = low - (0.06 if k == lead else 1.27)*span
            if k != lead:
                z = signal.p_signal[start:end, k] - np.median(signal.p_signal[start:end, k])
                bottom, top = np.percentile(z, 0.2), np.percentile(z, 99.8)
                ax.plot(np.arange(start, end)/FS, base + 0.06*span + (z - bottom)*0.95*span/max(top - bottom, 0.3), color=MUTED, lw=0.8)
            ax.text(-0.006, base + 0.5*span, f"Lead {signal.sig_name[k]}" + (" (used)" if k == lead else ""), transform=ax.get_yaxis_transform(), fontsize=6.5, ha="right", va="center", color=INK if k == lead else MUTED)
            for w in beats[s["record"], k]["p"]:
                if start <= w["onset"] < end:
                    ax.plot([w["onset"]/FS, w["offset"]/FS], [base]*2, color=PWAVE, lw=3, solid_capstyle="butt")
        for d in found:
            if d["onset"] < end and d["offset"] > start:
                ax.axvspan(max(start, d["onset"])/FS, min(end, d["offset"])/FS, color=SHADE, lw=0)
        for u, v in regions(mask[:len(x)]):
            if u < end and v > start:
                ax.plot([max(start, u)/FS, min(end, v)/FS], [high + 0.55*span]*2, color=DATABASE, lw=4, solid_capstyle="butt")
        ax.plot(np.arange(start, end)/FS, y, color=INK, lw=0.8)
        for r, abnormal in zip(o["r"], o["abnormal"]):
            if start <= r < end:
                color = ABNORMAL if abnormal else MUTED
                ax.text(r/FS, high + 0.16*span, "Abn" if abnormal else "N", fontsize=6.5, ha="center", va="center", color=color, weight="bold" if abnormal else "normal")
                ax.plot([r/FS]*2, [high + 0.03*span, high + 0.08*span], color=color, lw=1)
        free = -1
        for sample, symbol, text in zip(a.sample, a.symbol, a.aux_note):
            text = short(symbol, text)
            width = 0.045*len(text) + 0.07
            if start <= sample < end and sample/FS - width/2 > free:
                ax.text(sample/FS, high + 0.37*span, text, fontsize=6.5, ha="center", va="center", color=DATABASE if symbol == "V" else INK, weight="bold" if symbol == "V" else "normal")
                free = sample/FS + width/2
        for height, row in ((0.37, "Database"), (0.16, "ALADIN")):
            ax.text(-0.006, high + height*span, row, transform=ax.get_yaxis_transform(), fontsize=6.5, ha="right", va="center", color=INK, weight="bold")
        verdict = "" if j >= len(pred) else "not scored" if skip[j] else {(True, True): "both", (True, False): "FALSE ALARM", (False, True): "MISSED", (False, False): ""}[bool(pred[j]), bool(true[j])]
        ax.text(1.004, 0.5, verdict, transform=ax.transAxes, fontsize=7.5, va="center", color=ABNORMAL if verdict.isupper() else MUTED, weight="bold" if verdict.isupper() else "normal")
        ax.set_xlim(start/FS, (start + WINDOW)/FS)
        ax.set_xticks(range(start//FS, (start + WINDOW)//FS + 1))
        ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
        ax.grid(axis="x", color="#e6e4df", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cfcdc6")
    axes[-1, 0].set_xlabel("Time (s)", fontsize=8, color=MUTED)
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.12/height, title or f"{rhythm} · patient {s['patient']} · recording {s['record']}, lead {signal.sig_name[lead]} · {n_false} false alarm{'s' if n_false > 1 else ''} in this patient", fontsize=12.5, weight="bold", color=INK, va="top")
    fig.text(0.012, 1 - 0.42/height, f"Annotated in this recording: {signal.comments[0].split('EVENTS:')[1].strip()}. Shaded: {rhythm} according to ALADIN. Blue bar: {rhythm} according to the database. " +
             ("Green: P waves according to ALADIN. " if beats else "") +
             "N = normal, Abn = abnormal QRS, V = ventricular, A/SV = supraventricular, BBB = bundle branch block; some notes left out if there is no room.", fontsize=7.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.65/height), h_pad=0.5)
    return fig


def all_svt(folder, segments, outputs):
    with open("./new_weights/noise_holter/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    every = load_annotations(folder)
    first = dict(zip([s["record"] for s in every], np.cumsum([0] + [s["windows"] for s in every])))
    others = {m: decisions(np.load(f"./new_weights/noise_holter/probabilities_{m}.npz")["p"])[:, CLASSES.index("SVT")] for m in ("ECGFounder", "NALA-MLP", "ST-MEM")}
    items = []
    for s in segments:
        info = load_segment(folder, s, outputs, "SVT")
        lead, pred, true, skip = info[:4]
        if pred.any() and not true.any() and not skip.any():
            d = [d for d in outputs[s["record"], lead]["diagnosis"] if d["name"] == "SVT"]
            rr = [np.diff([q["r"] for q in beats[s["record"], lead]["qrs"] if a["onset"] <= q["r"] <= a["offset"]]) for a in d]
            rate = 60*FS/np.median(np.concatenate(rr))
            also = [m for m, p in others.items() if p[first[s["record"]]:first[s["record"]] + s["windows"]].any()]
            items.append((s, info, rate, also))
    count = {p: sum(s["patient"] == p for s, *_ in items) for p in {s["patient"] for s, *_ in items}}
    items.sort(key=lambda i: (-count[i[0]["patient"]], i[0]["patient"], i[0]["record"]))
    with PdfPages(f"{OUTPUT}/svt_all_false_alarms.pdf") as pdf, open(f"{OUTPUT}/svt_all_false_alarms.csv", "w") as f:
        f.write("page,patient,recording,seconds,windows_with_false_alarm,rate_bpm,also_svt,database_events\n")
        for i, (s, info, rate, also) in enumerate(items, 1):
            title = f"{i}/{len(items)} · patient {s['patient']} · recording {s['record']} · SVT at {rate:.0f} bpm in {info[1].sum()} of {s['windows']} windows · also called SVT by: {', '.join(also) or 'none'}"
            fig = page(folder, s, outputs, "SVT", info, count[s["patient"]], beats, title)
            pdf.savefig(fig)
            if i in (1, len(items)):
                fig.savefig(f"{OUTPUT}/svt_all_page_{i}.png", dpi=80)
            plt.close(fig)
            events = wfdb.rdheader(f"{folder}/segments/{s['record']}").comments[0].split("EVENTS:")[1].strip()
            f.write(f'{i},{s["patient"]},{s["record"]},{s["length"]/FS:.0f},{info[1].sum()},{rate:.0f},{"+".join(also)},"{events}"\n')
    print(len(items), "recordings:", dict(sorted(count.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot false alarms of ALADIN in the Noise Holter Database")
    parser.add_argument("--all-svt", action="store_true")
    args = parser.parse_args()
    folder, = glob.glob("./data/noise-holter-database-a*")
    outputs = {}
    for path in glob.glob("./new_weights/noise_holter/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    segments = [s for s in load_annotations(folder) if s["quality"] == "Clean" and s["length"] >= WINDOW]
    os.makedirs(OUTPUT, exist_ok=True)
    if args.all_svt:
        all_svt(folder, segments, outputs)
        raise SystemExit
    for rhythm in ("VT", "SVT", "TRIGEMINY"):
        wrong = {}
        for s in segments:
            info = load_segment(folder, s, outputs, rhythm)
            wrong.setdefault(s["patient"], []).extend((s, info) for _ in range((info[1] & ~info[2] & ~info[3]).sum()))
        wrong = dict(sorted(((k, v) for k, v in wrong.items() if v), key=lambda kv: -len(kv[1])))
        with PdfPages(f"{OUTPUT}/{rhythm.lower()}.pdf") as pdf:
            for i, items in enumerate(wrong.values()):
                fig = page(folder, items[len(items)//2][0], outputs, rhythm, items[len(items)//2][1], len(items))
                pdf.savefig(fig)
                if i == 0:
                    fig.savefig(f"{OUTPUT}/{rhythm.lower()}_first_page.png", dpi=110)
                plt.close(fig)
        print(rhythm, sum(map(len, wrong.values())), "false alarms:", {k: len(v) for k, v in wrong.items()})
