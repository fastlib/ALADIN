"""
Plot the P waves, QRS complexes and T waves that ALADIN (NALA) finds in a complete recording of the Noise Holter Database, for
every lead, with the interval between the end of the T wave and the start of the next P wave (TP).
Run from the root of the repository: python benchmark/plot_segmentation.py 151-004
"""
import argparse
import glob
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb

from train_stanford import FS

COLORS = {"P": "#1a8f5a", "QRS": "#2563a8", "T": "#d9730d"}
INK, MUTED = "#1f1f1d", "#74726b"


def waves(d):
    q = d["qrs"]
    return {"P": [(b["p"]["onset"], b["p"]["offset"]) for b in q if b["p"]], "QRS": [(b["onset"], b["offset"]) for b in q], "T": [(b["t"]["onset"], b["t"]["offset"]) for b in q if b["t"]]}


def draw(ax, x, found, start, end):
    y = x[start:end] - np.median(x[start:end])
    for name, regions in found.items():
        for a, b in regions:
            if a < end and b > start:
                ax.axvspan(max(a, start)/FS, min(b, end)/FS, color=COLORS[name], alpha=0.28, lw=0)
    ax.plot(np.arange(start, end)/FS, y, color=INK, lw=0.9)
    low, high = np.percentile(y, 0.1), np.percentile(y, 99.9)
    ax.set_ylim(low - 0.12*(high - low), high + 0.12*(high - low))
    ax.set_yticks([])
    ax.tick_params(labelsize=7, colors=MUTED, length=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cfcdc6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("record")
    parser.add_argument("--zoom", type=float, nargs=2, default=[30, 33], help="start and end (s) of the enlarged part")
    args = parser.parse_args()
    folder, = glob.glob("./data/noise-holter-database-a*")
    with open("./new_weights/noise_holter/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    signal = wfdb.rdrecord(f"{folder}/segments/{args.record}")
    n, leads = signal.sig_len, signal.n_sig
    rows = int(np.ceil(n/(10*FS)))
    fig, axes = plt.subplots(leads*(rows + 1), 1, figsize=(16, leads*(1.05*rows + 2.6) + 1), height_ratios=[2.6]*leads + [1.05]*(leads*rows), squeeze=False)
    axes = axes[:, 0]
    for k in range(leads):
        d = beats[args.record, k]
        found, x, q = waves(d), signal.p_signal[:, k], d["qrs"]
        ax, (a, b) = axes[k], (int(t*FS) for t in args.zoom)
        draw(ax, x, found, a, b)
        ax.set_xlim(a/FS, b/FS)
        low, high = ax.get_ylim()
        gaps = [(q[i-1]["t"]["offset"], q[i]["p"]["onset"]) for i in range(1, len(q)) if q[i]["p"] and q[i-1]["t"]]
        for u, v in gaps:
            if a <= u and v <= b:
                ax.text((u + v)/2/FS, high, f"{(v - u)*1000/FS:.0f} ms", ha="center", va="bottom", fontsize=8, color=INK)
        tp = np.array([v - u for u, v in gaps])*1000/FS
        ax.set_ylabel(f"Lead {signal.sig_name[k]}", rotation=0, ha="right", va="center", fontsize=9, color=INK)
        ax.set_title(f"Lead {signal.sig_name[k]}, enlarged: TP interval above each gap. Whole recording: mean TP {tp.mean():.0f} ms, range {tp.min():.0f} to {tp.max():.0f} ms", loc="left", fontsize=9, color=INK, pad=16)
        for j in range(rows):
            ax = axes[leads + j*leads + k]
            draw(ax, x, found, j*10*FS, min((j + 1)*10*FS, n))
            ax.set_xlim(j*10, (j + 1)*10)
            ax.set_xticks(range(j*10, (j + 1)*10 + 1))
            ax.set_ylabel(f"Lead {signal.sig_name[k]}", rotation=0, ha="right", va="center", fontsize=7.5, color=MUTED)
            if k < leads - 1:
                ax.set_xticklabels([])
    axes[-1].set_xlabel("Time (s)", fontsize=8, color=MUTED)
    height = fig.get_figheight()
    rate = 60*FS/np.median(np.diff([b["r"] for b in beats[args.record, 0]["qrs"]]))
    fig.text(0.012, 1 - 0.12/height, f"Segmentation by NALA · recording {args.record} · {rate:.0f} bpm", fontsize=13, weight="bold", color=INK, va="top")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.45, lw=0, label=f"{m} wave" if m != "QRS" else "QRS complex") for m, c in COLORS.items()], loc="upper right", ncols=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45/height), h_pad=0.4)
    out = f"./new_weights/noise_holter/segmentation_{args.record}"
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=75)
    print(out)
