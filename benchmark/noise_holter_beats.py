"""
VT, bigeminy and trigeminy in the Noise Holter Database with labels that also use the symbol of every beat, for all models,
on clean segments of at least 10 s. The text notes alone (noise_holter.py) miss many episodes.

VT:         note TachyV, or at least 3 beats V in a row at more than 100 bpm
Bigeminy:   note BgV, or beats with at least the pattern NVNVNV
Trigeminy:  note TgV, or beats with at least the pattern NVNNVNNV
N and V are the symbols of the database (42 other beats have the note VPB, but it belongs to the V before them); supraventricular beats (A) interrupt a pattern. A window is positive if this covers
at least 1 s, and is left out if a pattern covers less. Windows with only supraventricular bi- or trigeminy are left out, as
before. The mean F1 is that of noise and six rhythms, with confidence intervals by resampling patients.
With --without-overlap, segments that repeat the signal of a longer segment are left out (first run noise_holter_overlap.py).

Run from the root of the repository: python benchmark/noise_holter_beats.py
"""
import argparse
import collections
import glob
import json
import pickle
import re

import numpy as np
import wfdb

from noise_holter import AVB, NOISE, decisions, load_annotations
from noise_holter_aladin import NAMES, windows_with
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW

MODELS = ["ALADIN", "ECGFounder", "ST-MEM", "ECG-FM", "ECG-JEPA", "ResNet", "LogitTransformer", "BeatTransformer"]
RHYTHMS = ["AFIB/AFL", "AV block", "BIGEMINY", "TRIGEMINY", "SVT", "VT"]
PATTERNS = {"BIGEMINY": r"(?:NV){3,}", "TRIGEMINY": r"NV(?:NNV){2,}", "VT": r"V{3,}"}


def episodes(rhythm, sample, symbol):
    """(onset, offset) of the first and last beat of every pattern"""
    text = "".join(s if s in "NV" else "x" for s in symbol)
    found = [(m.start(), m.end() - 1) for m in re.finditer(PATTERNS[rhythm], text)]
    if rhythm == "VT":
        found = [(a, b) for a, b in found if 60*FS/np.median(np.diff(sample[a:b+1])) > 100]
    return [(sample[a], sample[b]) for a, b in found]


def f1(tp, fp, fn):
    return 2*tp/np.maximum(2*tp + fp + fn, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score all models with labels that use the symbol of every beat")
    parser.add_argument("--without-overlap", action="store_true")
    args = parser.parse_args()
    folder, = glob.glob("./data/noise-holter-database-a*")
    segments = load_annotations(folder)
    outputs = {}
    for path in glob.glob("./new_weights/noise_holter/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    n = np.array([s["windows"] for s in segments])
    index = np.repeat(np.arange(len(segments)), n)
    names, person = np.unique([s["patient"] for s in segments], return_inverse=True)
    quality = np.array([s["quality"] for s in segments])
    clean = ((quality == "Clean") & np.array([s["length"] >= WINDOW for s in segments]))[index]

    keep = np.ones(len(segments), dtype=bool)
    if args.without_overlap:
        with open("./new_weights/noise_holter/overlapping_segments.json") as f:
            drop = set(json.load(f))
        keep = np.array([s["record"] not in drop for s in segments])
        clean &= keep[index]

    #labels: {rhythm: (true, use)} per window
    labels = {"note": {}, "note or beats": {}}
    symbols = collections.Counter()
    covered = {r: [] for r in PATTERNS}
    for s in segments:
        a = wfdb.rdann(f"{folder}/segments/{s['record']}", "atr")
        symbols.update(a.symbol)
        for r in PATTERNS:
            mask = np.zeros(max(s["length"], WINDOW), dtype=bool)
            for onset, offset in episodes(r, a.sample, a.symbol):
                mask[onset:offset] = True
            covered[r] += mask[:s["windows"]*WINDOW].reshape(-1, WINDOW).sum(1).tolist()
    print("symbols:", dict(symbols))
    for r in RHYTHMS:
        if r == "AV block":
            true, ignore = np.array([s["avb"] for s in segments])[index], np.zeros(len(index), dtype=bool)
        else:
            true, ignore = (np.concatenate([s[k][r] for s in segments]) for k in ("labels", "ignore"))
        labels["note"][r] = labels["note or beats"][r] = (true, clean & ~(ignore & ~true))
        if r in PATTERNS:
            c = np.array(covered[r])
            both = true | (c >= MIN_OVERLAP)
            labels["note or beats"][r] = (both, clean & ~((ignore | (c > 0)) & ~both))
            old, use = labels["note"][r]
            print(f"{r}: note {(old & use).sum()} windows, {len(set(person[index][old & use]))} patients | note or beats {(both & use).sum()} windows, {len(set(person[index][both & use]))} patients | "
                  f"note without pattern {(old & use & (c < MIN_OVERLAP)).sum()}")

    #decisions of every model
    predictions = {}
    for m in MODELS:
        if m == "ALADIN":
            leads = [[outputs[s["record"], k] for k in range(s["leads"])] for s in segments]
            chosen = [l[int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in l]))] for l in leads]
            predictions[m] = {r: np.concatenate([windows_with(o, NAMES[r], s["windows"]) for s, o in zip(segments, chosen)]) for r in RHYTHMS}
            predictions[m]["noise"] = np.array([np.mean([windows_with(o, NAMES["NOISE"], s["windows"]) for o in l]) > 0.5 for s, l in zip(segments, leads)])
        else:
            p = np.load(f"./new_weights/noise_holter/probabilities_{m}.npz")["p"]
            d = decisions(p)
            predictions[m] = {r: d[:, AVB].any(1) if r == "AV block" else d[:, CLASSES.index(r)] for r in RHYTHMS}
            predictions[m]["noise"] = decisions(np.add.reduceat(p, np.append(0, np.cumsum(n)[:-1]))/n[:, None])[:, NOISE]

    rng = np.random.default_rng(0)
    draws = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(2000)]) #times every patient is drawn
    results = {}
    for title, label in labels.items():
        value, boot = {}, {}
        for m in MODELS:
            for r in ["noise", *RHYTHMS]:
                true, use = (quality == "N2", keep) if r == "noise" else label[r]
                who, pred = (person if r == "noise" else person[index])[use], predictions[m][r][use]
                counts = np.stack([np.bincount(who[x], minlength=len(names)) for x in (pred & true[use], pred & ~true[use], ~pred & true[use])], 1)
                value[m, r] = f1(*counts.sum(0))
                boot[m, r] = f1(*(draws @ counts).T)
                results[f"{title} | {m} | {r}"] = {"tp_fp_fn": counts.sum(0).tolist(), "f1": float(value[m, r]), "ci": np.percentile(boot[m, r], [2.5, 97.5]).tolist()}
        print(f"\nLabel: {title}\n{'F1':10s}" + "".join(f"{m:>18s}" for m in MODELS))
        for r in ["noise", *RHYTHMS]:
            print(f"{r:10s}" + "".join(f"{value[m, r]*100:7.1f} [{np.percentile(boot[m, r], 2.5)*100:3.0f}-{np.percentile(boot[m, r], 97.5)*100:3.0f}]" + " " for m in MODELS))
        mean = {m: np.mean([boot[m, r] for r in ["noise", *RHYTHMS]], 0) for m in MODELS}
        for m in MODELS:
            v = np.mean([value[m, r] for r in ["noise", *RHYTHMS]])
            d = mean["ALADIN"] - mean[m]
            ci, lead = np.percentile(mean[m], [2.5, 97.5]), np.mean([value["ALADIN", r] for r in ["noise", *RHYTHMS]]) - v
            results[f"{title} | {m} | mean"] = {"f1": float(v), "ci": ci.tolist(), "aladin_minus_this": [float(lead), *np.percentile(d, [2.5, 97.5]).tolist()]}
            print(f"mean {m:18s} {v*100:.1f} [{ci[0]*100:.1f}-{ci[1]*100:.1f}] | ALADIN minus this {lead*100:+.1f} [{np.percentile(d, 2.5)*100:+.1f} to {np.percentile(d, 97.5)*100:+.1f}]")
        for r in PATTERNS:
            print(r, "ALADIN tp/fp/fn", results[f"{title} | ALADIN | {r}"]["tp_fp_fn"], "ECGFounder", results[f"{title} | ECGFounder | {r}"]["tp_fp_fn"])
    with open(f"./new_weights/noise_holter/results_beats{'_without_overlap' if args.without_overlap else ''}.json", "w") as f:
        json.dump(results, f, indent=1)
