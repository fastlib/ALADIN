"""
VT, bigeminy and trigeminy in the Noise Holter Database with labels that also use the symbol of every beat, for all models,
on clean segments of at least 10 s. The text notes alone (noise_holter.py) miss many episodes.

VT:         note TachyV, or at least 3 beats V in a row at more than 100 bpm
Bigeminy:   note BgV, or beats with at least the pattern NVNVNV
Trigeminy:  note TgV, or beats with at least the pattern NVNNVNNV
N and V are the symbols of the database (42 other beats have the note VPB, but it belongs to the V before them); supraventricular beats (A) interrupt a pattern. A window is positive if this covers
at least 1 s, and is left out if a pattern covers less. Windows with only supraventricular bi- or trigeminy are left out, as
before. The mean F1 is that of noise and six rhythms, with confidence intervals by resampling patients.
With --level recording (one segment of the database) or patient, a rhythm is present if at least one clean window has it, for the
labels and the predictions. Without such a window, a recording or patient with windows that are left out is left out as well.
Noise is always scored per segment; the mean per patient is that of the six rhythms, without noise.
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

from mcc import mcc, paired
from noise_holter import AVB, NOISE, decisions, load_annotations
from noise_holter_aladin import NAMES, windows_with
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW

MODELS = ["ALADIN", "ECGFounder", "ST-MEM", "ECG-FM", "ECG-JEPA", "ResNet", "ViT-Tiny", "NALA-MLP", "LogitTransformer", "BeatTransformer"]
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
    parser.add_argument("--level", choices=["window", "recording", "patient"], default="window")
    parser.add_argument("--noise", choices=["N2", "N1+N2", "N2-vs-clean"], default="N2", help="segments that count as noise; N2-vs-clean leaves N1 out")
    parser.add_argument("--rhythms-in", choices=["Clean", "Clean+N1", "Clean+N1+N2"], default="Clean", help="segments on which the rhythms are scored")
    parser.add_argument("--include-short", action="store_true", help="also score rhythms on segments of 5 to 10 s, which the networks see extended to 10 s with zeros")
    parser.add_argument("--noise-min-10s", action="store_true", help="score noise only on segments of at least 10 s as well")
    parser.add_argument("--noise-lead", choices=["average", "any", "any-all"], default="average", help="ALADIN: noise on average over the leads, or a window is noise if one of the leads is. any-all: also the networks, with the maximum over the leads for the noise class")
    parser.add_argument("--no-rhythm-in-noise", choices=["none", "ALADIN", "all"], default="none", help="ALADIN or all models: no rhythms in a window that is noise")
    parser.add_argument("--network-lead", choices=["average", "least-noisy"], default="average", help="rhythms of the networks: average of the leads, or the lead with the lowest mean noise probability of that network in the recording, as for ALADIN")
    args = parser.parse_args()
    changed = args.noise_lead != "average" or args.no_rhythm_in_noise != "none"
    if changed:
        MODELS.append("ALADIN-before")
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
    clean = (np.isin(quality, args.rhythms_in.split("+")) & np.array([args.include_short or s["length"] >= WINDOW for s in segments]))[index]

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
        if m.startswith("ALADIN"):
            leads = [[outputs[s["record"], k] for k in range(s["leads"])] for s in segments]
            chosen = [l[int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in l]))] for l in leads]
            predictions[m] = {r: np.concatenate([windows_with(o, NAMES[r], s["windows"]) for s, o in zip(segments, chosen)]) for r in RHYTHMS}
            predictions[m]["noise"] = np.array([np.mean([windows_with(o, NAMES["NOISE"], s["windows"]) for o in l]) > 0.5 for s, l in zip(segments, leads)])
            if m == "ALADIN" and changed:
                combine = (lambda x: np.any(x, 0)) if args.noise_lead != "average" else (lambda x: np.mean(x, 0) > 0.5)
                noisy = [combine([windows_with(o, NAMES["NOISE"], s["windows"]) for o in l]) for s, l in zip(segments, leads)]
                if args.noise_lead != "average":
                    predictions[m]["noise"] = np.array([w.mean() > 0.5 for w in noisy])
                if args.no_rhythm_in_noise != "none":
                    predictions[m] = {r: x if r == "noise" else x & ~np.concatenate(noisy) for r, x in predictions[m].items()}
        else:
            p = np.load(f"./new_weights/noise_holter/probabilities_{m}.npz")["p"].copy()
            if args.noise_lead == "any-all" or args.network_lead == "least-noisy":
                per_lead = np.load(f"./new_weights/noise_holter/probabilities_per_lead_{m}.npz")["p"]
                assert np.allclose(np.nanmean(per_lead, 1), p, atol=1e-3)
                noise = np.nanmax(per_lead[..., NOISE], 1) if args.noise_lead == "any-all" else p[:, NOISE].copy()
                if args.network_lead == "least-noisy":
                    level = np.add.reduceat(per_lead[..., NOISE], np.append(0, np.cumsum(n)[:-1])) #[segments, leads], NaN for a missing lead
                    p = per_lead[np.arange(len(p)), np.nanargmin(level, 1)[index]]
                p[:, NOISE] = noise
            d = decisions(p)
            predictions[m] = {r: d[:, AVB].any(1) if r == "AV block" else d[:, CLASSES.index(r)] for r in RHYTHMS}
            if args.no_rhythm_in_noise == "all":
                predictions[m] = {r: x & ~d[:, NOISE] for r, x in predictions[m].items()}
            predictions[m]["noise"] = decisions(np.add.reduceat(p, np.append(0, np.cumsum(n)[:-1]))/n[:, None])[:, NOISE]

    if args.level != "window":
        group = index if args.level == "recording" else person[index]
        size = group.max() + 1
        present = lambda x: np.bincount(group[x], minlength=size) > 0
        for label in labels.values():
            for r, (true, use) in label.items():
                #clean windows that are left out: the rhythm is uncertain there
                positive, uncertain = present(true & use), present(clean & ~use)
                label[r] = (positive, present(use) & (positive | ~uncertain))
        predictions = {m: {r: x if r == "noise" else present(x & clean) for r, x in p.items()} for m, p in predictions.items()}
        for r, (true, use) in labels["note or beats"].items():
            print(f"{r}: {(true & use).sum()} of {use.sum()} {args.level}s")
    owner = {"window": person[index], "recording": person, "patient": np.arange(len(names))}[args.level]

    rng = np.random.default_rng(0)
    draws = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(2000)]) #times every patient is drawn
    averaged = RHYTHMS if args.level == "patient" else ["noise", *RHYTHMS]
    results = {}
    for title, label in labels.items():
        value, boot, value_mcc, boot_mcc = {}, {}, {}, {}
        per_patient = {}
        for m in MODELS:
            for r in ["noise", *RHYTHMS]:
                long = np.array([s["length"] >= WINDOW for s in segments]) | (not args.noise_min_10s)
                true, use = (np.isin(quality, ["N1", "N2"]) if args.noise == "N1+N2" else quality == "N2", keep & (quality != "N1") if args.noise == "N2-vs-clean" else keep & long) if r == "noise" else label[r]
                who, pred = (person if r == "noise" else owner)[use], predictions[m][r][use]
                counts = np.stack([np.bincount(who[x], minlength=len(names)) for x in (pred & true[use], pred & ~true[use], ~pred & true[use])], 1)
                negatives = np.bincount(who[~pred & ~true[use]], minlength=len(names))
                value_mcc[m, r] = mcc(*counts.sum(0), negatives.sum())
                boot_mcc[m, r] = mcc(*(draws @ counts).T, draws @ negatives)
                per_patient[m, r] = counts
                value[m, r] = f1(*counts.sum(0))
                boot[m, r] = f1(*(draws @ counts).T)
                results[f"{title} | {m} | {r}"] = {"tp_fp_fn": counts.sum(0).tolist(), "f1": float(value[m, r]), "ci": np.percentile(boot[m, r], [2.5, 97.5]).tolist()}
        print(f"\nLabel: {title}\n{'F1':10s}" + "".join(f"{m:>18s}" for m in MODELS))
        for r in ["noise", *RHYTHMS]:
            print(f"{r:10s}" + "".join(f"{value[m, r]*100:7.1f} [{np.percentile(boot[m, r], 2.5)*100:3.0f}-{np.percentile(boot[m, r], 97.5)*100:3.0f}]" + " " for m in MODELS))
        mean = {m: np.mean([boot[m, r] for r in averaged], 0) for m in MODELS}
        for m in MODELS:
            v = np.mean([value[m, r] for r in averaged])
            d = mean["ALADIN"] - mean[m]
            ci, lead = np.percentile(mean[m], [2.5, 97.5]), np.mean([value["ALADIN", r] for r in averaged]) - v
            results[f"{title} | {m} | mean"] = {"f1": float(v), "ci": ci.tolist(), "aladin_minus_this": [float(lead), *np.percentile(d, [2.5, 97.5]).tolist()]}
            macro = np.nanmean([boot_mcc[m, r] for r in averaged], 0)
            pooled = sum(per_patient[m, r] for r in averaged)
            pooled_aladin = sum(per_patient["ALADIN", r] for r in averaged)
            results[f"{title} | {m} | macro"] = {"lead_macro": paired(v + lead, v, mean["ALADIN"], mean[m]), "lead_micro": paired(f1(*pooled_aladin.sum(0)), f1(*pooled.sum(0)), f1(*(draws @ pooled_aladin).T), f1(*(draws @ pooled).T)),
                                                 "micro_f1": float(f1(*pooled.sum(0))), "micro_f1_ci": np.percentile(f1(*(draws @ pooled).T), [2.5, 97.5]).tolist(),
                                                 "f1": float(v), "f1_ci": ci.tolist(), "aladin_minus_this": [float(lead), *np.percentile(d, [2.5, 97.5]).tolist()],
                                                 "mcc": float(np.nanmean([value_mcc[m, r] for r in averaged])), "mcc_ci": np.percentile(macro, [2.5, 97.5]).tolist()}
            print(f"mean {m:18s} {v*100:.1f} [{ci[0]*100:.1f}-{ci[1]*100:.1f}] | ALADIN minus this {lead*100:+.1f} [{np.percentile(d, 2.5)*100:+.1f} to {np.percentile(d, 97.5)*100:+.1f}]")
        for r in PATTERNS:
            print(r, "ALADIN tp/fp/fn", results[f"{title} | ALADIN | {r}"]["tp_fp_fn"], "ECGFounder", results[f"{title} | ECGFounder | {r}"]["tp_fp_fn"])
    with open(f"./new_weights/noise_holter/results_beats{'' if args.level == 'window' else '_per_' + args.level}{ {'Clean': '', 'Clean+N1': '_with_N1', 'Clean+N1+N2': '_with_N1_N2'}[args.rhythms_in]}{'_min_10s' if args.noise_min_10s else ''}{'_with_short' if args.include_short else ''}{'' if args.noise == 'N2' else '_noise_' + args.noise}{ {'average': '', 'any': '_noise_any_lead', 'any-all': '_noise_any_lead_all'}[args.noise_lead]}{'' if args.no_rhythm_in_noise == 'none' else '_no_rhythm_in_noise_' + args.no_rhythm_in_noise}{'_least_noisy_lead' if args.network_lead == 'least-noisy' else ''}{'_without_overlap' if args.without_overlap else ''}.json", "w") as f:
        json.dump(results, f, indent=1)
