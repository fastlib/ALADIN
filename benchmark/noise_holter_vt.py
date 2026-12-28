"""
VT in the Noise Holter Database with two definitions of the label, for all models, on clean segments of at least 10 s.
note:  the text note TachyV, as in noise_holter.py
beats: also runs of at least 3 beats with symbol V at more than 100 bpm, which the database often labels per beat only
As before, a window is positive if VT covers at least 1 s; windows with only a shorter run are left out ("beats").
Run from the root of the repository: python benchmark/noise_holter_vt.py
"""
import glob
import json
import pickle

import numpy as np
import wfdb

from noise_holter import decisions, evaluate, load_annotations
from noise_holter_aladin import windows_with
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW


def runs(sample, symbol, n=3, bpm=100):
    """(onset, offset) of runs of at least n ventricular beats above the given rate"""
    out, start = [], None
    for i in range(len(symbol) + 1):
        if i < len(symbol) and symbol[i] == "V":
            start = i if start is None else start
        elif start is not None:
            if i - start >= n and 60*FS/np.median(np.diff(sample[start:i])) > bpm:
                out.append((sample[start], sample[i-1]))
            start = None
    return out


if __name__ == "__main__":
    folder, = glob.glob("./data/noise-holter-database-a*")
    segments = load_annotations(folder)
    outputs = {}
    for path in glob.glob("./new_weights/noise_holter/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    note = np.concatenate([s["labels"]["VT"] for s in segments])
    index = np.repeat(np.arange(len(segments)), [s["windows"] for s in segments])
    use = np.array([s["quality"] == "Clean" and s["length"] >= WINDOW for s in segments])[index]
    patient = np.array([s["patient"] for s in segments])[index]
    beats, touched, aladin = [], [], []
    for s in segments:
        a = wfdb.rdann(f"{folder}/segments/{s['record']}", "atr")
        mask = np.zeros(max(s["length"], WINDOW), dtype=bool)
        for onset, offset in runs(a.sample, a.symbol):
            mask[onset:offset] = True
        covered = mask[:s["windows"]*WINDOW].reshape(-1, WINDOW).sum(1)
        beats += (covered >= MIN_OVERLAP).tolist()
        touched += ((covered > 0) & (covered < MIN_OVERLAP)).tolist()
        leads = [outputs[s["record"], k] for k in range(s["leads"])]
        lead = int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads]))
        aladin += windows_with(leads[lead], ["VT"], s["windows"]).tolist()
    aladin, beats = np.array(aladin), np.array(beats) | note
    touched = np.array(touched) & ~beats
    wrong = use & aladin & ~note
    print(f"ALADIN's {wrong.sum()} false alarms with the note only: {(wrong & beats).sum()} have a ventricular run of at least 1 s, {(wrong & touched).sum()} a shorter run")
    results, models = {}, ["ALADIN", "ECGFounder", "ST-MEM", "ECG-FM", "ECG-JEPA", "ResNet", "LogitTransformer", "BeatTransformer"]
    for title, true, keep in (("note", note, use), ("beats", beats, use & ~touched)):
        print(f"\nLabel: {title}")
        for name in models:
            if name == "ALADIN":
                pred, score = aladin, aladin.astype(float)
            else:
                p = np.load(f"./new_weights/noise_holter/probabilities_{name}.npz")["p"]
                pred, score = decisions(p)[:, CLASSES.index("VT")], p[:, CLASSES.index("VT")]
            results[f"{name}, {title}"] = evaluate(name, score[keep], pred[keep], true[keep], patient[keep])
    with open("./new_weights/noise_holter/results_VT.json", "w") as f:
        json.dump(results, f, indent=1)
