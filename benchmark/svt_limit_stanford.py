"""
Which heart rate limit for SVT suits ALADIN best? ALADIN calls a narrow tachycardia above 100 bpm SVT if P waves are missing or
start within 50 ms of the T wave, which also happens in sinus tachycardia. Here an SVT episode with a mean heart rate below
the limit becomes the subdiagnosis TACHYCARDIA instead, and the rest of the logic engine runs as usual. The code of ALADIN
is not changed. Only the 230 training patients of Stanford are used; the held out patients and the other datasets are not.

The steps after the network run again on the saved network output, as in cache_aladin_beats.py. Without a limit this must give
the saved diagnoses. The limit is the one with the highest F1 for SVT on the recordings of 30 s; of equal limits next to
each other, the middle one. The uncertainty follows from resampling patients and from 5-fold cross-validation.

Run from the root of the repository: python benchmark/svt_limit_stanford.py
"""
import json
import multiprocessing
import pickle
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import wfdb

from cache_aladin_beats import load_outputs, rebuild, rounding_table
from logit_transformer_stanford import ALADIN_NAMES, f1_scores, recording_labels, window_labels
from train_stanford import CLASSES, WINDOW, load_stanford

LIMITS = list(range(100, 201, 5))
SVT = CLASSES.index("SVT")


def diagnose(item):
    """{limit: [(name, onset, offset)]} and the SVT episodes without a limit: [(heart rate, route)]"""
    import contextlib
    import io
    from aladin.core import Record
    record, o = item
    ecg = wfdb.rdrecord(f"./data/STANFORD/{record}").p_signal[:, 0]
    original, episodes, results = Record.add_diagnosis, [], {}

    def run(limit):
        def add(self, name, explanation, start, end):
            if name == "SVT":
                hr = float(re.search(r"heart rate of ([0-9.]+)", explanation).group(1))
                if limit == 100:
                    episodes.append((hr, "no P waves" if "does not show P waves" in explanation else "P close to T" if "too close" in explanation else "abnormal beats"))
                if hr < limit:
                    return self.add_subdiagnosis("TACHYCARDIA", explanation, start, end)
            return original(self, name, explanation, start, end)
        Record.add_diagnosis = add
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return [(d["name"], int(d["onset"]), int(d["offset"])) for d in rebuild(ecg, o["fs"], o["probabilities"], o["masks"])["diagnosis"]]
        finally:
            Record.add_diagnosis = original

    results[100] = run(100)
    for limit in LIMITS[1:]:
        #the output only changes if there is an episode between this limit and the one before
        results[limit] = run(limit) if any(limit - 5 <= hr < limit for hr, _ in episodes) else results[limit - 5]
    return record, results, episodes


def best_limit(counts):
    """counts: [limits, (tp, fp, fn)]"""
    f1 = 2*counts[:, 0]/np.maximum(2*counts[:, 0] + counts[:, 1] + counts[:, 2], 1)
    first = last = int(f1.argmax())
    while last + 1 < len(f1) and np.isclose(f1[last + 1], f1[first]):
        last += 1
    return (first + last)//2, f1


if __name__ == "__main__":
    records, _, masks = load_stanford("./data/STANFORD")
    with open("./new_weights/stanford/split.json") as f:
        train = json.load(f)["train"]
    assert len(train) == 230
    outputs = {r: o for (r, _), o in load_outputs("stanford").items() if r in set(train)}
    table = rounding_table()
    with open("./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl", "rb") as f:
        cache = pickle.load(f)
    for r, o in outputs.items(): #the original probabilities, without rounding
        o["probabilities"] = {k: v["logits"] for k, v in cache[r]["delineations"].items()}
    with ProcessPoolExecutor(6, multiprocessing.get_context("spawn")) as pool:
        done = {r: (d, e) for r, d, e in pool.map(diagnose, [(r, outputs[r]) for r in train], chunksize=4)}

    def to_masks(diagnoses):
        m = np.zeros((len(CLASSES), 3*WINDOW), dtype=bool)
        for name, onset, offset in diagnoses:
            name = ALADIN_NAMES.get(name, name)
            if name in CLASSES:
                m[CLASSES.index(name), max(0, onset):offset] = True
        return m

    saved = np.stack([to_masks([(d["name"], int(d["onset"]), int(d["offset"])) for d in cache[r]["diagnosis"]]) for r in train])
    predicted = {limit: np.stack([to_masks(done[r][0][limit]) for r in train]) for limit in LIMITS}
    same = (recording_labels(predicted[100]) == recording_labels(saved)).all(1)
    print(f"Without a limit: same diagnoses as the saved output in {same.sum()} of {len(train)} recordings, SVT in {(recording_labels(predicted[100])[:, SVT] == recording_labels(saved)[:, SVT]).sum()}")

    true = masks[[records.index(r) for r in train]]
    true30, true10 = recording_labels(true), window_labels(true)
    pred30 = {l: recording_labels(p) for l, p in predicted.items()}
    pred10 = {l: window_labels(p) for l, p in predicted.items()}
    parts = lambda p, t: np.stack([p & t, p & ~t, ~p & t], -1).astype(int)
    per_patient = np.stack([parts(pred30[l][:, SVT], true30[:, SVT]) for l in LIMITS]) #[limits, patients, 3]
    choice, f1 = best_limit(per_patient.sum(1))
    print(f"\n{true30[:, SVT].sum()} of {len(train)} patients have SVT ({true10[:, SVT].sum()} windows of 10 s)\nlimit | 30 s: tp fp fn, F1 SVT | 10 s: tp fp fn, F1 SVT | mean F1 of 13 classes, 30 s")
    rows = {}
    for j, l in enumerate(LIMITS):
        c30, c10 = per_patient[j].sum(0), parts(pred10[l][:, SVT], true10[:, SVT]).sum(0)
        rows[l] = {"tp_fp_fn_30s": c30.tolist(), "f1_30s": float(f1[j]), "tp_fp_fn_10s": c10.tolist(), "f1_10s": float(2*c10[0]/max(1, 2*c10[0] + c10[1] + c10[2])), "mean_f1_30s": float(np.nanmean(f1_scores(pred30[l], true30)))}
        print(f"{l:5d} | {c30} {f1[j]*100:.1f} | {c10} {rows[l]['f1_10s']*100:.1f} | {rows[l]['mean_f1_30s']*100:.1f}" + (" <- selected" if j == choice else ""))

    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(train), (2000, len(train)))
    chosen = np.array([LIMITS[best_limit(per_patient[:, i].sum(1))[0]] for i in draws])
    gain = np.array([best_limit(per_patient[:, i].sum(1))[1] for i in draws])
    print("\nSelected limit in resampled patients: 2.5, 25, 50, 75, 97.5%:", np.percentile(chosen, [2.5, 25, 50, 75, 97.5]))
    d = (gain[:, choice] - gain[:, 0])*100
    print(f"F1 for SVT, {LIMITS[choice]} instead of 100 bpm: {(f1[choice] - f1[0])*100:+.1f} [{np.percentile(d, 2.5):+.1f} to {np.percentile(d, 97.5):+.1f}]")
    cv = []
    for _ in range(200):
        order = np.zeros(len(train), dtype=int)
        for group in (np.flatnonzero(true30[:, SVT]), np.flatnonzero(~true30[:, SVT])):
            order[rng.permutation(group)] = np.arange(len(group)) % 5
        total = sum(per_patient[best_limit(per_patient[:, order != k].sum(1))[0], order == k].sum(0) for k in range(5))
        cv.append(200*total[0]/(2*total[0] + total[1] + total[2]))
    print(f"F1 for SVT with the limit chosen on other patients (5-fold, 200 times): {np.mean(cv):.1f} [{np.percentile(cv, 2.5):.1f}-{np.percentile(cv, 97.5):.1f}]")

    print("\nEpisodes of ALADIN per patient (highest heart rate)")
    for i, r in enumerate(train):
        if done[r][1]:
            print("SVT  " if true30[i, SVT] else "false", sorted(done[r][1], reverse=True)[:3], [c for c, t in zip(CLASSES, true30[i]) if t])
    print("missed without a limit:", [([c for c, t in zip(CLASSES, true30[i]) if t], [c for c, t in zip(CLASSES, pred30[100][i]) if t]) for i in np.flatnonzero(true30[:, SVT] & ~pred30[100][:, SVT])])
    with open("./new_weights/stanford/svt_limit.json", "w") as f:
        json.dump({"selected": LIMITS[choice], "limits": rows, "bootstrap_limits": np.percentile(chosen, [2.5, 25, 50, 75, 97.5]).tolist(), "cross_validated_f1": float(np.mean(cv)), "episodes": {r: e for r, (_, e) in done.items() if e}}, f, indent=1)
