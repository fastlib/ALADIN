"""
A P wave rule that separates sinus tachycardia from SVT, applied to the saved SVT episodes of ALADIN (its code is not changed).
An SVT episode becomes sinus tachycardia if
- at least half of its beats have a P wave,
- the median PR interval is 0.10 to 0.22 s, and
- it does not start or stop suddenly: just outside the episode, the RR intervals are at most 1.2 times those inside. An
  episode that fills the recording has no visible start or stop, and is judged on its P waves only.

The limits were chosen on recordings with sinus tachycardia or SVT from Chapman and Ningbo in the active learning database, and
on the 230 training patients of Stanford. The idea came from the false alarms in the Noise Holter Database, so that database
is not a fully independent test of the rule. This script reports Stanford (training patients) and the Noise Holter Database.

Run from the root of the repository: python benchmark/sinus_tachycardia_rule.py
"""
import glob
import json
import pickle

import numpy as np

from logit_transformer_stanford import ALADIN_NAMES, f1_scores, recording_labels
from noise_holter import load_annotations
from noise_holter_aladin import windows_with
from train_stanford import CLASSES, WINDOW, load_stanford

MIN_P, PR, MAX_JUMP = 0.5, (0.10, 0.22), 1.2


def is_sinus(qrs, onset, offset):
    """qrs: beats at 200 Hz with r, onset, abnormal and p"""
    inside = [i for i, q in enumerate(qrs) if onset <= q["r"] <= offset]
    if len(inside) < 2:
        return False
    first, last = inside[0], inside[-1]
    pr = [(qrs[i]["onset"] - qrs[i]["p"]["onset"])/200 for i in inside if qrs[i]["p"]]
    if len(pr) < MIN_P*len(inside) or not PR[0] <= np.median(pr) <= PR[1]:
        return False
    rr = np.diff([q["r"] for q in qrs])/200

    def jump(outside, within):
        outside = [rr[i] for i in outside if 0 <= i < len(rr) and not qrs[i]["abnormal"] and not qrs[i+1]["abnormal"]]
        within = [rr[i] for i in within if 0 <= i < len(rr)]
        return np.median(outside)/np.median(within) if len(outside) >= 2 and within else 1
    return max(jump(range(first - 4, first - 1), range(first + 1, first + 4)), jump(range(last + 1, last + 4), range(last - 3, last))) <= MAX_JUMP


def apply(diagnoses, qrs):
    return [{**d, "name": "NSR"} if d["name"] == "SVT" and is_sinus(qrs, d["onset"], d["offset"]) else d for d in diagnoses]


def f1(c):
    return 2*c[..., 0]/np.maximum(2*c[..., 0] + c[..., 1] + c[..., 2], 1)


def counts(p, t):
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum()])


if __name__ == "__main__":
    results = {}
    records, _, masks = load_stanford("./data/STANFORD")
    with open("./new_weights/stanford/split.json") as f:
        train = json.load(f)["train"]
    with open("./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl", "rb") as f:
        cache = pickle.load(f)
    true = recording_labels(masks[[records.index(r) for r in train]])
    for title, change in (("current", lambda d, q: d), ("new rule", apply)):
        m = np.zeros((len(train), len(CLASSES), 3*WINDOW), dtype=bool)
        for i, r in enumerate(train):
            for d in change(cache[r]["diagnosis"], cache[r]["qrs"]):
                name = ALADIN_NAMES.get(d["name"], d["name"])
                if name in CLASSES:
                    m[i, CLASSES.index(name), max(0, int(d["onset"])):int(d["offset"])] = True
        p, k = recording_labels(m), CLASSES.index("SVT")
        c = counts(p[:, k], true[:, k])
        results[f"stanford train, {title}"] = {"tp_fp_fn": c.tolist(), "f1_svt": float(f1(c)), "mean_f1": float(np.nanmean(f1_scores(p, true)))}
        print(f"Stanford training patients, {title}: SVT tp fp fn {c}, F1 {f1(c)*100:.1f} | mean F1 of 13 classes {np.nanmean(f1_scores(p, true))*100:.1f}")

    folder, = glob.glob("./data/noise-holter-database-a*")
    outputs = {}
    for path in glob.glob("./new_weights/noise_holter/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    with open("./new_weights/noise_holter/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    rows = []
    for s in load_annotations(folder):
        if s["quality"] != "Clean" or s["length"] < WINDOW:
            continue
        leads = [outputs[s["record"], k] for k in range(s["leads"])]
        k = int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads]))
        assert leads[k]["fs"] == 200
        new = {**leads[k], "diagnosis": apply(leads[k]["diagnosis"], beats[s["record"], k]["qrs"])}
        old, new = (windows_with(o, ["SVT"], s["windows"]) for o in (leads[k], new))
        for w in range(s["windows"]):
            if s["labels"]["SVT"][w] or not s["ignore"]["SVT"][w]:
                rows.append((s["patient"], bool(s["labels"]["SVT"][w]), old[w], new[w]))
    patient, true, old, new = (np.array(x) for x in zip(*rows))
    names, person = np.unique(patient, return_inverse=True)
    per = {t: np.stack([np.bincount(person[x], minlength=len(names)) for x in (p & true, p & ~true, ~p & true)], 1) for t, p in (("current", old), ("new rule", new))}
    rng = np.random.default_rng(0)
    draws = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(2000)])
    boot = {t: f1(draws @ c) for t, c in per.items()}
    for t, c in per.items():
        results[f"noise holter, {t}"] = {"tp_fp_fn": c.sum(0).tolist(), "f1_svt": float(f1(c.sum(0))), "ci": np.percentile(boot[t], [2.5, 97.5]).tolist()}
        print(f"Noise Holter, {t}: SVT tp fp fn {c.sum(0)}, F1 {f1(c.sum(0))*100:.1f} {np.round(np.percentile(boot[t], [2.5, 97.5])*100, 1)}")
    d = boot["new rule"] - boot["current"]
    results["noise holter, gain"] = [float(f1(per["new rule"].sum(0)) - f1(per["current"].sum(0))), *np.percentile(d, [2.5, 97.5]).tolist()]
    print("gain", np.round(np.array(results["noise holter, gain"])*100, 1))
    for t in per:
        print(t, "false alarms per patient", sorted(((int(c[1]), n) for c, n in zip(per[t], names) if c[1]), reverse=True)[:6])
    with open("./new_weights/noise_holter/sinus_tachycardia_rule.json", "w") as f:
        json.dump(results, f, indent=1)
