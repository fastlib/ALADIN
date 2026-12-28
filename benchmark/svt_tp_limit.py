"""
What does the TP interval threshold add to the SVT diagnosis of ALADIN? In a tachycardia (>100 bpm) with P waves in at least half
of the beats, ALADIN calls SVT if the mean interval from the end of the T wave to the start of the P wave is at most 50 ms.
Variants: only if it is at most 0 ms (T and P overlap or touch), and never (such an episode is always sinus tachycardia).
The routes without P waves and with abnormal beats stay. The code of ALADIN is not changed: the logic engine runs again on the
saved network output, as in cache_aladin_beats.py. Stanford (the 230 training patients) and the Noise Holter Database (clean and
N1, all lengths).

Run from the root of the repository: python benchmark/svt_tp_limit.py
"""
import contextlib
import glob
import io
import json
import multiprocessing
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import wfdb

from cache_aladin_beats import load_outputs, rebuild
from logit_transformer_stanford import ALADIN_NAMES, f1_scores, recording_labels
from noise_holter import load_annotations
from noise_holter_aladin import NAMES, windows_with
from train_stanford import CLASSES, WINDOW, load_stanford

LIMITS = {"50 ms (ALADIN)": 0.05, "0 ms": 0.0, "no threshold": -np.inf}


def diagnose(item):
    """{variant: diagnoses}, and [(route, heart rate, TP interval in s)] of the SVT episodes of ALADIN"""
    from aladin.core import Record
    key, path, lead, scale, o = item
    ecg = wfdb.rdrecord(path).p_signal[:, lead]*scale
    original, episodes, results = Record.add_diagnosis, [], {}
    for title, limit in LIMITS.items():
        def add(self, name, explanation, start, end):
            if name == "SVT":
                route = "no P waves" if "does not show P waves" in explanation else "P close to T" if "too close" in explanation else "abnormal beats"
                tp = float(sys._getframe(1).f_locals["tp"]) if route == "P close to T" else None
                if title == "50 ms (ALADIN)":
                    episodes.append((route, int(start), int(end), tp))
                if tp is not None and tp > limit:
                    return self.add_subdiagnosis("TACHYCARDIA", explanation, start, end)
            return original(self, name, explanation, start, end)
        Record.add_diagnosis = add
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                results[title] = [{k: d[k] if k == "name" else int(d[k]) for k in ("name", "onset", "offset")} for d in rebuild(ecg, o["fs"], o["probabilities"], o["masks"])["diagnosis"]]
        finally:
            Record.add_diagnosis = original
    return key, results, episodes


def run(items):
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:
        return {k: (r, e) for k, r, e in pool.map(diagnose, items, chunksize=4)}


def f1(c):
    return 2*c[..., 0]/np.maximum(2*c[..., 0] + c[..., 1] + c[..., 2], 1)


def report(title, true, preds, person, results):
    """Scores per recording, 95% intervals by resampling patients"""
    n = person.max() + 1
    draws = np.stack([np.bincount(np.random.default_rng(i).integers(0, n, n), minlength=n) for i in range(2000)])
    per = {t: np.stack([np.bincount(person[x], minlength=n) for x in (p & true, p & ~true, ~p & true)], 1) for t, p in preds.items()}
    base = f1(draws @ per["50 ms (ALADIN)"])
    for t, c in per.items():
        total, boot = c.sum(0), f1(draws @ c)
        d = np.percentile(boot - base, [2.5, 97.5])*100
        results[f"{title}, {t}"] = {"tp_fp_fn": total.tolist(), "f1": float(f1(total)), "ci": np.percentile(boot, [2.5, 97.5]).tolist(), "difference_ci": (d/100).tolist()}
        print(f"{title:28s} {t:15s} tp fp fn {total}, F1 {f1(total)*100:.1f} {np.round(np.percentile(boot, [2.5, 97.5])*100, 1)}, difference {(f1(total) - f1(per['50 ms (ALADIN)'].sum(0)))*100:+.1f} {np.round(d, 1)}")


if __name__ == "__main__":
    results = {}
    #Stanford
    records, _, masks = load_stanford("./data/STANFORD")
    with open("./new_weights/stanford/split.json") as f:
        train = json.load(f)["train"]
    with open("./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl", "rb") as f:
        cache = pickle.load(f)
    names = lambda ds: sorted((d["name"], int(d["onset"]), int(d["offset"])) for d in ds)
    items = [(r, f"./data/STANFORD/{r}", 0, 1, {"fs": cache[r]["fs"], "probabilities": {k: v["logits"] for k, v in cache[r]["delineations"].items()}, "masks": {k: v["binary_mask"] for k, v in cache[r]["delineations"].items()}})
             for r in train if any(d["name"] == "SVT" for d in cache[r]["diagnosis"])]
    done = run(items)
    print(f"Stanford: {len(items)} recordings with SVT run again, same diagnoses as saved in {sum(names(done[r][0]['50 ms (ALADIN)']) == names(cache[r]['diagnosis']) for r, *_ in items)}")
    true, preds = recording_labels(masks[[records.index(r) for r in train]]), {}
    for t in LIMITS:
        m = np.zeros((len(train), len(CLASSES), 3*WINDOW), dtype=bool)
        for i, r in enumerate(train):
            for d in done[r][0][t] if r in done else cache[r]["diagnosis"]:
                name = ALADIN_NAMES.get(d["name"], d["name"])
                if name in CLASSES:
                    m[i, CLASSES.index(name), max(0, int(d["onset"])):int(d["offset"])] = True
        preds[t] = recording_labels(m)
        results[f"Stanford train, mean F1 of 13, {t}"] = float(np.nanmean(f1_scores(preds[t], true)))
        print(f"  mean F1 of 13 classes, {t}: {results[f'Stanford train, mean F1 of 13, {t}']*100:.1f}")
    k = CLASSES.index("SVT")
    report("Stanford train, 30 s", true[:, k], {t: p[:, k] for t, p in preds.items()}, np.arange(len(train)), results)
    for i, r in enumerate(train):
        if r in done and preds["50 ms (ALADIN)"][i, k] != preds["no threshold"][i, k]:
            print("  changes without threshold:", "real SVT lost" if true[i, k] else "false alarm gone", done[r][1])

    #Noise Holter
    folder, = glob.glob("./data/noise-holter-database-a*")
    outputs, segments = load_outputs("noise_holter"), [s for s in load_annotations(folder) if s["quality"] != "N2"]
    used = {}
    for s in segments:
        leads = [outputs[s["record"], k] for k in range(s["leads"])]
        used[s["record"]] = int(np.argmin([np.nan_to_num(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads]))
    items = [((r, k), f"{folder}/segments/{r}", k, 1000, outputs[r, k]) for r, k in used.items() if any(d["name"] == "SVT" for d in outputs[r, k]["diagnosis"])]
    done = run(items)
    same = sum(names(done[key][0]["50 ms (ALADIN)"]) == names(outputs[key]["diagnosis"]) for key, *_ in items)
    print(f"\nNoise Holter: {len(items)} recordings with SVT run again, same diagnoses as saved in {same}")
    rows, changed = [], {}
    for s in segments:
        key = (s["record"], used[s["record"]])
        o = outputs[key]
        pred = {t: {r: windows_with({**o, "diagnosis": done[key][0][t]} if key in done else o, NAMES[r], s["windows"]) for r in ("SVT", "AFIB/AFL", "AV block", "BIGEMINY", "TRIGEMINY", "VT")} for t in LIMITS}
        for t in LIMITS:
            for r in pred[t]:
                if r != "SVT":
                    changed[r, t] = changed.get((r, t), 0) + int(pred[t][r].any() != pred["50 ms (ALADIN)"][r].any())
        label, ignore = np.array(s["labels"]["SVT"]), np.array(s["ignore"]["SVT"])
        if label.any() or not (ignore & ~label).any(): #recordings with only uncertain SVT are left out
            use = label | ~ignore
            rows.append((s["patient"], s["length"] >= WINDOW, s["quality"], label.any(), {t: bool((p["SVT"] & use).any()) for t, p in pred.items()}, [e[0] for e in done[key][1]] if key in done else [], s["record"]))
    patient, long, quality, true = (np.array(x) for x in list(zip(*rows))[:4])
    preds = {t: np.array([row[4][t] for row in rows]) for t in LIMITS}
    for title, part in (("all lengths, clean + N1", long | True), ("10 s or more, clean + N1", long)):
        report(title, true[part], {t: p[part] for t, p in preds.items()}, np.unique(patient[part], return_inverse=True)[1], results)
    print("recordings where another rhythm changes:", {k: v for k, v in changed.items() if v})
    base = preds["50 ms (ALADIN)"]
    for title, x in (("true", base & true), ("false", base & ~true)):
        routes = [" + ".join(sorted(set(rows[i][5]))) for i in np.flatnonzero(x)]
        print(title, "SVT, routes:", {r: routes.count(r) for r in sorted(set(routes))})
    lost = np.flatnonzero(base & true & ~preds["no threshold"])
    print("real SVT lost without threshold:", [rows[i][6] for i in lost])
    with open("./new_weights/noise_holter/svt_tp_limit.json", "w") as f:
        json.dump(results, f, indent=1)
