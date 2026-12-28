"""
How much F1 can better thresholds recover? Thresholds of 0.01-0.99 (step 0.01) per model and class, on the complete 30 s
recordings of the held out Stanford patients (maximum over the windows of 10 s, see compare_30s_stanford.py).

- ceiling: best threshold per class on the held out patients themselves. This is NOT a valid test result.
- cross-validated: threshold chosen on 4/5 of the held out patients and applied to the other 1/5, 50 random divisions,
  stratified per class.
ALADIN gives no probabilities, so it has no threshold. Run: python benchmark/sweep_thresholds_stanford.py
"""
import json

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from compare_30s_stanford import CACHE, FOLDER, TRANSFORMERS
from logit_transformer_stanford import decide, f1_scores, logic_engine, other_models, recording_labels, window_labels
from train_stanford import CLASSES, load_stanford

THRESHOLDS = np.arange(1, 100)/100


def counts(s, y):
    """[patients, thresholds] predictions -> tp and predicted positives per patient"""
    p = s[:, None] > THRESHOLDS
    return p & y[:, None], p


def f1(tp, predicted, positives):
    return 2*tp/np.maximum(predicted + positives, 1)


def best(tp, p, y):
    """Middle of the thresholds with the highest F1"""
    f = f1(tp.sum(0), p.sum(0), y.sum())
    top = np.flatnonzero(f >= f.max() - 1e-12)
    return top[len(top)//2], f


def cross_validated(s, y, repeats=50, folds=5):
    rng, (tp, p), out = np.random.default_rng(0), counts(s, y), []
    for _ in range(repeats):
        fold = np.zeros(len(y), dtype=int)
        for group in (np.flatnonzero(y), np.flatnonzero(~y)):
            fold[rng.permutation(group)] = (np.arange(len(group)) + rng.integers(folds)) % folds
        a = b = 0
        for k in range(folds):
            use, test = fold != k, fold == k
            t = best(tp[use], p[use], y[use])[0]
            a, b = a + tp[test, t].sum(), b + p[test, t].sum()
        out.append(f1(a, b, y.sum()))
    return np.mean(out)


if __name__ == "__main__":
    records, _, masks = load_stanford("./data/STANFORD")
    scores, decisions, names = {}, {}, None
    highest = lambda s: np.asarray(s).reshape(-1, 3, len(CLASSES)).max(1)
    sigmoid = lambda x: 1/(1 + np.exp(-np.asarray(x)))
    for name, folder in TRANSFORMERS.items():
        if isfile(join(FOLDER, folder, "results.json")):
            with open(join(FOLDER, folder, "results.json")) as f:
                r = json.load(f)
            names = names or r["records"]
            assert r["records"] == names and r["classes"] == CLASSES
            whole = "logits_30s_per_seed" in r
            logits = np.array(r["logits_30s_per_seed" if whole else "logits_per_seed"][0])
            scores[name], decisions[name] = (sigmoid(logits), decide(logits)) if whole else (highest(sigmoid(logits)), highest(decide(logits)))
    masks = masks[[records.index(r) for r in names]]
    true = recording_labels(masks)
    for name, (p, s) in other_models(FOLDER, names, window_labels(masks)).items():
        scores[name], decisions[name] = highest(s), highest(p)
        assert 0 <= s.min() and s.max() <= 1
    aladin = f1_scores(logic_engine(CACHE, names, complete=True), true)

    results = {"ALADIN": {"f1": aladin.tolist()}}
    for name, s in scores.items():
        cells = [best(*counts(s[:, c], true[:, c]), true[:, c]) for c in range(len(CLASSES))]
        results[name] = {"current": f1_scores(decisions[name], true).tolist(), "fixed_0.5": [float(f[49]) for _, f in cells], "ceiling": [float(f.max()) for _, f in cells],
                         "threshold": [float(THRESHOLDS[t]) for t, _ in cells], "cross_validated": [float(cross_validated(s[:, c], true[:, c])) for c in range(len(CLASSES))],
                         "sweep": [f.tolist() for _, f in cells]}
    models = list(scores)
    print("current / ceiling (threshold) / cross-validated\n" + f"{'':13s}{'ALADIN':>7s}" + "".join(f"{m:>25s}" for m in models))
    for c, k in enumerate(CLASSES):
        print(f"{k:13s}{aladin[c]*100:7.0f}" + "".join(f"{results[m]['current'][c]*100:9.0f}/{results[m]['ceiling'][c]*100:3.0f} ({results[m]['threshold'][c]:.2f})/{results[m]['cross_validated'][c]*100:3.0f}" for m in models))
    print(f"ALADIN mean {aladin.mean()*100:.1f}")
    for m in models:
        print(f"{m:18s}" + ", ".join(f"{k} {np.mean(results[m][k])*100:.1f}" for k in ("current", "fixed_0.5", "ceiling", "cross_validated")) + f", median threshold {np.median(results[m]['threshold']):.2f}")
    with open(join(FOLDER, "threshold_sweep_30s.json"), "w") as f:
        json.dump({"classes": CLASSES, "records": names, "thresholds": THRESHOLDS.tolist(), "models": results}, f)
