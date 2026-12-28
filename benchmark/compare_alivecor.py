"""
Compare all models on the 1000 AliveCor recordings: F1 per class (normal, AF, other, noise), their mean, and the lead of
ALADIN, with 95% confidence intervals by resampling the same recordings for all models.
Needs the results of alivecor.py (also with --models ALADIN) and transformers_external.py.
Run from the root of the repository: python benchmark/compare_alivecor.py
"""
import glob
import json
import pickle

import numpy as np
import torch

from alivecor import LABELS, NAMES, aladin_shares, answer, answer_networks, max_pool, select_records
from mcc import mcc_of, paired
from model import logits_to_labels
from train_stanford import CLASSES

FOLDER = "./new_weights/alivecor"
NETWORKS = ["ECGFounder", "ST-MEM", "NALA-MLP", "LogitTransformer", "BeatTransformer", "ECG-JEPA", "ECG-FM", "ResNet", "ViT-Tiny"]


def f1(pred, true):
    """[samples, recordings] -> [samples, 4]"""
    return np.stack([2*((pred == c) & (true == c)).sum(1)/np.maximum((pred == c).sum(1) + (true == c).sum(1), 1) for c in range(4)], 1)


if __name__ == "__main__":
    sample = select_records("./data/CINC", FOLDER, 1000)
    true = np.array([LABELS.index(l) for l in sample.values()])
    outputs = {}
    for path in glob.glob(f"{FOLDER}/aladin/batch_*.pkl"):
        with open(path, "rb") as f:
            outputs.update({record: o for (record, _), o in pickle.load(f).items()})
    predictions = {"ALADIN": np.array([2 if "error" in outputs[r] else answer(aladin_shares(outputs[r], False)) for r in sample])}
    for name in NETWORKS:
        saved = np.load(f"{FOLDER}/probabilities_{name}.npz")
        assert saved["records"].tolist() == list(sample)
        labels = logits_to_labels(torch.logit(torch.from_numpy(max_pool(saved["p"], saved["n"])), eps=1e-12)).numpy()
        predictions[name] = np.array([answer_networks({c for c, x in zip(CLASSES, l) if x}) for l in labels])
    draws = np.random.default_rng(0).integers(0, len(true), (2000, len(true)))
    boot = {m: f1(p[draws], true[draws]) for m, p in predictions.items()}
    mccs = lambda p, t: np.stack([mcc_of(p == c, t == c, -1) for c in range(4)], -1).mean(-1)
    results = {}
    for m, p in predictions.items():
        value, lead = f1(p[None], true[None])[0], boot["ALADIN"].mean(1) - boot[m].mean(1)
        results[m] = r = {"f1": dict(zip(NAMES, value.tolist())), "mean_f1": float(value.mean()), "ci": np.percentile(boot[m].mean(1), [2.5, 97.5]).tolist(), "accuracy": float((p == true).mean()),
                          "lead_macro": paired(results["ALADIN"]["mean_f1"] if results else value.mean(), value.mean(), boot["ALADIN"].mean(1), boot[m].mean(1)),
                          "lead_micro": paired((predictions["ALADIN"] == true).mean(), (p == true).mean(), (predictions["ALADIN"][draws] == true[draws]).mean(1), (p[draws] == true[draws]).mean(1)), "accuracy_ci": np.percentile((p[draws] == true[draws]).mean(1), [2.5, 97.5]).tolist(), "mcc": float(mccs(p, true)), "mcc_ci": np.percentile(mccs(p[draws], true[draws]), [2.5, 97.5]).tolist(),
                          "aladin_minus_this": [results["ALADIN"]["mean_f1"] - float(value.mean()) if results else 0.0, *np.percentile(lead, [2.5, 97.5]).tolist()]}
        print(f"{m:17s} mean F1 {r['mean_f1']*100:.1f} [{r['ci'][0]*100:.1f}-{r['ci'][1]*100:.1f}] | ALADIN minus this " + " ".join(f"{x*100:+.1f}" for x in r["aladin_minus_this"]) +
              f" | accuracy {r['accuracy']*100:.1f} | " + " ".join(f"{n} {v*100:.1f}" for n, v in r["f1"].items()))
    with open(f"{FOLDER}/comparison.json", "w") as f:
        json.dump(results, f, indent=1)
