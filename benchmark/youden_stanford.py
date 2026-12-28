"""
Decision threshold per class with the highest Youden J (sensitivity + specificity - 1) on the ROC curve of the held out
patients of the 70-30 split. J does not depend on the prevalence of a class.

- direct:          thresholds chosen and tested on the same patients. Optimistic, in particular for the rare classes.
- cross-validated: thresholds chosen on 4/5 of the patients and applied to the others, average of 10 random divisions.

Run from the root of the repository: python benchmark/youden_stanford.py
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_curve
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from auroc_stanford import MODELS, final_logits
from finetune_stanford import get_labels
from train import f1_per_class
from train_stanford import CLASSES, load_stanford, stratified_choice


def youden_thresholds(logits, true):
    """Threshold (logit) per class, halfway between the best point of the ROC curve and the next lower score."""
    thresholds = []
    for c in range(len(CLASSES)):
        fpr, tpr, points = roc_curve(true[:, c], logits[:, c], drop_intermediate=False)
        best = points[np.argmax(tpr - fpr)] #score >= best is positive; the highest threshold if equal
        lower = logits[logits[:, c] < best, c]
        thresholds.append((best + lower.max())/2 if len(lower) else best - 1)
    return np.array(thresholds)


def scores(pred, true):
    tp, fp, fn, tn = (pred & true).sum(0), (pred & ~true).sum(0), (~pred & true).sum(0), (~pred & ~true).sum(0)
    sensitivity, specificity = tp/(tp + fn), tn/(tn + fp)
    return {"sensitivity": sensitivity, "specificity": specificity, "youden_j": sensitivity + specificity - 1, "f1": f1_per_class(tp, fp, fn)}


def cross_validated(logits, true, n_folds=5, seed=0):
    rng = np.random.default_rng(seed)
    pred, remaining = np.zeros_like(true), np.arange(len(true)//3)
    labels = true.reshape(-1, 3, len(CLASSES))
    for k in range(n_folds, 0, -1):
        fold = remaining if k == 1 else remaining[stratified_choice(labels[remaining], round(len(remaining)/k), rng, 10000)]
        remaining = np.setdiff1d(remaining, fold)
        test = np.isin(np.arange(len(true))//3, fold)
        pred[test] = logits[test] > youden_thresholds(logits[~test], true[~test])
    return pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Youden thresholds on the held out Stanford patients")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--pretrained", default="./new_weights/pretrained")
    parser.add_argument("--results-folder", default="./new_weights/stanford")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    records, ecgs, masks = load_stanford(args.folder)
    with open(join(args.results_folder, "split.json")) as f:
        held_out = np.array([records.index(r) for r in json.load(f)["held_out"]])
    true = get_labels(masks[held_out])

    output = {"classes": CLASSES}
    for name, (network, key, subfolder) in MODELS.items():
        folder = join(args.results_folder, subfolder)
        results = join(folder, key if network is None else f"results_70-30_{key}.json")
        if not isfile(results):
            print(f"\n{name} is not finished, skipped")
            continue
        logits = final_logits(network, key, folder, args.pretrained, records, ecgs, masks, held_out, device)
        with open(results) as f:
            default = scores(np.array(json.load(f)["predictions"]) > 0, true)
        thresholds = youden_thresholds(logits, true)
        direct = scores(logits > thresholds, true)
        runs = [scores(cross_validated(logits, true, seed=s), true) for s in range(10)]
        crossval = {k: np.mean([r[k] for r in runs], 0) for k in direct}
        output[name] = {"threshold_probability": (1/(1 + np.exp(-thresholds))).tolist(), "threshold_logit": thresholds.tolist(),
                        **{n: {k: v.tolist() for k, v in s.items()} for n, s in (("default_0.5", default), ("direct", direct), ("cross_validated", crossval))}}

        print(f"\n{name:14s} threshold | sensitivity 0.5/direct/cv | specificity 0.5/direct/cv | J 0.5/direct/cv | F1 0.5/direct/cv")
        for c, label in enumerate([*CLASSES, "Mean"]):
            pick = (lambda v: v.mean()) if label == "Mean" else (lambda v: v[c])
            columns = [" ".join(f"{pick(s[k])*100:5.1f}" for s in (default, direct, crossval)) for k in ("sensitivity", "specificity", "youden_j", "f1")]
            print(f"{label:14s} {'' if label == 'Mean' else format(1/(1 + np.exp(-thresholds[c])), '.2g'):>9s} | " + " | ".join(columns))
        print(f"windows without any label: {(~(logits > thresholds).any(1)).sum()}, labels per window: {(logits > thresholds).sum(1).mean():.2f} (truth {true.sum(1).mean():.2f})")

    with open(join(args.results_folder, "youden_70-30.json"), "w") as f:
        json.dump(output, f, indent=1)
