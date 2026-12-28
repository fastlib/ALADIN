"""
Test the models that were fine-tuned on Stanford, and ALADIN, on 1000 AliveCor recordings of the training set of the
PhysioNet/CinC 2017 challenge (labels: REFERENCE-v3.csv), without any training.

The rhythms are mapped to the four classes of the challenge: NSR is normal, AFIB/AFL is AF, NOISE is noise and all other
rhythms are other. A recording has one label.

Networks: max pooling of the probabilities of the windows of 10 s over the recording. The classes are those with a pooled
probability above 0.5, or the highest if there is none. As in the CINC code of benchmark_diagnosis.py, the answer is AF
if AFIB/AFL is one of them, noise if NOISE is the only one, normal if NSR is the only one (apart from NOISE), and
otherwise other. The class with the highest pooled probability is reported as well ("highest class").

ALADIN analyses the entire recording. The answer follows from the part of the recording that has each rhythm:
1. noise if NOISE covers more than half of the recording
2. otherwise AF if no other rhythm (apart from NOISE) covers more than AFIB/AFL
3. otherwise normal if NSR is the only rhythm (apart from NOISE)
4. otherwise other

Run from the root of the repository: python benchmark/alivecor.py --models ECGFounder ST-MEM
"""
import argparse
import csv
import glob
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch
import wfdb
from scipy.signal import resample_poly
from batchgenerators.utilities.file_and_folder_operations import isfile, join, maybe_mkdir_p

from auroc_stanford import MODELS, auroc
from model import logits_to_labels
from noise_holter import load_network, predict_probabilities, preprocess
from train import f1_per_class
from train_stanford import CLASSES, FS

LABELS = ["N", "A", "O", "~"]
NAMES = ["Normal", "AF", "Other", "Noise"]
MAPPING = {"NSR": 0, "AFIB": 1, "AFL": 1, "AFIB/AFL": 1, "NOISE": 3} #everything else is other


def select_records(folder, output_folder, n):
    """Random recordings with the class distribution of the whole set. Returns {record: label}."""
    with open(join(folder, "REFERENCE-v3.csv")) as f:
        reference = {row[0].split("/")[-1]: row[1] for row in csv.reader(f) if row}
    path = join(output_folder, "sample.json")
    if not isfile(path):
        rng = np.random.default_rng(0)
        exact = {l: n*sum(v == l for v in reference.values())/len(reference) for l in LABELS}
        size = {l: int(e) for l, e in exact.items()}
        for l in sorted(LABELS, key=lambda l: size[l] - exact[l])[:n - sum(size.values())]:
            size[l] += 1
        sample = sorted(r for l in LABELS for r in rng.choice(sorted(k for k, v in reference.items() if v == l), size[l], replace=False).tolist())
        with open(path, "w") as f:
            json.dump(sample, f)
    with open(path) as f:
        return {r: reference[r] for r in json.load(f)}


def make_windows(folder, name, record):
    recording = wfdb.rdrecord(join(folder, "training2017", record))
    assert recording.fs == 300 and recording.n_sig == 1
    return preprocess(name, resample_poly(recording.p_signal.T, 2, 3, axis=1), tail=True) #to 200 Hz


def answer(share):
    """share: {rhythm: part of the recording}"""
    if share.get("NOISE", 0) > 0.5:
        return 3
    rhythms = {k: v for k, v in share.items() if k != "NOISE" and v > 0}
    af = sum(v for k, v in rhythms.items() if MAPPING.get(k) == 1)
    if af > 0 and af >= max([v for k, v in rhythms.items() if MAPPING.get(k) != 1], default=0):
        return 1
    if set(rhythms) == {"NSR"}:
        return 0
    return 2


def aladin_shares(output, findings):
    """Part of the recording per diagnosis. findings: also count PAC, PVC, IVB, brady- and tachycardia as rhythms."""
    masks = {}
    for d in output["diagnosis"] + (output["subdiagnosis"] if findings else []):
        mask = masks.setdefault(d["name"], np.zeros(output["length"], dtype=bool))
        mask[max(0, int(d["onset"])):max(int(d["offset"]), int(d["onset"]) + 1)] = True
    return {k: v.mean() for k, v in masks.items()}


def max_pool(p, n):
    """Highest probability per recording, [recordings, 13]. p: [windows, 13], n: windows per recording"""
    return np.array([w.max(0) for w in np.split(p, np.cumsum(n)[:-1])])


def four_classes(pooled):
    """Probabilities of normal, AF, other (the highest of the other rhythms) and noise, [recordings, 4]"""
    columns = np.array([MAPPING.get(c, 2) for c in CLASSES])
    return np.stack([pooled[:, columns == c].max(1) for c in range(4)], 1)


def answer_networks(labels):
    """labels: set of rhythms"""
    if "AFIB/AFL" in labels:
        return 1
    if labels == {"NOISE"}:
        return 3
    return 0 if labels - {"NOISE"} == {"NSR"} else 2


def evaluate(name, pred, true, n_boot=2000):
    """F1 per class with 95% confidence intervals by resampling recordings. Challenge score: mean F1 without noise."""
    def f1(p, t):
        p, t = np.eye(4, dtype=bool)[p], np.eye(4, dtype=bool)[t]
        return f1_per_class((p & t).sum(0), (p & ~t).sum(0), (~p & t).sum(0))
    rng = np.random.default_rng(0)
    boot = np.array([f1(pred[i], true[i]) for i in rng.integers(0, len(true), (n_boot, len(true)))])
    value = f1(pred, true)
    columns = {**{n: (value[c], boot[:, c]) for c, n in enumerate(NAMES)}, "Mean of 4": (value.mean(), boot.mean(1)), "Mean of N/AF/O": (value[:3].mean(), boot[:, :3].mean(1))}
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (true, pred), 1)
    print(f"\n=== {name}: {len(true)} recordings, accuracy {(pred == true).mean()*100:.1f}%")
    print("F1: " + " | ".join(f"{k} {v*100:.1f} [{np.nanpercentile(b, 2.5)*100:.0f}-{np.nanpercentile(b, 97.5)*100:.0f}]" for k, (v, b) in columns.items()))
    for c, n in enumerate(NAMES):
        print(f"  true {n:7s} ({confusion[c].sum():3d}) -> " + ", ".join(f"{m} {confusion[c, j]}" for j, m in enumerate(NAMES)))
    return {"accuracy": float((pred == true).mean()), "confusion": confusion.tolist(),
            "f1": {k: [float(v), *np.nanpercentile(b, [2.5, 97.5]).tolist()] for k, (v, b) in columns.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test on 1000 AliveCor recordings")
    parser.add_argument("--folder", default="./data/CINC")
    parser.add_argument("--models", nargs="+", default=["ResNet", "ECG-JEPA", "ECGFounder", "ST-MEM"], choices=[*MODELS, "ALADIN"])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--pretrained", default="./new_weights/pretrained")
    parser.add_argument("--results-folder", default="./new_weights/stanford")
    parser.add_argument("--output-folder", default="./new_weights/alivecor")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    maybe_mkdir_p(args.output_folder)

    sample = select_records(args.folder, args.output_folder, args.n)
    records = list(sample)
    true = np.array([LABELS.index(l) for l in sample.values()])
    for name in args.models:
        results = {}
        if name == "ALADIN":
            outputs = {}
            for path in glob.glob(join(args.output_folder, "aladin", "batch_*.pkl")):
                with open(path, "rb") as f:
                    outputs.update({record: o for (record, _), o in pickle.load(f).items()})
            assert set(outputs) == set(records), f"ALADIN: {len(outputs)} of {len(records)} recordings"
            failed = [r for r in records if "error" in outputs[r]]
            print("ALADIN failed, counted as other:", failed)
            for title, findings in (("ALADIN", False), ("ALADIN, findings count as other", True)):
                pred = np.array([2 if r in failed else answer(aladin_shares(outputs[r], findings)) for r in records])
                results[title] = evaluate(title, pred, true)
        else:
            cache = join(args.output_folder, f"probabilities_{name}.npz")
            if not isfile(cache):
                with ProcessPoolExecutor(4) as pool:
                    windows = list(pool.map(partial(make_windows, args.folder, name), records, chunksize=16))
                p = predict_probabilities(name, load_network(name, args.results_folder, args.pretrained, device), np.concatenate(windows), device)
                np.savez(cache, p=p, n=[len(w) for w in windows], records=records, classes=CLASSES)
            saved = np.load(cache)
            assert saved["records"].tolist() == records and np.isfinite(saved["p"]).all()
            pooled = max_pool(saved["p"], saved["n"])
            labels = logits_to_labels(torch.logit(torch.from_numpy(pooled), eps=1e-12)).numpy()
            pred = np.array([answer_networks({c for c, x in zip(CLASSES, l) if x}) for l in labels])
            scores = four_classes(pooled)
            results = {"threshold 0.5": evaluate(f"{name}, max pooling", pred, true),
                       "highest class": evaluate(f"{name}, max pooling, highest class", scores.argmax(1), true),
                       "auroc": auroc(scores, np.eye(4, dtype=bool)[true]).tolist()}
            print("AUROC: " + " | ".join(f"{c} {a:.3f}" for c, a in zip(NAMES, results["auroc"])))
        with open(join(args.output_folder, f"results_{name}.json"), "w") as f:
            json.dump(results, f, indent=1)
