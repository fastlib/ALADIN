"""
Test the transformers on the output of ALADIN (logit_transformer_stanford.py and beat_transformer_stanford.py, trained on
Stanford, without crops) on the 1000 AliveCor recordings and the Noise Holter Database, without any training. Windows,
labels, pooling and thresholds are those of the other networks in alivecor.py and noise_holter.py.

The versions without crops had the highest AP on the inner validation patients of Stanford. Seed 0 is the main result, as
on Stanford; the other seeds show how much depends on chance. Segments shorter than 10 s (only used for noise) are extended
by mirroring for the logit transformer; the beat transformer gets the beats that there are.

Needs cache_aladin_batches.py and cache_aladin_beats.py of both datasets.
Run from the root of the repository: python benchmark/transformers_external.py
"""
import contextlib
import glob
import io
import json
import pickle
from functools import partial

import numpy as np
import torch

import alivecor
import noise_holter
from auroc_stanford import auroc
from beat_transformer_stanford import BeatTransformer, collate, prepare, tokens
from logit_transformer_stanford import CHANNELS, LogitTransformer
from model import logits_to_labels
from train_stanford import CLASSES, FS, WINDOW

SEEDS = 5
RHYTHMS = ["AFIB/AFL", "AV block", "BIGEMINY", "TRIGEMINY", "SVT", "VT"]


def load(name, seed):
    folder = "logit_transformer" if name == "LogitTransformer" else "beat_transformer"
    saved = torch.load(f"./new_weights/stanford/{folder}/{folder}_seed{seed}.pth", map_location="cpu", weights_only=False)
    assert saved["classes"] == CLASSES
    weights = {k: v for k, v in saved["network_weights"].items() if k != "position"} #fixed, not trained
    net = LogitTransformer() if name == "LogitTransformer" else BeatTransformer()
    net.load_state_dict(weights)
    stats = {k: [np.asarray(a) for a in v] for k, v in saved["statistics"].items()} if "statistics" in saved else None
    return net.eval(), stats


def inputs(d, tail):
    """Input of both networks for every window of 10 s of one lead"""
    length = d["length"]
    p = np.stack([d["delineations"][c]["logits"] for c in CHANNELS]).astype(np.float64).clip(1e-5, 1 - 1e-5)
    x = (np.log(p/(1 - p))/5).astype(np.float32) #as load_logits()
    if length < WINDOW:
        x = np.pad(x, ((0, 0), (0, WINDOW - length)), mode="reflect")
    starts = list(range(0, x.shape[1] - WINDOW + 1, WINDOW))
    if tail and x.shape[1] - starts[-1] - WINDOW >= FS:
        starts.append(x.shape[1] - WINDOW)
    record = prepare(d)
    return [x[:, s:s+WINDOW] for s in starts], [tokens(record, s) for s in starts]


def probabilities(name, seed, windows, batch=256):
    net, stats = load(name, seed)
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), batch):
            part = windows[i:i+batch]
            out.append(net(torch.from_numpy(np.stack(part))) if stats is None else net(*collate(part, stats)))
    p = torch.sigmoid(torch.cat(out).double()).numpy()
    assert np.isfinite(p).all()
    return p


def test_alivecor(p, n, true, title):
    pooled = alivecor.max_pool(p, n)
    labels = logits_to_labels(torch.logit(torch.from_numpy(pooled), eps=1e-12)).numpy()
    pred = np.array([alivecor.answer_networks({c for c, x in zip(CLASSES, l) if x}) for l in labels])
    result = alivecor.evaluate(title, pred, true)
    result["auroc"] = auroc(alivecor.four_classes(pooled), np.eye(4, dtype=bool)[true]).tolist()
    return result


def mean_f1(results):
    return float(np.mean([results["Noise, all segments"]["f1"][0]] + [results[f"{r}, Clean"]["f1"][0] for r in RHYTHMS]))


if __name__ == "__main__":
    torch.set_num_threads(6)
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())
    names = ["LogitTransformer", "BeatTransformer"]

    with open("./new_weights/alivecor/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    sample = alivecor.select_records("./data/CINC", "./new_weights/alivecor", 1000)
    true = np.array([alivecor.LABELS.index(l) for l in sample.values()])
    both = [inputs(beats[r, 0], tail=True) for r in sample]
    n = np.array([len(w) for w, _ in both])
    other = np.load("./new_weights/alivecor/probabilities_ECGFounder.npz")
    assert other["records"].tolist() == list(sample) and np.array_equal(other["n"], n), "other windows than the networks"
    for j, name in enumerate(names):
        p = [probabilities(name, seed, [w for r in both for w in r[j]]) for seed in range(SEEDS)]
        results = {"threshold 0.5": test_alivecor(p[0], n, true, f"AliveCor, {name}, max pooling")}
        with quiet():
            results["mean F1 per seed"] = [test_alivecor(q, n, true, "")["f1"]["Mean of 4"][0] for q in p]
        print("mean F1 per seed", np.round(np.array(results["mean F1 per seed"])*100, 1), f"average {np.mean(results['mean F1 per seed'])*100:.1f}")
        np.savez(f"./new_weights/alivecor/probabilities_{name}.npz", p=p[0], n=n, records=list(sample), classes=CLASSES)
        with open(f"./new_weights/alivecor/results_{name}.json", "w") as f:
            json.dump(results, f, indent=1)

    with open("./new_weights/noise_holter/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    segments = noise_holter.load_annotations(glob.glob("./data/noise-holter-database-a*")[0])
    both = [[inputs(beats[s["record"], k], tail=False) for k in range(s["leads"])] for s in segments]
    assert all(len(lead[0]) == s["windows"] for s, leads in zip(segments, both) for lead in leads)
    shapes = [(s["leads"], s["windows"]) for s in segments]
    for j, name in enumerate(names):
        per_seed = []
        for seed in range(SEEDS):
            flat = probabilities(name, seed, [w for leads in both for lead in leads for w in lead[j]])
            parts = np.split(flat, np.cumsum([a*b for a, b in shapes])[:-1])
            p = np.concatenate([q.reshape(*shape, -1).mean(0) for q, shape in zip(parts, shapes)]) #average of the leads
            if seed == 0:
                print(f"\n=== Noise Holter, {name}")
                results = noise_holter.evaluate_model(segments, p)
                np.savez(f"./new_weights/noise_holter/probabilities_{name}.npz", p=p, records=[s["record"] for s in segments], classes=CLASSES)
                per_seed.append(mean_f1(results))
            else:
                full = noise_holter.evaluate
                noise_holter.evaluate = partial(full, n_boot=2) #no intervals
                with quiet():
                    per_seed.append(mean_f1(noise_holter.evaluate_model(segments, p)))
                noise_holter.evaluate = full
        print("mean of 7 F1 per seed", np.round(np.array(per_seed)*100, 1), f"average {np.mean(per_seed)*100:.1f}")
        with open(f"./new_weights/noise_holter/results_{name}.json", "w") as f:
            json.dump({**results, "mean F1 per seed": per_seed}, f, indent=1)
