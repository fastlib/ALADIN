"""
Test the models on the output of ALADIN, trained on Stanford (both transformers of search_transformers_stanford.py, after the
extended search, and NALA + MLP of nala_mlp_stanford.py), on the 1000 AliveCor recordings and the Noise Holter Database, without any training. Windows,
labels, pooling and thresholds are those of the other networks in alivecor.py and noise_holter.py.

Seed 0 is the main result, as
on Stanford; the other seeds show how much depends on chance. Segments shorter than 10 s (only used for noise) are extended
with "no waves" (probability 0) for the logit transformer; the other two get the beats that there are. AliveCor still uses mirroring.

Needs cache_aladin_batches.py and cache_aladin_beats.py of both datasets.
Run from the root of the repository: python benchmark/transformers_external.py --datasets alivecor noise_holter
"""
import argparse
import contextlib
import glob
import io
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch

import alivecor
import noise_holter
from auroc_stanford import auroc
from beat_transformer_stanford import BeatTransformer, collate, prepare, tokens
from logit_transformer_stanford import CHANNELS, LogitTransformer
from model import logits_to_labels
from nala_features import FEATURES, from_beats, normalized_ecg
from nala_mlp_stanford import MLP
from train_stanford import CLASSES, FS, WINDOW

SEEDS = 5
RHYTHMS = ["AFIB/AFL", "AV block", "BIGEMINY", "TRIGEMINY", "SVT", "VT"]


NAMES = ["LogitTransformer", "BeatTransformer", "NALA-MLP"]


def load(name, seed):
    folder, file = {"LogitTransformer": ("logit_transformer_optuna_extended", "logit_transformer"), "BeatTransformer": ("beat_transformer_optuna_extended", "beat_transformer"),
                    "NALA-MLP": ("nala_mlp", "nala_mlp")}[name]
    saved = torch.load(f"./new_weights/stanford/{folder}/{file}_seed{seed}.pth", map_location="cpu", weights_only=False)
    assert saved["classes"] == CLASSES and saved["seed"] == seed
    weights, params = {k: v for k, v in saved["network_weights"].items() if k != "position"}, saved["params"] #position is fixed, not trained
    if name == "NALA-MLP":
        net = MLP(weights["mean"], weights["std"], params["hidden"], params["dropout"])
        stats = [FEATURES.index(f) for f in saved["features"]]
    else:
        net = (LogitTransformer if name == "LogitTransformer" else BeatTransformer)(**{k: params[k] for k in ("dim", "layers", "heads", "ff")})
        stats = {k: [np.asarray(a) for a in v] for k, v in saved["statistics"].items()} if "statistics" in saved else None
    net.load_state_dict(weights)
    return net.eval(), stats


def inputs(d, tail, ecg, short="reflect"):
    """Input of the three networks for every window of 10 s of one lead. short: mirror a short recording, or "empty": no waves after its end"""
    length = d["length"]
    p = np.stack([d["delineations"][c]["logits"] for c in CHANNELS]).astype(np.float64).clip(1e-5, 1 - 1e-5)
    x = (np.log(p/(1 - p))/5).astype(np.float32) #as load_logits()
    if length < WINDOW:
        missing = ((0, 0), (0, WINDOW - length))
        x = np.pad(x, missing, mode="reflect") if short == "reflect" else np.pad(x, missing, constant_values=np.log(1e-5/(1 - 1e-5))/5) #probability 0
    starts = list(range(0, x.shape[1] - WINDOW + 1, WINDOW))
    if tail and x.shape[1] - starts[-1] - WINDOW >= FS:
        starts.append(x.shape[1] - WINDOW)
    record, recording = prepare(d), from_beats(d, ecg)
    return [x[:, s:s+WINDOW] for s in starts], [tokens(record, s) for s in starts], [recording.features(s, min(s + WINDOW, length)) for s in starts]


def probabilities(name, seed, windows, batch=256):
    net, stats = load(name, seed)
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), batch):
            part = windows[i:i+batch]
            if name == "NALA-MLP":
                out.append(net(torch.from_numpy(np.stack(part)[:, stats])))
            else:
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


def load_ecgs(folder, beats, keys):
    """{(record, lead): normalized ECG}"""
    with ProcessPoolExecutor(3) as pool:
        return dict(zip(keys, pool.map(normalized_ecg, [f"{folder}/{r}" for r, _ in keys], [k for _, k in keys], [beats[key]["length"] for key in keys], chunksize=32)))


def mean_f1(results):
    return float(np.mean([results["Noise, all segments"]["f1"][0]] + [results[f"{r}, Clean"]["f1"][0] for r in RHYTHMS]))


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def run_alivecor():
    with open("./new_weights/alivecor/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    sample = alivecor.select_records("./data/CINC", "./new_weights/alivecor", 1000)
    true = np.array([alivecor.LABELS.index(l) for l in sample.values()])
    ecgs = load_ecgs("./data/CINC/training2017", beats, [(r, 0) for r in sample])
    both = [inputs(beats[r, 0], True, ecgs[r, 0]) for r in sample]
    n = np.array([len(w) for w, _, _ in both])
    other = np.load("./new_weights/alivecor/probabilities_ECGFounder.npz")
    assert other["records"].tolist() == list(sample) and np.array_equal(other["n"], n), "other windows than the networks"
    for j, name in enumerate(NAMES):
        p = [probabilities(name, seed, [w for r in both for w in r[j]]) for seed in range(SEEDS)]
        results = {"threshold 0.5": test_alivecor(p[0], n, true, f"AliveCor, {name}, max pooling")}
        with quiet():
            results["mean F1 per seed"] = [test_alivecor(q, n, true, "")["f1"]["Mean of 4"][0] for q in p]
        print("mean F1 per seed", np.round(np.array(results["mean F1 per seed"])*100, 1), f"average {np.mean(results['mean F1 per seed'])*100:.1f}")
        np.savez(f"./new_weights/alivecor/probabilities_{name}.npz", p=p[0], n=n, records=list(sample), classes=CLASSES)
        with open(f"./new_weights/alivecor/results_{name}.json", "w") as f:
            json.dump(results, f, indent=1)


def run_noise_holter():
    with open("./new_weights/noise_holter/aladin_beats.pkl", "rb") as f:
        beats = pickle.load(f)
    folder, = glob.glob("./data/noise-holter-database-a*")
    segments = noise_holter.load_annotations(folder)
    ecgs = load_ecgs(f"{folder}/segments", beats, [(s["record"], k) for s in segments for k in range(s["leads"])])
    both = [[inputs(beats[s["record"], k], False, ecgs[s["record"], k], short="empty") for k in range(s["leads"])] for s in segments]
    assert all(len(lead[0]) == s["windows"] for s, leads in zip(segments, both) for lead in leads)
    shapes = [(s["leads"], s["windows"]) for s in segments]
    for j, name in enumerate(NAMES):
        per_seed = []
        for seed in range(SEEDS):
            flat = probabilities(name, seed, [w for leads in both for lead in leads for w in lead[j]])
            parts = np.split(flat, np.cumsum([a*b for a, b in shapes])[:-1])
            p = np.concatenate([q.reshape(*shape, -1).mean(0) for q, shape in zip(parts, shapes)]) #average of the leads
            if seed == 0:
                stacked = np.concatenate([noise_holter.stack_leads(q.reshape(*shape, -1)) for q, shape in zip(parts, shapes)])
                np.savez(f"./new_weights/noise_holter/probabilities_per_lead_{name}.npz", p=stacked, records=[s["record"] for s in segments], classes=CLASSES)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the models on the output of ALADIN on AliveCor and the Noise Holter Database")
    parser.add_argument("--datasets", nargs="+", choices=["alivecor", "noise_holter"], default=["alivecor", "noise_holter"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    if "alivecor" in args.datasets:
        run_alivecor()
    if "noise_holter" in args.datasets:
        run_noise_holter()
