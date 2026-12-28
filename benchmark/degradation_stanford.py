"""
Signal degradation: noise of the MIT-BIH Noise Stress Test Database (baseline wander, electrode motion and muscle artefact)
is added to the 30 s recordings of the 98 held out Stanford patients, at 24 to -6 dB in steps of 6 dB (the levels of that
database). Every repeat uses a new random 30 s of the noise, from a random channel, per patient and type of noise. The same
piece is used for all SNRs and all models. Nothing is trained again.

SNR = 10*log10(S/N), S = A^2/8 with A the peak-to-peak amplitude of the QRS complexes, as in the program nst of the
database (5% of the smallest and largest are left out), N = variance of the piece of noise that is added. The QRS complexes are
those that ALADIN finds in the clean recording; with fewer than 3 beats A is the median peak-to-peak amplitude per second.

Decisions are those of compare_30s_stanford.py. The outputs are saved, the scores are calculated in plot_degradation.py.
Every batch of ALADIN has its own file, ordered by repeat, so that an interrupted run continues where it stopped.

Run from the root of the repository: python benchmark/degradation_stanford.py networks (then aladin, then ablations)
"""
import argparse
import json
import os
import pickle
import time
import traceback

import numpy as np
import torch
import wfdb
from scipy.signal import resample_poly

from load import prepare_segments
from train_stanford import CLASSES, FS, WINDOW, load_stanford

NOISES = ["bw", "em", "ma"]
SNRS = [24, 18, 12, 6, 0, -6]
REPEATS = 10
FOLDER = "./new_weights/degradation"
CACHE = "./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl"
NETWORKS = ["ResNet", "ECGFounder"]
ABLATIONS = ["NALA-MLP", "LogitTransformer", "BeatTransformer"]


def load_noise(folder="./data/NSTDB"):
    """{type: [2 channels, samples at 200 Hz]}"""
    out = {}
    for name in NOISES:
        record = wfdb.rdrecord(os.path.join(folder, name))
        assert record.fs == 360 and np.isfinite(record.p_signal).all()
        out[name] = resample_poly(record.p_signal, 5, 9, axis=0, padtype="line").T
    return out


def amplitude(ecg, beats):
    peaks = [np.ptp(ecg[max(0, r-FS//20):r+FS//20+1]) for r in beats]
    if len(peaks) < 3:
        return float(np.median(np.ptp(ecg.reshape(-1, FS), axis=1)))
    peaks, k = np.sort(peaks), int(0.05*len(peaks))
    return float(np.mean(peaks[k:len(peaks)-k]))


class Degraded:
    def __init__(self):
        records, ecgs, masks = load_stanford("./data/STANFORD")
        with open("./new_weights/stanford/split.json") as f:
            self.names = json.load(f)["held_out"]
        index = [records.index(r) for r in self.names]
        self.ecgs, self.masks = ecgs[index], masks[index]
        with open(CACHE, "rb") as f:
            cache = pickle.load(f)
        self.power = np.array([amplitude(e, [int(q["r"]) for q in cache[r]["qrs"]])**2/8 for e, r in zip(self.ecgs, self.names)])
        assert (self.power > 0).all()
        self.noise = load_noise()

    def piece(self, noise, repeat, patient):
        """30 s of noise with variance 1"""
        rng = np.random.default_rng([repeat, NOISES.index(noise), patient])
        x = self.noise[noise][rng.integers(2)]
        start = rng.integers(len(x) - 3*WINDOW + 1)
        x = x[start:start+3*WINDOW] - x[start:start+3*WINDOW].mean()
        return x/x.std()

    def ecg(self, noise, snr, repeat, patient):
        """noise None: the clean recording"""
        if noise is None:
            return self.ecgs[patient]
        return self.ecgs[patient] + self.piece(noise, repeat, patient)*np.sqrt(self.power[patient]/10**(snr/10))


def conditions(repeats=REPEATS):
    return [(None, None, 0)] + [(n, s, r) for r in range(repeats) for n in NOISES for s in SNRS]


def write(obj, path):
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)


def run_networks(data, device):
    from auroc_stanford import MODELS
    from noise_holter import load_network, predict_probabilities, preprocess
    for name in NETWORKS:
        net, out = load_network(name, "./new_weights/stanford", "./new_weights/pretrained", device), {}
        file = "results_70-30.json" if name == "ResNet" else os.path.join(MODELS[name][2], f"results_70-30_{MODELS[name][1]}.json")
        for i, c in enumerate(conditions()):
            ecgs = np.stack([data.ecg(*c, k) for k in range(len(data.names))])
            if name == "ResNet": #resampled per 30 s, as in its final test
                windows = np.concatenate([prepare_segments(ecg, FS)[:, 0] for ecg in ecgs])
            else:
                windows = preprocess(name, ecgs/1000) #preprocess() goes from mV to uV
            out[c] = predict_probabilities(name, net, windows, device).reshape(len(ecgs), 3, -1)
            if c[0] is None:
                with open(os.path.join("./new_weights/stanford", file)) as f:
                    saved = json.load(f)
                difference = np.abs(out[c].reshape(-1, len(CLASSES)) - np.array(saved["probabilities"])).max()
                print(f"CHECK {name}: largest difference with the final test {difference:.1e}", flush=True)
                assert saved["records"] == data.names and difference < 2e-3
            if i % 30 == 0:
                print(name, i, "of", len(conditions()), flush=True)
        write({"names": data.names, "p": out}, os.path.join(FOLDER, f"probabilities_{name}.pkl"))


def run_aladin(data, device, size):
    from aladin.core import Record
    from aladin.logicengine.logic import LogicEngine
    from beat_transformer_stanford import prepare, tokens
    from cache_aladin_batches import load_aladin
    from logit_transformer_stanford import CHANNELS
    from nala_features import Recording
    aladin = load_aladin(device)
    items = [(c, k) for c in conditions() for k in range(len(data.names))]
    batches = [items[i:i+size] for i in range(0, len(items), size)]
    os.makedirs(os.path.join(FOLDER, "aladin"), exist_ok=True)
    path = lambda i: os.path.join(FOLDER, "aladin", f"batch_{size}_{i:04d}.pkl")

    def analyse(batch):
        records = [Record({"II": data.ecg(*c, k)}, FS, "bench", f"{i}") for i, (c, k) in enumerate(batch)]
        aladin.segmenter.batch(records)
        aladin.reflection.batch(records)
        out = {}
        for item, record in zip(batch, records):
            error = None
            try:
                LogicEngine(debug=False).diagnose(record)
            except Exception:
                error = traceback.format_exc()
                print("LOGIC ENGINE FAILED", item, error[-300:], flush=True)
            d = record.to_dict()
            p = np.stack([d["delineations"][c]["logits"] for c in CHANNELS]).astype(np.float64).clip(1e-5, 1 - 1e-5)
            beats, recording = prepare(d), Recording(d)
            out[item] = {"error": error, "diagnosis": [] if error else [(x["name"], int(x["onset"]), int(x["offset"])) for x in d["diagnosis"]],
                         "logits": (np.log(p/(1 - p))/5).astype(np.float16), #as load_logits()
                         "tokens": [tokens(beats, s) for s in range(0, 3*WINDOW, WINDOW)],
                         "features": np.stack([recording.features(s, s + WINDOW) for s in range(0, 3*WINDOW, WINDOW)])}
        return out

    todo = [i for i in range(len(batches)) if not os.path.exists(path(i))]
    for done, i in enumerate(todo, 1):
        start = time.time()
        try:
            out = analyse(batches[i])
        except Exception:
            print(f"batch {i} failed, one by one\n{traceback.format_exc()}", flush=True)
            out = {}
            for item in batches[i]:
                try:
                    out.update(analyse([item]))
                except Exception:
                    out[item] = {"error": traceback.format_exc(), "diagnosis": [], "logits": None, "tokens": None, "features": None}
                    print("FAILED", item, out[item]["error"][-300:], flush=True)
        write(out, path(i))
        print(f"\nDONE {done}/{len(todo)} batch {i} repeat {batches[i][-1][0][2]} {time.time() - start:.1f} s", flush=True)


def load_aladin_outputs(names):
    """{condition: [output per patient]} of the conditions that are complete"""
    import glob
    outputs = {}
    for path in sorted(glob.glob(os.path.join(FOLDER, "aladin", "batch_*.pkl"))):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    return {c: [outputs[c, k] for k in range(len(names))] for c in conditions() if all((c, k) in outputs for k in range(len(names)))}


def run_ablations(data):
    """The first seed, as in the other comparisons"""
    from transformers_external import probabilities
    outputs = load_aladin_outputs(data.names)
    print(len(outputs), "of", len(conditions()), "conditions")
    failed = [(c, k) for c, o in outputs.items() for k, x in enumerate(o) if x["features"] is None]
    print("without output of the network:", failed)
    saved_files = {"NALA-MLP": "nala_mlp", "LogitTransformer": "logit_transformer_optuna_extended", "BeatTransformer": "beat_transformer_optuna_extended"}
    for name in ABLATIONS:
        windows, keys = [], []
        for c, o in outputs.items():
            for k, x in enumerate(o):
                if x["features"] is not None:
                    keys.append((c, k))
                    windows += {"NALA-MLP": lambda: list(x["features"]), "BeatTransformer": lambda: x["tokens"],
                                "LogitTransformer": lambda: list(x["logits"].astype(np.float32).reshape(-1, 3, WINDOW).transpose(1, 0, 2))}[name]()
        p = probabilities(name, 0, windows).reshape(-1, 3, len(CLASSES))
        out = {c: np.zeros((len(data.names), 3, len(CLASSES))) for c in outputs}
        for (c, k), q in zip(keys, p):
            out[c][k] = q
        with open(f"./new_weights/stanford/{saved_files[name]}/results.json") as f:
            saved = json.load(f)
        order = [saved["records"].index(r) for r in data.names]
        original = 1/(1 + np.exp(-np.array(saved["logits_per_seed"][0]))).reshape(-1, 3, len(CLASSES))[order]
        print(f"CHECK {name}: largest difference with the clean Stanford test {np.abs(out[None, None, 0] - original).max():.1e}, other decisions {((out[None, None, 0] > 0.5) != (original > 0.5)).sum()}")
        write({"names": data.names, "p": out}, os.path.join(FOLDER, f"probabilities_{name}.pkl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add noise to the held out Stanford recordings and run the models")
    parser.add_argument("step", choices=["networks", "aladin", "ablations"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=49)
    args = parser.parse_args()
    os.makedirs(FOLDER, exist_ok=True)
    data = Degraded()
    if args.step == "networks":
        run_networks(data, torch.device(args.device))
    elif args.step == "aladin":
        run_aladin(data, args.device, args.batch)
    else:
        torch.set_num_threads(3)
        run_ablations(data)
