"""
Test the models that were fine-tuned on Stanford (finetune_stanford.py) on the Noise Holter Database, without any training.

Noise:   per segment. N2 (unreadable) is noise, Clean and N1 (QRS complexes still reliable) are good signal.
Rhythms: per window of 10 s, in segments of at least 10 s that are Clean or N1. A window has a rhythm label if the beats
         with that note cover at least 1 s, as in the Stanford dataset. AV block has no type and no beat notes: the label
         is that of the segment, and the highest of the three AV block outputs is used.
The outputs of both leads are averaged. Segments shorter than 10 s are extended with zeros and reported separately.

Run from the root of the repository: python benchmark/noise_holter.py --models ECGFounder ST-MEM
"""
import argparse
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch
import wfdb
from batchgenerators.utilities.file_and_folder_operations import isfile, join, maybe_mkdir_p

from auroc_stanford import MODELS, auroc, load_finetuned
from finetune_stanford import predict_windows
from load import prepare_segments
from model import HannunNet, logits_to_labels
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW

NOISE = CLASSES.index("NOISE")
AVB = [CLASSES.index(c) for c in ("AVB_TYPE2", "SUDDEN_BRADY", "WENCKEBACH")]
#beat notes of a rhythm, and notes of related rhythms that are neither right nor wrong
RHYTHMS = {"AFIB/AFL": (r"A\. (Fib|Flutter)", None), "BIGEMINY": ("BgV", "BgSV"), "TRIGEMINY": ("TgV", "TgSV"),
           "SVT": ("TachySV", "TachyA"), "VT": ("TachyV", None)}


def load_annotations(folder):
    """One dictionary per segment: record, patient, quality, length in samples, leads, coverage of the rhythms."""
    segments = []
    for path in sorted(glob.glob(join(folder, "segments", "*.hea"))):
        header = wfdb.rdheader(path[:-4])
        annotation = wfdb.rdann(path[:-4], "atr")
        quality, events = re.fullmatch(r"CLASS:(\w+) \| NOISE:.*? \| EVENTS:(.*)", header.comments[0]).groups()
        assert header.fs == FS and quality in ("Clean", "N1", "N2")
        n = max(1, header.sig_len//WINDOW)
        borders = np.append(annotation.sample, header.sig_len)

        def covered(pattern):
            mask = np.zeros(max(header.sig_len, WINDOW), dtype=bool)
            for i, note in enumerate(annotation.aux_note):
                if pattern and re.search(pattern, note):
                    mask[borders[i]:borders[i+1]] = True
            return [bool(mask[k*WINDOW:(k+1)*WINDOW].sum() >= MIN_OVERLAP) for k in range(n)]

        name = os.path.basename(path)[:-4]
        segments.append({"record": name, "patient": name.split("-")[0], "quality": quality, "length": header.sig_len, "leads": header.n_sig,
                         "windows": n, "avb": "AVB" in events, "labels": {r: covered(a) for r, (a, _) in RHYTHMS.items()},
                         "ignore": {r: covered(b) for r, (_, b) in RHYTHMS.items()}})
    return segments


def preprocess(name, ecgs, tail=False, short="reflect"):
    """
    Preprocessed windows of 10 s for a model, [leads*windows, samples]. ecgs: [leads, samples] in mV at 200 Hz.
    tail: add a window at the end of the ECG if its length is not a multiple of 10 s.
    short: how an ECG shorter than 10 s is extended, by mirroring ("reflect") or with zeros after filtering and scaling the
    real signal ("zero"; the end is NaN here, which scale_window() turns into zeros).
    """
    assert np.isfinite(ecgs).all()
    network = MODELS[name][0]
    fs = FS if network is None else network.fs
    ecgs = ecgs*1000 #in uV, like the signals of Stanford
    if network is not None:
        ecgs = network.preprocess(ecgs)
    size = 10*fs
    if ecgs.shape[1] < size:
        if short == "zero" and network is None:
            return np.concatenate([prepare_segments(ecg, FS)[:, 0] for ecg in ecgs]).astype(np.float32) #appends the zeros itself
        missing = ((0, 0), (0, size - ecgs.shape[1]))
        ecgs = np.pad(ecgs, missing, mode="reflect") if short == "reflect" else np.pad(ecgs, missing, constant_values=np.nan)
    starts = list(range(0, ecgs.shape[1] - size + 1, size))
    if tail and ecgs.shape[1] - starts[-1] - size >= fs:
        starts.append(ecgs.shape[1] - size)
    windows = np.stack([ecgs[:, s:s+size] for s in starts], 1).reshape(-1, size)
    if network is None:
        windows = np.concatenate([prepare_segments(w, FS)[:, 0] for w in windows])
    return windows.astype(np.float32)


def make_windows(folder, name, short, record):
    return preprocess(name, wfdb.rdrecord(join(folder, "segments", record)).p_signal.T, short=short)


def load_network(name, results_folder, pretrained, device):
    network, key, subfolder = MODELS[name]
    if network is not None:
        return load_finetuned(network, key, join(results_folder, subfolder), pretrained, device)
    net = HannunNet(len(CLASSES), 1, 1).to(device).eval()
    net.load_state_dict(torch.load(join(results_folder, "HannunNet_checkpoint_final.pth"), map_location="cpu", weights_only=False)["network_weights"])
    return net


def predict_probabilities(name, net, windows, device):
    if MODELS[name][0] is not None:
        return torch.sigmoid(predict_windows(net, windows, device)).numpy()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(torch.from_numpy(windows[i:i+64, None]).to(device)).cpu().double()) for i in range(0, len(windows), 64)]).numpy()


def stack_leads(p):
    """[leads, windows, classes] -> [windows, 2, classes], NaN for a missing lead"""
    out = np.full((p.shape[1], 2, p.shape[2]), np.nan)
    out[:, :len(p)] = p.transpose(1, 0, 2)
    return out


def predict_segments(name, folder, segments, results_folder, pretrained, device, chunk=256, short="zero", per_lead=False):
    """Probabilities per window, averaged over the leads, in the order of the segments. per_lead: [windows, 2, classes], NaN for a missing lead"""
    net = load_network(name, results_folder, pretrained, device)
    output = []
    with ProcessPoolExecutor(4) as pool:
        for i in range(0, len(segments), chunk):
            part = segments[i:i+chunk]
            windows = list(pool.map(partial(make_windows, folder, name, short), [s["record"] for s in part], chunksize=16))
            p = predict_probabilities(name, net, np.concatenate(windows), device)
            first = 0
            for s, w in zip(part, windows):
                assert len(w) == s["leads"]*s["windows"]
                leads = p[first:first+len(w)].reshape(s["leads"], s["windows"], -1)
                output.append(stack_leads(leads) if per_lead else leads.mean(0))
                first += len(w)
            print(f"{name}: {i + len(part)} of {len(segments)} segments", flush=True)
    return np.concatenate(output)


def decisions(p):
    return logits_to_labels(torch.logit(torch.from_numpy(p), eps=1e-12)).numpy()


def scores(score, pred, true):
    tp, fp, fn, tn = (pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum(), (~pred & ~true).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.array([auroc(score[:, None], true[:, None])[0], tp/(tp + fn), tn/(tn + fp), tp/(tp + fp), 2*tp/(2*tp + fp + fn)])


def evaluate(title, score, pred, true, patients, n_boot=1000):
    """Scores with 95% confidence intervals by resampling patients."""
    _, group = np.unique(patients, return_inverse=True)
    members = [np.flatnonzero(group == g) for g in range(group.max() + 1)]
    rng = np.random.default_rng(0)
    boot = np.array([scores(score[i], pred[i], true[i]) for i in (np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(n_boot))])
    value, (low, high) = scores(score, pred, true), np.nanpercentile(boot, [2.5, 97.5], axis=0)
    n_patients = len(np.unique(patients[true]))
    print(f"{title:34s} {true.sum():5d}/{len(true):5d} ({n_patients:3d} pat) | AUROC {value[0]:.3f} [{low[0]:.2f}-{high[0]:.2f}] | " +
          " | ".join(f"{k} {value[j]*100:5.1f} [{low[j]*100:.0f}-{high[j]*100:.0f}]" for j, k in enumerate(("sens", "spec", "ppv", "F1"), 1)))
    return {"positive": int(true.sum()), "total": len(true), "positive_patients": n_patients,
            **{k: [float(value[j]), float(low[j]), float(high[j])] for j, k in enumerate(("auroc", "sensitivity", "specificity", "ppv", "f1"))}}


def evaluate_model(segments, p):
    results = {}
    n = np.array([s["windows"] for s in segments])
    index = np.repeat(np.arange(len(segments)), n)
    quality, patient = np.array([s["quality"] for s in segments]), np.array([s["patient"] for s in segments])
    long = np.array([s["length"] >= WINDOW for s in segments])

    mean = np.add.reduceat(p, np.append(0, np.cumsum(n)[:-1]))/n[:, None]
    score, pred = mean[:, NOISE], decisions(mean)[:, NOISE]
    for title, use in (("Noise, all segments", long | True), ("Noise, >= 10 s", long), ("Noise, < 10 s", ~long),
                       ("Noise, N2 against Clean", quality != "N1"), ("Noise, N2 against N1", quality != "Clean")):
        results[title] = evaluate(title, score[use], pred[use], quality[use] == "N2", patient[use])
    print("called noise:", ", ".join(f"{q} {pred[quality == q].mean()*100:.1f}%" for q in ("Clean", "N1", "N2")))

    labels = decisions(p)
    for rhythm in [*RHYTHMS, "AV block"]:
        if rhythm == "AV block":
            true, ignore = np.array([s["avb"] for s in segments])[index], np.zeros(len(p), dtype=bool)
            score, pred = p[:, AVB].max(1), labels[:, AVB].any(1)
        else:
            true = np.concatenate([s["labels"][rhythm] for s in segments])
            ignore = np.concatenate([s["ignore"][rhythm] for s in segments]) & ~true
            score, pred = p[:, CLASSES.index(rhythm)], labels[:, CLASSES.index(rhythm)]
        for subset in ("Clean", "N1", "Clean+N1"):
            use = long[index] & ~ignore & np.isin(quality[index], subset.split("+"))
            if true[use].any():
                results[f"{rhythm}, {subset}"] = evaluate(f"{rhythm}, {subset}", score[use], pred[use], true[use], patient[index][use])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the fine-tuned models on the Noise Holter Database")
    parser.add_argument("--folder", default=glob.glob("./data/noise-holter-database-a*")[0])
    parser.add_argument("--models", nargs="+", default=["ECGFounder", "ST-MEM"], choices=list(MODELS))
    parser.add_argument("--pretrained", default="./new_weights/pretrained")
    parser.add_argument("--results-folder", default="./new_weights/stanford")
    parser.add_argument("--output-folder", default="./new_weights/noise_holter")
    parser.add_argument("--per-lead", action="store_true", help="only save the probabilities per lead (probabilities_per_lead_*.npz), and check them against the averages")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    maybe_mkdir_p(args.output_folder)

    segments = load_annotations(args.folder)
    records = np.array([s["record"] for s in segments])
    for name in args.models:
        cache = join(args.output_folder, f"probabilities_{name}.npz")
        if args.per_lead:
            p = predict_segments(name, args.folder, segments, args.results_folder, args.pretrained, device, per_lead=True)
            print(f"CHECK {name}: largest difference with the saved average {np.abs(np.nanmean(p, 1) - np.load(cache)['p']).max():.1e}", flush=True)
            np.savez(join(args.output_folder, f"probabilities_per_lead_{name}.npz"), p=p, records=records, classes=CLASSES)
            continue
        if not isfile(cache):
            np.savez(cache, p=predict_segments(name, args.folder, segments, args.results_folder, args.pretrained, device), records=records, classes=CLASSES)
        saved = np.load(cache)
        assert np.array_equal(saved["records"], records)
        print(f"\n=== {name}: {len(segments)} segments, {len(saved['p'])} windows")
        results = evaluate_model(segments, saved["p"])
        with open(join(args.output_folder, f"results_{name}.json"), "w") as f:
            json.dump(results, f, indent=1)
