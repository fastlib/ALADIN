"""
Beats and P waves of ALADIN for the beat transformer, from the saved network output of cache_aladin_batches.py. Only the
steps after the network run again (self-reflection and logic engine), on the original ECG. The uncertainties of the network
were not saved: the final noise and AF regions and the final abnormal QRS flags are used instead. With --dataset stanford,
the same is done for the Stanford recordings, of which the complete output is known, as a test of this approximation.

Every item is as prepare() of beat_transformer_stanford.py expects it, in samples of 200 Hz.
Run from the root of the repository: python benchmark/cache_aladin_beats.py --dataset alivecor (noise_holter or stanford)
"""
import argparse
import contextlib
import glob
import io
import json
import multiprocessing
import os
import pickle
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import wfdb

FS = 200
CHANNELS = ["p", "qrs", "abnormal_qrs", "t", "noise", "afib"] #order of cpp_backend.Delineations
THRESHOLDS = {"p": 0.25, "qrs": 0.5, "t": 0.5, "abnormal_qrs": 0.5} #of ALADIN's segmenter
FOLDERS = {"alivecor": "./data/CINC/training2017", "noise_holter": "./data/noise-holter-database-a*/segments", "stanford": "./data/STANFORD"}


def rounding_table():
    """
    The probabilities were saved with 16 bits, which turns e.g. 0.9998 into 1. The logits need that difference: this is the
    median original value of every rounded value above 0.99 in the Stanford training patients, per channel.
    """
    with open("./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl", "rb") as f:
        cache = pickle.load(f)
    with open("./new_weights/stanford/split.json") as f:
        records = json.load(f)["train"]
    table = {}
    for c in CHANNELS:
        p = np.concatenate([cache[r]["delineations"][c]["logits"] for r in records]).astype(np.float64)
        p = p[p > 0.98]
        rounded = p.astype(np.float16)
        table[c] = {float(v): float(np.median(p[rounded == v])) for v in np.unique(rounded) if v > 0.99}
    return table


def restore(p, table):
    out = np.asarray(p, dtype=np.float64).copy()
    for rounded, original in table.items():
        out[p == np.float16(rounded)] = original
    return out


def rebuild(ecg, fs, probabilities, masks):
    """to_dict() after the steps that follow the network. ecg in uV"""
    from aladin.backend.segmenter import UNetSegmenter
    from aladin.core import Record, cpp_backend
    from aladin.logicengine.logic import LogicEngine
    from aladin.selfreflection.reflection import Reflection
    record = Record({"II": ecg}, fs, "bench", "x")
    record = UNetSegmenter.preprocess(None, record) or record
    channels = []
    for c in CHANNELS:
        p = np.asarray(probabilities[c], dtype=np.float32)
        final = c in ("noise", "afib")
        #uncertain samples count as noise in the self-reflection, which reproduces the final noise regions
        uncertainty = masks[c].astype(np.float32) if c == "noise" else np.zeros_like(p)
        channels.append(cpp_backend.Delineation(p, uncertainty, masks[c].astype(bool) if final else p > THRESHOLDS[c]))
    record.cpp_record.delineations = cpp_backend.Delineations(*channels)
    Reflection().batch([record])
    try:
        LogicEngine(debug=False).diagnose(record)
    except ValueError: #no beat feature that is used here depends on it, one very noisy ECG fails
        pass
    return record.to_dict()


def to_200hz(d, probabilities, masks, r, abnormal, table):
    """The parts for prepare(), with the original probabilities, regions and abnormal flags"""
    fs = d["fs"]
    length = round(len(probabilities["p"])*FS/fs)
    moment = lambda n: int(round(n*FS/fs))
    position = np.arange(length)*fs/FS

    def wave(w):
        if not w:
            return {}
        ecg = np.asarray(w["ecg"], dtype=float)
        onset, offset = moment(w["onset"]), max(moment(w["offset"]), moment(w["onset"]) + 1)
        if fs != FS and len(ecg):
            ecg = np.interp(np.arange(round(len(ecg)*FS/fs))*fs/FS, np.arange(len(ecg)), ecg)
        return {**{k: w[k] for k in ("cluster_id", "inverted", "biphasic")}, "ecg": ecg, "onset": onset, "offset": offset}

    flags = dict(zip(r, abnormal))
    qrs = [{**{k: moment(q[k]) for k in ("r", "onset", "offset")}, "abnormal": flags.get(q["r"], q["abnormal"]), "double_p": q["double_p"], "pratio": q["pratio"], "snr": q["snr"],
            "p": wave(q["p"]), "t": {k: moment(q["t"][k]) for k in ("onset", "offset")} if q["t"] else {}} for q in d["qrs"]]
    values = {c: np.interp(position, np.arange(len(p)), np.nan_to_num(restore(p, table[c]))) for c, p in probabilities.items()}
    regions = {c: np.asarray(m)[np.minimum(np.round(position).astype(int), len(m) - 1)].astype(bool) for c, m in masks.items()}
    return {"fs": FS, "length": length, "qrs": qrs, "p": [wave(p) for p in d["p"]],
            "delineations": {c: {"logits": values[c].astype(np.float32), "binary_mask": regions[c]} for c in probabilities}}


def process(folder, table, item):
    """(record, lead), output -> (record, lead), beats, agreement with the original output of ALADIN"""
    (name, lead), o = item
    try:
        ecg = wfdb.rdrecord(os.path.join(folder, name)).p_signal[:, lead]
        if "scale" not in o:
            ecg = ecg*1000 #mV to uV, as in cache_aladin_batches.py
        if any(np.isnan(p).any() for p in o["probabilities"].values()): #flat ECG, ALADIN has no output
            d, flat = {"fs": o["fs"], "qrs": [], "p": []}, True
        else:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                d, flat = rebuild(ecg, o["fs"], o["probabilities"], o["masks"]), False
        r = [q["r"] for q in d["qrs"]]
        same = lambda a, b: sorted((x["name"], int(x["onset"]), int(x["offset"])) for x in a) == sorted((x["name"], int(x["onset"]), int(x["offset"])) for x in b)
        check = {"flat": flat, "beats": len(o["r"]), "found": len(set(r) & set(o["r"])), "extra": len(set(r) - set(o["r"])), "same_abnormal": flat or [q["abnormal"] for q in d["qrs"]] == list(o["abnormal"]),
                 "same_diagnosis": flat or same(d["diagnosis"], o["diagnosis"])}
        return (name, lead), to_200hz(d, o["probabilities"], o["masks"], o["r"], o["abnormal"], table), check
    except Exception:
        return (name, lead), {"error": traceback.format_exc()}, None


def load_outputs(dataset):
    if dataset == "stanford":
        with open("./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl", "rb") as f:
            cache = pickle.load(f)
        return {(r, 0): {"scale": "original", "fs": d["fs"], "diagnosis": d["diagnosis"], "r": [q["r"] for q in d["qrs"]], "abnormal": [q["abnormal"] for q in d["qrs"]],
                         "probabilities": {k: v["logits"].astype(np.float16) for k, v in d["delineations"].items()},
                         "masks": {k: v["binary_mask"] for k, v in d["delineations"].items()}} for r, d in cache.items()}
    outputs = {}
    for path in sorted(glob.glob(f"./new_weights/{dataset}/aladin/batch_*.pkl")):
        with open(path, "rb") as f:
            for k, o in pickle.load(f).items():
                outputs[k] = {**o, "masks": {c: np.unpackbits(m, count=o["length"]).astype(bool) for c, m in o["masks"].items()}}
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Beats and P waves of ALADIN from its saved network output")
    parser.add_argument("--dataset", choices=list(FOLDERS), required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="only the first recordings")
    args = parser.parse_args()
    folder, = glob.glob(FOLDERS[args.dataset])
    items = list(load_outputs(args.dataset).items())[:args.limit]
    beats, checks = {}, []
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        for i, (key, value, check) in enumerate(pool.map(partial(process, folder, rounding_table()), items, chunksize=8), 1):
            beats[key] = value
            if check is None:
                print("FAILED", key, value["error"][-400:], flush=True)
            else:
                checks.append(check)
            if i % 500 == 0:
                print(i, "of", len(items), flush=True)
    total = lambda k: sum(c[k] for c in checks)
    print(f"{len(beats)} leads, failed {len(beats) - len(checks)}, flat {total('flat')} | original beats {total('beats')}, found again {total('found')}, extra {total('extra')} | "
          f"same abnormal flags {total('same_abnormal')}, same diagnoses {total('same_diagnosis')}")
    output = f"./new_weights/{'stanford_aladin_cache' if args.dataset == 'stanford' else args.dataset}/aladin_beats{'_test' if args.dataset == 'stanford' or args.limit else ''}.pkl"
    with open(output + ".tmp", "wb") as f:
        pickle.dump(beats, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(output + ".tmp", output)
    print("saved", output)
