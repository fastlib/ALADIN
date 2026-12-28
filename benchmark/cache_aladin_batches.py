"""
Run ALADIN on the Noise Holter Database (every lead separately) or on the AliveCor recordings of alivecor.py, and save
the diagnoses and the outputs of the network.

The steps are those of cache_aladin_stanford.py (1-lead model with all 5 folds, sliding window and full context), but in
batches and, on a Mac, on the GPU. The lead is given to ALADIN as lead II; its real position is unknown. Every batch is
written to its own file, so that an interrupted run continues where it stopped.

Run from the root of the repository: python benchmark/cache_aladin_batches.py --dataset alivecor (or noise_holter)
"""
import argparse
import glob
import json
import os
import pickle
import time
import traceback

import numpy as np
import wfdb

from cache_aladin_stanford import ALADIN_WEIGHTS


def make_batches(paths, seconds):
    """Batches of (record, lead index) of similar length. A lead counts for at least 30 s, the context of the network."""
    leads = []
    for path in paths:
        header = wfdb.rdheader(path)
        leads += [(header.sig_len/header.fs, os.path.basename(path), k) for k in range(header.n_sig)]
    batches, total = [[]], 0
    for length, name, k in sorted(leads):
        cost = 30*np.ceil(length/27)
        if batches[-1] and total + cost > seconds:
            batches.append([])
            total = 0
        batches[-1].append((name, k))
        total += cost
    return batches


def compact(record):
    d = record.to_dict()
    return {"fs": d["fs"], "length": d["ecg"].shape[1], "diagnosis": d["diagnosis"], "subdiagnosis": d["subdiagnosis"],
            "r": [q["r"] for q in d["qrs"]], "abnormal": [q["abnormal"] for q in d["qrs"]],
            "probabilities": {k: v["logits"].astype(np.float16) for k, v in d["delineations"].items()},
            "masks": {k: np.packbits(v["binary_mask"]) for k, v in d["delineations"].items()}}


def load_aladin(device, threads=4):
    from huggingface_hub import snapshot_download
    files = [f"1_lead_model/{f}" for f in ("dataset.json", "plans.json", "fold_*/checkpoint_best.pth")]
    os.environ["aladin_models"] = snapshot_download("fastlib/ALADIN", revision=ALADIN_WEIGHTS, allow_patterns=files) #read when aladin is imported
    import torch
    torch.set_num_threads(threads)
    from aladin import ALADIN
    from aladin.backend.segmenter import UNetSegmenter
    if device != "auto": #ALADIN itself only chooses between cuda and cpu
        UNetSegmenter._select_device = lambda self: torch.device(device)
    return ALADIN(modelpaths="auto")


def analyse(aladin, signals, fs, names):
    """signals: list of 1D arrays in uV, like the values of the Stanford dataset"""
    from aladin.core import Record
    from aladin.logicengine.logic import LogicEngine
    records = [Record({"II": x}, fs, "bench", n) for x, n in zip(signals, names)]
    aladin.segmenter.batch(records)
    aladin.reflection.batch(records)
    for record in records:
        LogicEngine(debug=False).diagnose(record)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cache the output of ALADIN in batches")
    parser.add_argument("--dataset", choices=["noise_holter", "alivecor"], required=True)
    parser.add_argument("--device", default="auto", help="mps, cpu, cuda, or auto: cuda or cpu; the results are from mps")
    parser.add_argument("--batch-seconds", type=int, default=1920)
    args = parser.parse_args()
    output_folder = f"./new_weights/{args.dataset}/aladin"
    os.makedirs(output_folder, exist_ok=True)

    if args.dataset == "alivecor":
        with open("./new_weights/alivecor/sample.json") as f:
            paths = [os.path.join("./data/CINC/training2017", r) for r in json.load(f)]
    else:
        paths = [p[:-4] for p in sorted(glob.glob("./data/noise-holter-database-a*/segments/*.hea"))]
    folder = os.path.dirname(paths[0])
    batches = make_batches(paths, args.batch_seconds)
    path = lambda i: os.path.join(output_folder, f"batch_{args.batch_seconds}_{i:04d}.pkl")
    todo = [i for i in range(len(batches)) if not os.path.exists(path(i))]
    print(len(todo), "of", len(batches), "batches to do", flush=True)
    aladin = load_aladin(args.device) if todo else None

    def run(leads):
        recordings = [wfdb.rdrecord(os.path.join(folder, n)) for n, _ in leads]
        fs, = {r.fs for r in recordings}
        records = analyse(aladin, [r.p_signal[:, k]*1000 for r, (_, k) in zip(recordings, leads)], fs, [f"{n}_{k}" for n, k in leads])
        return {lead: compact(r) for lead, r in zip(leads, records)}

    for done, i in enumerate(todo):
        start = time.time()
        try:
            output = run(batches[i])
        except Exception: #find the lead that fails, the others are kept
            print(f"batch {i} failed, leads one by one\n{traceback.format_exc()}", flush=True)
            output = {}
            for lead in batches[i]:
                try:
                    output.update(run([lead]))
                except Exception:
                    output[lead] = {"error": traceback.format_exc()}
                    print("FAILED", lead, flush=True)
        with open(path(i) + ".tmp", "wb") as f:
            pickle.dump(output, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path(i) + ".tmp", path(i))
        print(f"\nDONE {done+1}/{len(todo)} batch {i} {len(batches[i])} leads {time.time() - start:.1f} s", flush=True)
