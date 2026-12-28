"""
Run ALADIN on the Stanford recordings and cache the complete output of Record.to_dict(), e.g. for ablation studies.

The steps and settings are those of ALADINModel in benchmark_diagnosis.py (--method ALADIN --dataset STANFORD): lead II
in mV at 200 Hz, the 1-lead model with all 5 folds, sliding window and full context. Every recording is written to its
own file first, so that an interrupted run continues where it stopped. The merged cache is a dict {record: to_dict()}.

Run from the root of the repository: python benchmark/cache_aladin_stanford.py
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import pickle
import platform
import subprocess
import time
import traceback

import numpy as np
import wfdb

ALADIN_WEIGHTS = "c0c4fc6104a57bacf18290bcf9865f276b25a09c" #version of fastlib/ALADIN that all results are based on


def git(folder, *args):
    try:
        return subprocess.run(["git", "-C", folder, *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def write_pickle(obj, path):
    #never leave a half-written file behind
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)


def analyse(aladin, name, folder):
    from aladin.core import Record
    from aladin.logicengine.logic import LogicEngine

    rec = wfdb.rdrecord(os.path.join(folder, name))
    record = Record({"II": rec.p_signal[:, 0]}, rec.fs, "bench", name)
    aladin.segmenter.batch([record])
    aladin.reflection.batch([record])
    LogicEngine(debug=False).diagnose(record)
    return record.to_dict()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cache the output of ALADIN for the Stanford recordings")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--output-folder", default="./new_weights/stanford_aladin_cache")
    parser.add_argument("--model-folder", help="local folder with 1_lead_model; default: the version ALADIN_WEIGHTS from Hugging Face")
    parser.add_argument("--threads", type=int, default=4, help="number of CPU threads")
    parser.add_argument("--records", nargs="+", help="only these recordings (no merged cache is written)")
    parser.add_argument("--shard", default="0/1", help="i/n: process every n-th recording, starting at i; merge afterwards with the default")
    args = parser.parse_args()

    if args.model_folder is None:
        from huggingface_hub import snapshot_download
        args.model_folder = snapshot_download("fastlib/ALADIN", revision=ALADIN_WEIGHTS, allow_patterns=[f"1_lead_model/{f}" for f in ("dataset.json", "plans.json", "fold_*/checkpoint_best.pth")])
    os.environ["aladin_models"] = args.model_folder #read when aladin is imported
    os.environ["OMP_NUM_THREADS"] = str(args.threads)

    import torch
    torch.set_num_threads(args.threads)
    import aladin as aladin_package
    from aladin import ALADIN

    records = [r.split("/")[-1] for r in np.loadtxt(os.path.join(args.folder, "RECORDS"), dtype=str)]
    assert len(set(records)) == len(records)
    shard, n_shards = map(int, args.shard.split("/"))
    todo = args.records or records[shard::n_shards]
    record_folder = os.path.join(args.output_folder, "records")
    os.makedirs(record_folder, exist_ok=True)
    path = lambda name: os.path.join(record_folder, name + ".pkl")
    todo = [r for r in todo if not os.path.exists(path(r))]
    print(len(todo), "recordings to do")

    aladin = ALADIN(modelpaths="auto") if len(todo) > 0 else None
    for i, name in enumerate(todo):
        start = time.time()
        error_file = os.path.join(record_folder, name + ".error.txt")
        try:
            write_pickle(analyse(aladin, name, args.folder), path(name))
            if os.path.exists(error_file):
                os.remove(error_file)
        except Exception:
            with open(error_file, "w") as f:
                f.write(traceback.format_exc())
            print("FAILED", name)
        print(f"DONE {i+1}/{len(todo)} {name} {time.time() - start:.1f} s", flush=True)

    if args.records or n_shards > 1:
        raise SystemExit

    #merge
    cache, failed = {}, {}
    for name in records:
        if os.path.exists(path(name)):
            with open(path(name), "rb") as f:
                cache[name] = pickle.load(f)
        else:
            with open(os.path.join(record_folder, name + ".error.txt")) as f:
                failed[name] = f.read()
    write_pickle(cache, os.path.join(args.output_folder, "aladin_stanford_to_dict.pkl"))

    package_folder = os.path.dirname(aladin_package.__file__)
    checkpoints = sorted(glob.glob(os.path.join(args.model_folder, "1_lead_model", "fold_*", "checkpoint_best.pth")))
    sha256 = {}
    for checkpoint in checkpoints:
        with open(checkpoint, "rb") as f:
            sha256[os.path.basename(os.path.dirname(checkpoint))] = hashlib.file_digest(f, "sha256").hexdigest()
    metadata = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_records": len(cache), "failed": failed,
        "settings": {"modelpaths": "auto -> 1_lead_model", "folds": [0, 1, 2, 3, 4], "usefullcontext": True, "preprocess": True,
                     "input": "lead II, mV, 200 Hz", "device": "cpu", "calls": "segmenter.batch, reflection.batch, LogicEngine.diagnose (as ALADINModel.predict_batch)",
                     "thresholds": dict(zip(["background", "p", "qrs", "t", "noise", "abnormal_qrs"], [0.25, 0.25, 0.5, 0.5, 0.1, 0.5]))},
        "weights": {"source": "fastlib/ALADIN", "snapshot": os.path.basename(os.path.normpath(args.model_folder)), "sha256": sha256},
        "aladin": {"folder": package_folder, "git_commit": git(package_folder, "rev-parse", "HEAD"), "git_uncommitted_changes": git(package_folder, "status", "--short", ".")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }
    with open(os.path.join(args.output_folder, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=1)
    print("Cached", len(cache), "recordings, failed", len(failed))
