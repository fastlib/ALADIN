"""
Score the output of ALADIN on the Noise Holter Database (cache_aladin_batches.py --dataset noise_holter) on the same
segments, windows and labels as the networks in noise_holter.py. The rules were fixed before the results were known:

Noise:   a window of 10 s is noise if NOISE diagnoses cover at least 1 s. A segment is noise if that holds for more than
         half of its windows, counted over both leads. AUROC: mean noise probability over time and leads.
Rhythms: a window has a rhythm if its diagnoses cover at least 1 s, in the lead with the lowest mean noise probability.
         ALADIN gives no score per rhythm, so that the AUROC column only reflects the yes/no answer.
AV block: second and third degree; also reported with first degree, as the database does not give the type.

Run from the root of the repository: python benchmark/noise_holter_aladin.py
"""
import argparse
import glob
import json
import pickle

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import join

from noise_holter import evaluate, load_annotations
from train_stanford import MIN_OVERLAP, WINDOW

NAMES = {"NOISE": ["NOISE"], "AFIB/AFL": ["AFIB", "AFL"], "BIGEMINY": ["BIGEMINY"], "TRIGEMINY": ["TRIGEMINY"], "SVT": ["SVT"], "VT": ["VT"],
         "AV block": ["AVB_TYPE2", "SUDDEN_BRADY", "WENCKEBACH"], "AV block, with first degree": ["AVB_TYPE1", "AVB_TYPE2", "SUDDEN_BRADY", "WENCKEBACH"]}


def windows_with(output, names, n):
    mask = np.zeros(max(output["length"], WINDOW), dtype=bool)
    for d in output["diagnosis"]:
        if d["name"] in names:
            mask[max(0, int(d["onset"])):int(d["offset"])] = True
    return mask[:n*WINDOW].reshape(n, WINDOW).sum(1) >= MIN_OVERLAP


def evaluate_aladin(segments, outputs):
    results, noise, score, chosen = {}, [], [], []
    for s in segments:
        leads = [outputs[s["record"], k] for k in range(s["leads"])]
        level = [float(np.mean(o["probabilities"]["noise"], dtype=np.float64)) for o in leads]
        #ALADIN gives no probabilities and no diagnosis for a completely flat ECG (patient 284, 11 segments of 5 s), so not noise
        level = [0.0 if np.isnan(v) else v for v in level]
        noise.append(np.mean([windows_with(o, NAMES["NOISE"], s["windows"]) for o in leads]) > 0.5)
        score.append(np.mean(level))
        chosen.append(leads[int(np.argmin(level))])
    noise, score = np.array(noise), np.array(score)
    quality, patient = np.array([s["quality"] for s in segments]), np.array([s["patient"] for s in segments])
    long = np.array([s["length"] >= WINDOW for s in segments])
    for title, use in (("Noise, all segments", long | True), ("Noise, >= 10 s", long), ("Noise, < 10 s", ~long),
                       ("Noise, N2 against Clean", quality != "N1"), ("Noise, N2 against N1", quality != "Clean")):
        results[title] = evaluate(title, score[use], noise[use], quality[use] == "N2", patient[use])
    print("called noise:", ", ".join(f"{q} {noise[quality == q].mean()*100:.1f}%" for q in ("Clean", "N1", "N2")))

    index = np.repeat(np.arange(len(segments)), [s["windows"] for s in segments])
    for rhythm in list(NAMES)[1:]:
        pred = np.concatenate([windows_with(o, NAMES[rhythm], s["windows"]) for s, o in zip(segments, chosen)])
        if rhythm.startswith("AV block"):
            true, ignore = np.array([s["avb"] for s in segments])[index], np.zeros(len(index), dtype=bool)
        else:
            true = np.concatenate([s["labels"][rhythm] for s in segments])
            ignore = np.concatenate([s["ignore"][rhythm] for s in segments]) & ~true
        for subset in ("Clean", "N1", "Clean+N1"):
            use = long[index] & ~ignore & np.isin(quality[index], subset.split("+"))
            if true[use].any():
                results[f"{rhythm}, {subset}"] = evaluate(f"{rhythm}, {subset}", pred[use].astype(float), pred[use], true[use], patient[index][use])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score ALADIN on the Noise Holter Database")
    parser.add_argument("--folder", default=glob.glob("./data/noise-holter-database-a*")[0])
    parser.add_argument("--output-folder", default="./new_weights/noise_holter")
    parser.add_argument("--partial", action="store_true", help="only score the segments that are finished")
    args = parser.parse_args()

    outputs = {}
    for path in glob.glob(join(args.output_folder, "aladin", "batch_*.pkl")):
        with open(path, "rb") as f:
            outputs.update(pickle.load(f))
    segments = load_annotations(args.folder)
    failed = [k for k, o in outputs.items() if "error" in o]
    print(len(outputs), "leads, failed:", failed)
    complete = [s for s in segments if all((s["record"], k) in outputs and (s["record"], k) not in failed for k in range(s["leads"]))]
    assert args.partial or len(complete) == len(segments) - len({r for r, _ in failed}), "not finished, see --partial"
    print(f"=== ALADIN: {len(complete)} of {len(segments)} segments")
    results = evaluate_aladin(complete, outputs)
    if not args.partial:
        with open(join(args.output_folder, "results_ALADIN.json"), "w") as f:
            json.dump(results, f, indent=1)
