"""
AUROC per class of the models of train_stanford.py and finetune_stanford.py on the held out patients of the 70-30 split,
per window of 10 s, with 95% confidence intervals by resampling patients.

The outputs are calculated again from the saved networks: the probabilities in the results files are rounded, which would
give ties. Run from the root of the repository: python benchmark/auroc_stanford.py
"""
import argparse
import json

import numpy as np
import torch
from scipy.stats import rankdata
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from finetune_stanford import JEPA, STMEM, ECGFM, ECGFounder, get_labels, predict
from model import HannunNet
from train_stanford import CLASSES, StanfordWindows, load_stanford
from train_vit_stanford import ViTTiny

#network, name of its files, subfolder of the results folder
MODELS = {"ResNet": (None, "results_70-30.json", ""), "ECG-JEPA": (JEPA, "jepa", ""), "ECGFounder": (ECGFounder, "ecgfounder", "ecgfounder_lr6e-4"),
          "ECG-FM": (ECGFM, "ecgfm", ""), "ST-MEM": (STMEM, "stmem", ""), "ViT-Tiny": (ViTTiny, "vit", "")}


def auroc(scores, true):
    """AUROC per class, NaN if a class does not occur. scores, true: [windows, classes]"""
    ranks = rankdata(scores, axis=0)
    positives, negatives = true.sum(0), (~true).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((ranks*true).sum(0) - positives*(positives + 1)/2)/(positives*negatives)


def load_finetuned(network, key, results_folder, pretrained, device):
    checkpoint = torch.load(join(results_folder, f"{key}_finetuned.pth"), map_location="cpu", weights_only=True)
    net = network(pretrained, **{k: v for k, v in checkpoint["config"].items() if k != "lr"}).to(device)
    net.load_state_dict(checkpoint["network_weights"])
    return net


def final_logits(network, key, results_folder, pretrained, records, ecgs, masks, held_out, device):
    """Outputs of a saved final network for the held out patients, checked against the results of its final test."""
    if network is None:
        net = HannunNet(len(CLASSES), 1, 1).to(device).eval()
        net.load_state_dict(torch.load(join(results_folder, "HannunNet_checkpoint_final.pth"), map_location="cpu", weights_only=False)["network_weights"])
        xs = StanfordWindows(ecgs[held_out], masks[held_out]).xs
        with torch.no_grad():
            logits = torch.cat([net(torch.from_numpy(xs[i:i+64]).to(device)).cpu() for i in range(0, len(xs), 64)]).double()
    else:
        net = load_finetuned(network, key, results_folder, pretrained, device)
        logits = predict(net, network.preprocess(ecgs[held_out]), device)
    with open(join(results_folder, key if network is None else f"results_70-30_{key}.json")) as f:
        saved = json.load(f)
    assert saved["records"] == [records[i] for i in held_out] and np.array_equal(np.array(saved["labels"]) > 0, get_labels(masks[held_out]))
    difference = np.abs(torch.sigmoid(logits).numpy() - np.array(saved["probabilities"])).max()
    assert difference < 1e-3, f"other output than during the final test ({difference})"
    return logits.numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AUROC on the held out Stanford patients")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--pretrained", default="./new_weights/pretrained")
    parser.add_argument("--results-folder", default="./new_weights/stanford")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    records, ecgs, masks = load_stanford(args.folder)
    with open(join(args.results_folder, "split.json")) as f:
        held_out = np.array([records.index(r) for r in json.load(f)["held_out"]])
    true = get_labels(masks[held_out])

    outputs = {}
    for name, (network, key, subfolder) in MODELS.items():
        folder = join(args.results_folder, subfolder)
        results = join(folder, key if network is None else f"results_70-30_{key}.json")
        if not isfile(results):
            print(name, "is not finished, skipped")
            continue
        outputs[name] = final_logits(network, key, folder, args.pretrained, records, ecgs, masks, held_out, device)

    n = len(held_out)
    rng = np.random.default_rng(0)
    samples = [(rng.integers(0, n, n)[:, None]*3 + np.arange(3)).ravel() for _ in range(2000)]
    scores = {name: auroc(x, true) for name, x in outputs.items()}
    boot = {name: np.array([auroc(x[i], true[i]) for i in samples]) for name, x in outputs.items()}
    mean_boot = {name: np.nanmean(b, 1) for name, b in boot.items()}

    print(f"{'':14s}" + "".join(f"{name:>22s}" for name in outputs))
    for c, label in enumerate(CLASSES):
        print(f"{label:14s}" + "".join(f"{scores[m][c]:10.3f} [{np.nanpercentile(boot[m][:, c], 2.5):.2f}-{np.nanpercentile(boot[m][:, c], 97.5):.2f}]" for m in outputs))
    print(f"{'Mean':14s}" + "".join(f"{scores[m].mean():10.3f} [{np.percentile(mean_boot[m], 2.5):.2f}-{np.percentile(mean_boot[m], 97.5):.2f}]" for m in outputs))
    print("\nDifference in mean AUROC on the same patients")
    names = list(outputs)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            low, high = np.percentile(mean_boot[b] - mean_boot[a], [2.5, 97.5])
            print(f"{b} - {a}: {scores[b].mean() - scores[a].mean():+.3f} [{low:+.3f} to {high:+.3f}]")

    with open(join(args.results_folder, "auroc_70-30.json"), "w") as f:
        json.dump({"classes": CLASSES, **{m: {"auroc": scores[m].tolist(), "ci": np.nanpercentile(boot[m], [2.5, 97.5], axis=0).tolist(),
                                             "mean": float(scores[m].mean()), "mean_ci": np.percentile(mean_boot[m], [2.5, 97.5]).tolist()} for m in outputs}}, f, indent=1)
