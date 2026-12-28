"""
Train a small temporal transformer on the output channels of ALADIN's network for the Stanford dataset, as a learned
alternative to its logic engine: 3 layer 1D CNN embedder, transformer encoder and 13 sigmoid outputs per window of 10 s.

- Input: logits of P, QRS, T, abnormal QRS, noise and AF at 200 Hz, from cache_aladin_stanford.py. The cache contains
  probabilities (average of the folds), which are converted back: log(p/(1 - p)). The ECG itself is not used. ALADIN
  analysed the complete 30 s, so that the logits of a window can depend on the signal outside that window.
- Classes: the 13 of train_stanford.py, like the other models.
- Split, window labels, sampling, shift augmentation and the inner split for the selection of the learning rate are those
  of finetune_stanford.py. The held out patients are only used after the selection.

With --crops 10 20 30, every training batch consists of random crops of 10, 20 or 30 s (the same length for the whole
batch, chosen at random) from the complete recordings, instead of windows of 10 s with a shift of at most 1 s. A crop has
a label if the rhythm covers at least 1 s of it. The learning rate is still selected on windows of 10 s, and the final
network is tested on windows of 10 s and on the complete recordings of 30 s.

Run from the root of the repository: python benchmark/logit_transformer_stanford.py --crops 10 20 30
"""
import argparse
import json
import math
import pickle
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from batchgenerators.utilities.file_and_folder_operations import isfile, join, maybe_mkdir_p

from auroc_stanford import auroc
from train import f1_per_class
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW, load_stanford, stratified_choice

CHANNELS = ["p", "qrs", "t", "abnormal_qrs", "noise", "afib"]
#names of ALADIN's logic engine, as in the class mapper of StanfordData in ALADIN, but with two classes of AV block
ALADIN_NAMES = {"AFIB": "AFIB/AFL", "AFL": "AFIB/AFL", "AVB_TYPE1": "NSR", "AIVR": "IVR"}
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3]
BATCH_SIZE, WEIGHT_DECAY, WARMUP = 32, 0.05, 0.1


class LogitTransformer(nn.Module):
    def __init__(self, n_channels=len(CHANNELS), dim=64, layers=2, heads=4, dropout=0.2, ff=2, n_classes=len(CLASSES)):
        super().__init__()
        blocks, width = [], n_channels
        for out, kernel, stride in ((32, 9, 4), (64, 7, 2), (dim, 5, 2)): #a token per 80 ms
            blocks += [nn.Conv1d(width, out, kernel, stride, kernel//2), nn.BatchNorm1d(out), nn.GELU()]
            width = out
        self.embedder = nn.Sequential(*blocks)
        n_tokens = 3*WINDOW//16 #at most 30 s
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        t, f = torch.arange(n_tokens)[:, None], torch.exp(-math.log(1e4)*torch.arange(0, dim, 2)/dim)
        self.register_buffer("position", torch.stack([torch.sin(t*f), torch.cos(t*f)], -1).reshape(1, n_tokens, dim), persistent=False)
        layer = nn.TransformerEncoderLayer(dim, heads, ff*dim, dropout, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_classes))

    def forward(self, x):
        x = self.embedder(x).transpose(1, 2)
        x = x + self.position[:, :x.shape[1]]
        x = self.transformer(torch.cat([self.cls.expand(len(x), -1, -1), x], 1))
        return self.head(x[:, 0])


def load_logits(path, records):
    with open(path, "rb") as f:
        cache = pickle.load(f)
    p = np.stack([[cache[r]["delineations"][c]["logits"] for c in CHANNELS] for r in records]).astype(np.float64)
    assert p.shape[1:] == (len(CHANNELS), 3*WINDOW) and np.isfinite(p).all()
    p = p.clip(1e-5, 1 - 1e-5)
    return (np.log(p/(1 - p))/5).astype(np.float32) #between -2.3 and 2.3


def recording_labels(masks):
    return masks.sum(-1) >= MIN_OVERLAP


def window_labels(masks):
    return np.stack([masks[..., k*WINDOW:(k+1)*WINDOW].sum(-1) >= MIN_OVERLAP for k in range(3)], 1).reshape(-1, len(CLASSES))


def windows_of(x):
    return x.reshape(len(x), len(CHANNELS), 3, WINDOW).transpose(0, 2, 1, 3).reshape(-1, len(CHANNELS), WINDOW)


def train(x, masks, lr, epochs, seed, device, crops=None, weight_decay=WEIGHT_DECAY, network={}):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    #steps per epoch as for windows of 10 s, also with crops
    steps = epochs*math.ceil(3*len(x)/BATCH_SIZE)
    labels = window_labels(masks) if crops is None else recording_labels(masks)
    p = 1/np.sqrt(np.where(labels, labels.sum(0), np.inf).min(1)) #same sampling as the other models
    p /= p.sum()
    net = LogitTransformer(**network).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1)/(WARMUP*steps), 0.5*(1 + math.cos(math.pi*max(0, s/steps - WARMUP)/(1 - WARMUP)))))
    net.train()
    for step in range(steps):
        xs, ys, length = [], [], WINDOW if crops is None else int(rng.choice(crops))*FS
        for i in rng.choice(len(labels), BATCH_SIZE, p=p):
            if crops is None:
                #shift by at most 1 s within the ECG, the labels follow from the annotation of the shifted window
                record, start = i//3, int(np.clip(i%3*WINDOW + rng.integers(-FS, FS + 1), 0, 2*WINDOW))
            else:
                record, start = i, int(rng.integers(0, 3*WINDOW - length + 1))
            xs.append(x[record][:, start:start+length])
            ys.append(masks[record][:, start:start+length].sum(-1) >= MIN_OVERLAP)
        xs = np.array(xs) + 0.1*rng.standard_normal((BATCH_SIZE, len(CHANNELS), length), dtype=np.float32)
        loss = nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(xs).to(device)), torch.from_numpy(np.array(ys, dtype=np.float32)).to(device))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        schedule.step()
    assert math.isfinite(loss.item())
    return net.eval()


def predict(net, x, device, complete=False):
    """Logits of the windows of 10 s, or of the complete recordings"""
    with torch.no_grad():
        return net(torch.from_numpy(x if complete else windows_of(x)).to(device)).cpu().double().numpy()


def decide(logits):
    """Every class above 0.5, or the most probable class if there is none"""
    pred = logits > 0
    pred[~pred.any(1), logits[~pred.any(1)].argmax(1)] = True
    return pred


def f1_scores(pred, true):
    return f1_per_class((pred & true).sum(0), (pred & ~true).sum(0), (~pred & true).sum(0))


def mean_ap(scores, true):
    return np.mean([average_precision_score(true[:, c], scores[:, c]) for c in range(true.shape[1]) if true[:, c].any()])


def logic_engine(path, records, complete=False):
    """Diagnoses of ALADIN that cover at least 1 s of a window (or of the complete recording), [windows, 13]"""
    with open(path, "rb") as f:
        cache = pickle.load(f)
    masks = np.zeros((len(records), len(CLASSES), 3*WINDOW), dtype=bool)
    for i, r in enumerate(records):
        for d in cache[r]["diagnosis"]:
            name = ALADIN_NAMES.get(d["name"], d["name"])
            if name in CLASSES:
                masks[i, CLASSES.index(name), max(0, int(d["onset"])):int(d["offset"])] = True
    return recording_labels(masks) if complete else window_labels(masks)


def other_models(folder, names, true):
    """Held out {model: (predictions, probabilities)} of train_stanford.py and finetune_stanford.py"""
    models = {}
    for name, file in {"ResNet": "results_70-30.json", "ECG-JEPA": "results_70-30_jepa.json", "ST-MEM": "results_70-30_stmem.json",
                       "ECG-FM": "results_70-30_ecgfm.json", "ECGFounder": "ecgfounder_lr6e-4/results_70-30_ecgfounder.json", "ViT-Tiny": "results_70-30_vit.json"}.items():
        if isfile(join(folder, file)):
            with open(join(folder, file)) as f:
                saved = json.load(f)
            assert saved["records"] == names and np.array_equal(np.array(saved["labels"]) > 0, true)
            models[name] = (np.array(saved["predictions"]) > 0, np.array(saved["probabilities"]))
    return models


def compare(models, true, n_boot=2000, per_patient=3):
    """Print F1 per class and the difference of the first model with the others, with 95% confidence intervals by resampling patients."""
    n, w = len(true)//per_patient, per_patient
    rng = np.random.default_rng(0)
    samples = [(rng.integers(0, n, n)[:, None]*w + np.arange(w)).ravel() for _ in range(n_boot)]
    boot = {m: np.array([f1_scores(p[i], true[i]) for i in samples]) for m, (p, _) in models.items()}
    f1 = {m: f1_scores(p, true) for m, (p, _) in models.items()}
    print(f"F1 per class, {n} patients\n{'':14s} pat " + "".join(f"{m:>19s}" for m in models))
    for c, name in enumerate(CLASSES):
        print(f"{name:14s} {true[:, c].reshape(-1, w).any(1).sum():3d} " + "".join(f"{f1[m][c]*100:9.1f} [{np.nanpercentile(boot[m][:, c], 2.5)*100:3.0f}-{np.nanpercentile(boot[m][:, c], 97.5)*100:3.0f}]" for m in models))
    results, first = {}, next(iter(models))
    for m, (p, s) in models.items():
        mean = np.nanmean(boot[m], 1)
        r = results[m] = {"f1": f1[m].tolist(), "mean_f1": float(np.nanmean(f1[m])), "ci": np.percentile(mean, [2.5, 97.5]).tolist(), "exact": float((p == true).all(1).mean()),
                          "mean_ap": None if s is None else float(mean_ap(s, true)), "mean_auroc": None if s is None else float(auroc(s, true).mean())}
        d = np.nanmean(boot[first], 1) - mean
        print(f"{m:18s} mean F1 {r['mean_f1']*100:.1f} [{r['ci'][0]*100:.1f}-{r['ci'][1]*100:.1f}], all labels correct {r['exact']*100:.1f}%, mean AP {'-' if s is None else round(r['mean_ap']*100, 1)}, "
              f"mean AUROC {'-' if s is None else round(r['mean_auroc'], 3)} | {first} minus this {100*(results[first]['mean_f1'] - r['mean_f1']):+.1f} [{np.percentile(d, 2.5)*100:+.1f} to {np.percentile(d, 97.5)*100:+.1f}]")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Temporal transformer on the logits of ALADIN, Stanford dataset")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--cache", default="./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl")
    parser.add_argument("--results-folder", default="./new_weights/stanford", help="with split.json and the results of the other models")
    parser.add_argument("--output-folder", help="default: logit_transformer, or logit_transformer_crops with --crops, in new_weights/stanford")
    parser.add_argument("--crops", type=int, nargs="+", choices=[10, 20, 30], help="lengths (s) of the random crops for the training")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--selection-seeds", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output_folder = args.output_folder or "./new_weights/stanford/logit_transformer" + ("_crops" if args.crops else "")
    torch.set_num_threads(args.threads)
    maybe_mkdir_p(args.output_folder)

    def log(message):
        line = f"{datetime.now():%H:%M:%S} {message}"
        print(line, flush=True)
        with open(join(args.output_folder, "training.log"), "a") as f:
            f.write(line + "\n")

    records, _, masks = load_stanford(args.folder)
    x = load_logits(args.cache, records)
    with open(join(args.results_folder, "split.json")) as f:
        split = {k: np.array([records.index(r) for r in v]) for k, v in json.load(f).items()}
    train_idx, held_out = split["train"], split["held_out"]
    assert len(train_idx) == 230 and len(held_out) == 98 and not set(train_idx) & set(held_out)
    #same inner split as finetune_stanford.py
    labels13 = np.stack([masks[train_idx][..., k*WINDOW:(k+1)*WINDOW].sum(-1) >= MIN_OVERLAP for k in range(3)], 1)
    inner = stratified_choice(labels13, round(0.7*len(train_idx)), np.random.default_rng(1))
    inner_train, inner_val = train_idx[inner], np.delete(train_idx, inner)
    log(f"=== {sum(p.numel() for p in LogitTransformer().parameters())} parameters, {len(train_idx)} training patients (selection: {len(inner_train)} + {len(inner_val)}), {len(held_out)} held out")

    selection, val_true = {}, window_labels(masks[inner_val])
    for lr in LEARNING_RATES:
        runs = [predict(train(x[inner_train], masks[inner_train], lr, args.epochs, seed, args.device, args.crops), x[inner_val], args.device) for seed in range(args.selection_seeds)]
        selection[lr] = {"ap": [float(mean_ap(l, val_true)) for l in runs], "f1": [float(np.nanmean(f1_scores(decide(l), val_true))) for l in runs]}
        log(f"selection lr {lr}: mean AP {np.mean(selection[lr]['ap'])*100:.1f}% {np.round(np.array(selection[lr]['ap'])*100, 1)}, mean F1 {np.mean(selection[lr]['f1'])*100:.1f}%")
    lr = max(selection, key=lambda k: np.mean(selection[k]["ap"]))
    log(f"selected: lr {lr}")

    #the first seed is the main result, the others show how much the result depends on chance
    true, outputs, complete = window_labels(masks[held_out]), [], []
    true30 = recording_labels(masks[held_out])
    for seed in range(args.seeds):
        net = train(x[train_idx], masks[train_idx], lr, args.epochs, seed, args.device, args.crops)
        torch.save({"network_weights": {k: v.cpu() for k, v in net.state_dict().items()}, "lr": lr, "seed": seed, "channels": CHANNELS, "classes": CLASSES}, join(args.output_folder, f"logit_transformer_seed{seed}.pth"))
        outputs.append(predict(net, x[held_out], args.device))
        complete.append(predict(net, x[held_out], args.device, complete=True))
        log(f"seed {seed}: held out mean F1 {np.nanmean(f1_scores(decide(outputs[-1]), true))*100:.1f}%, mean AP {mean_ap(outputs[-1], true)*100:.1f}%, mean AUROC {auroc(outputs[-1], true).mean():.3f}" +
            (f" | 30 s: mean F1 {np.nanmean(f1_scores(decide(complete[-1]), true30))*100:.1f}%, mean AP {mean_ap(complete[-1], true30)*100:.1f}%" if args.crops else ""))

    names = [records[i] for i in held_out]
    models = {"Logit transformer": (decide(outputs[0]), outputs[0]), "ALADIN logic": (logic_engine(args.cache, names), None), **other_models(args.results_folder, names, true)}
    if args.crops:
        with open(join(args.results_folder, "logit_transformer", "results.json")) as f:
            saved = json.load(f)
        assert saved["records"] == names and saved["classes"] == CLASSES
        models["Without crops"] = (decide(np.array(saved["logits_per_seed"][0])), np.array(saved["logits_per_seed"][0]))
    results = {"lr": lr, "selection": {str(k): v for k, v in selection.items()}, "classes": CLASSES, "records": names, "labels": true.astype(int).tolist(),
               "logits_per_seed": [o.tolist() for o in outputs], "f1_per_seed": [float(np.nanmean(f1_scores(decide(o), true))) for o in outputs], "models": compare(models, true)}
    if args.crops:
        #other networks: a rhythm of the recording is a rhythm of one of its windows of 10 s
        highest = lambda s: s.reshape(-1, 3, len(CLASSES)).max(1)
        print("\nComplete recordings of 30 s, the other networks with the maximum of their 3 windows")
        long = {"Logit transformer": (decide(complete[0]), complete[0]), "ALADIN logic": (logic_engine(args.cache, names, complete=True), None),
                **{m: (highest(p), highest(s)) for m, (p, s) in models.items() if m not in ("Logit transformer", "ALADIN logic")}}
        results.update({"crops": args.crops, "labels_30s": true30.astype(int).tolist(), "logits_30s_per_seed": [o.tolist() for o in complete], "models_30s": compare(long, true30, per_patient=1)})
    with open(join(args.output_folder, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
