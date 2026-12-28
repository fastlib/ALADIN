"""
Train a small transformer on physiologically informed tokens from the output of ALADIN for the Stanford dataset, as a
learned alternative to its logic engine. A window of 10 s is a set of tokens of four types:

- beat:     R-peak, QRS, RR, PR and QT interval, P and T duration, ST segment, abnormal QRS, P wave present, inverted,
            biphasic, more than one P wave, strength of the QRS relative to the P wave and to the noise, and whether the
            P wave has the same shape (cluster) as the previous P wave
- dangling: P wave without a beat, or more than 0.5 s before the QRS: peak, duration, inverted, biphasic, same shape as the
            previous P wave, average and maximum P logit, time since the previous and to the next R-peak
- noise and AF regions: onset, duration, average and maximum logit

Times and intervals are transformed with sign(x)*log(1 + |x|/scale). Every feature that can be missing has a flag. The
R-peak, P-peak or onset is also the position of the token (sinusoidal). The answers of the logic engine (diagnosis,
junctional, isearly, predicted peak, uncertain, hr, hrv) and the waveforms are not used. Everything outside the window
counts as missing, but ALADIN itself analysed the complete 30 s.

Split, labels, sampling, shift augmentation and selection are those of logit_transformer_stanford.py.
With --crops 10 20 30, every training batch consists of random crops of 10, 20 or 30 s (one length per batch) from the
complete recordings. With --search N, N random combinations of the values in SEARCH (the first is the default) are trained
on the inner training patients with 2 seeds, the best 8 get 3 more seeds, and the highest mean AP over 5 seeds on windows
of 10 s of the inner validation patients wins. The learning rate is then fixed (--lr). The held out patients are only used
for the final networks.

Run from the root of the repository: python benchmark/beat_transformer_stanford.py --crops 10 20 30 --search 40
"""
import argparse
import json
import math
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import torch
from torch import nn
from batchgenerators.utilities.file_and_folder_operations import isfile, join, maybe_mkdir_p

from auroc_stanford import auroc
from logit_transformer_stanford import (BATCH_SIZE, LEARNING_RATES, WARMUP, WEIGHT_DECAY, compare, decide, f1_scores, logic_engine, mean_ap,
                                        other_models, recording_labels, window_labels)
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW, load_stanford, stratified_choice

MAX_PR = 0.5
DEFAULT = {"dropout": 0.2, "token_dropout": 0.0, "noise": 0.05, "epochs": 60, "sampling": 0.5}
#sampling: weight of a recording is 1/(number of examples of its rarest class)**sampling
SEARCH = {"dropout": [0.1, 0.2, 0.3, 0.4], "token_dropout": [0.0, 0.05, 0.1, 0.2], "noise": [0.0, 0.05, 0.1, 0.2], "epochs": [30, 60, 100, 150], "sampling": [0.0, 0.5, 1.0]}
FEATURES = {
    "beat": ["r", "qrs", "rr", "pr", "qt", "p_duration", "t_duration", "st", "abnormal", "p_present", "p_inverted", "p_biphasic", "double_p", "qrs_p_ratio", "snr", "p_same_shape"],
    "dangling": ["peak", "duration", "inverted", "biphasic", "same_shape", "mean_logit", "max_logit", "since_r", "to_r"],
    "noise": ["onset", "duration", "mean_logit", "max_logit"],
    "afib": ["onset", "duration", "mean_logit", "max_logit"]}
TYPES = list(FEATURES)


def log_scale(x, scale):
    return math.copysign(math.log1p(abs(x)/scale), x)


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-5, 1 - 1e-5)
    return np.log(p/(1 - p))


def p_peak(p):
    """Largest deviation from the line between the ends of the P wave"""
    ecg = np.asarray(p["ecg"], dtype=float)
    if len(ecg) < 3:
        return (p["onset"] + p["offset"])/2
    return p["onset"] + int(np.argmax(np.abs(ecg - np.linspace(ecg[0], ecg[-1], len(ecg)))))


def prepare(d):
    """The parts of to_dict() that are used, with every P wave either attached to a beat or dangling"""
    assert d["fs"] == FS
    beats, attached = [], set()
    for q in d["qrs"]:
        p = q["p"] if q["p"] and (q["onset"] - q["p"]["onset"])/FS <= MAX_PR else None
        if p:
            attached.add((p["onset"], p["offset"]))
        beats.append({**{k: q[k] for k in ("r", "onset", "offset", "abnormal", "double_p", "pratio", "snr")}, "p": p, "t": q["t"] or None})
    p_logit = logit(d["delineations"]["p"]["logits"])
    dangling = [{**p, "peak": p_peak(p), "logits": p_logit[p["onset"]:max(p["offset"], p["onset"] + 1)]} for p in d["p"] if (p["onset"], p["offset"]) not in attached]
    regions = {}
    for name in ("noise", "afib"):
        edges = np.flatnonzero(np.diff(np.r_[0, d["delineations"][name]["binary_mask"].astype(int), 0]))
        regions[name] = (edges.reshape(-1, 2), logit(d["delineations"][name]["logits"]))
    return {"beats": sorted(beats, key=lambda b: b["r"]), "dangling": dangling, "regions": regions}


def tokens(rec, start, length=WINDOW):
    """List of (type, position in s, features) of the window that begins at sample start. Missing features are None."""
    end, seconds = start + length, lambda n: n/FS
    interval, moment = lambda n: log_scale(seconds(n), 0.1), lambda n: log_scale(seconds(n - start), 1)
    beats = [b for b in rec["beats"] if start <= b["r"] < end]
    dangling = [p for p in rec["dangling"] if start <= p["peak"] < end]
    p_of = lambda b: b["p"] if b["p"] and b["p"]["onset"] >= start else None

    #cluster of the previous P wave in the window, attached or dangling
    waves = sorted([(p["onset"], p["cluster_id"]) for p in dangling] + [(p_of(b)["onset"], p_of(b)["cluster_id"]) for b in beats if p_of(b)])
    same = {onset: None if i == 0 or min(cluster, waves[i-1][1]) < 0 else float(cluster == waves[i-1][1]) for i, (onset, cluster) in enumerate(waves)}

    out = []
    for i, b in enumerate(beats):
        p, t = p_of(b), b["t"] if b["t"] and b["t"]["offset"] <= end else None
        out.append(("beat", seconds(b["r"] - start), [
            moment(b["r"]), interval(b["offset"] - b["onset"]), interval(b["r"] - beats[i-1]["r"]) if i else None,
            interval(b["onset"] - p["onset"]) if p else None, interval(t["offset"] - b["onset"]) if t else None,
            interval(p["offset"] - p["onset"]) if p else None, interval(t["offset"] - t["onset"]) if t else None,
            interval(t["onset"] - b["offset"]) if t else None, float(b["abnormal"]), float(p is not None), float(p["inverted"]) if p else None,
            float(p["biphasic"]) if p else None, float(b["double_p"]), math.log1p(min(max(0, b["pratio"]), 1000)) if p else None, max(-20, b["snr"]), #infinite if the P wave or QRS is flat
            same[p["onset"]] if p else None]))
    r = np.array([b["r"] for b in beats])
    for p in dangling:
        before, after = r[r <= p["peak"]], r[r > p["peak"]]
        out.append(("dangling", seconds(p["peak"] - start), [
            moment(p["peak"]), interval(p["offset"] - p["onset"]), float(p["inverted"]), float(p["biphasic"]), same[p["onset"]],
            p["logits"].mean(), p["logits"].max(), interval(p["peak"] - before[-1]) if len(before) else None, interval(after[0] - p["peak"]) if len(after) else None]))
    for name, (edges, values) in rec["regions"].items():
        for a, b in edges:
            a, b = max(a, start), min(b, end)
            if a < b:
                out.append((name, seconds(a - start), [moment(a), interval(b - a), values[a:b].mean(), values[a:b].max()]))
    return out


def statistics(windows):
    """Mean and standard deviation of the features that are not missing"""
    stats = {}
    for name, features in FEATURES.items():
        rows = np.array([[np.nan if v is None else v for v in f] for w in windows for t, _, f in w if t == name], dtype=np.float64).reshape(-1, len(features))
        filled = [c[np.isfinite(c)] for c in rows.T]
        stats[name] = (np.array([c.mean() if len(c) else 0 for c in filled]), np.array([c.std() if len(c) and c.std() > 1e-6 else 1 for c in filled]))
    return stats


def collate(windows, stats):
    """Types (-1 is padding), positions and [features, flags of the missing features], filled up to the largest type"""
    size, n = max(map(len, FEATURES.values())), max(1, max(map(len, windows)))
    types, position, x = np.full((len(windows), n), -1), np.zeros((len(windows), n), np.float32), np.zeros((len(windows), n, 2*size), np.float32)
    for i, window in enumerate(windows):
        for j, (name, time, features) in enumerate(window):
            values = np.array([np.nan if v is None else v for v in features], dtype=np.float64)
            missing = np.isnan(values)
            types[i, j], position[i, j] = TYPES.index(name), time
            x[i, j, :len(values)] = np.where(missing, 0, np.clip((values - stats[name][0])/stats[name][1], -5, 5))
            x[i, j, size:size+len(values)] = missing
    return torch.from_numpy(types), torch.from_numpy(position), torch.from_numpy(x)


class BeatTransformer(nn.Module):
    def __init__(self, dim=64, layers=2, heads=4, dropout=0.2, max_period=20, ff=2):
        super().__init__()
        self.sizes, self.size = [len(f) for f in FEATURES.values()], max(map(len, FEATURES.values()))
        #own encoder per token type, which also learns what the type means
        self.encoders = nn.ModuleList([nn.Sequential(nn.Linear(2*n, dim), nn.GELU(), nn.Linear(dim, dim)) for n in self.sizes])
        self.type_embedding = nn.Embedding(len(TYPES), dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("frequencies", 2*math.pi/torch.logspace(math.log10(0.2), math.log10(max_period), dim//2)) #periods from 0.2 s
        layer = nn.TransformerEncoderLayer(dim, heads, ff*dim, dropout, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, len(CLASSES)))

    def forward(self, types, position, x):
        angle = position[..., None]*self.frequencies
        tokens = self.type_embedding(types.clamp(min=0)) + torch.cat([angle.sin(), angle.cos()], -1)
        for k, (n, encoder) in enumerate(zip(self.sizes, self.encoders)):
            tokens = tokens + encoder(torch.cat([x[..., :n], x[..., self.size:self.size+n]], -1))*(types == k)[..., None]
        padding = torch.cat([types.new_zeros(len(x), 1, dtype=torch.bool), types < 0], 1)
        return self.head(self.transformer(torch.cat([self.cls.expand(len(x), -1, -1), tokens], 1), src_key_padding_mask=padding)[:, 0])


def train(recs, masks, lr, seed, params=DEFAULT, crops=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    steps = params["epochs"]*math.ceil(3*len(recs)/BATCH_SIZE) #also with crops
    labels = window_labels(masks) if crops is None else recording_labels(masks)
    p = 1/np.where(labels, labels.sum(0), np.inf).min(1)**params["sampling"]
    p /= p.sum()
    stats = statistics([tokens(r, start, n*FS) for r in recs for n in crops or [10] for start in range(0, 3*WINDOW - n*FS + 1, WINDOW)])
    net = BeatTransformer(dropout=params["dropout"], max_period=60 if crops else 20, **params.get("network", {}))
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=params.get("weight_decay", WEIGHT_DECAY))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1)/(WARMUP*steps), 0.5*(1 + math.cos(math.pi*max(0, s/steps - WARMUP)/(1 - WARMUP)))))
    net.train()
    for step in range(steps):
        windows, ys, length = [], [], int(rng.choice(crops))*FS if crops else WINDOW
        for i in rng.choice(len(labels), BATCH_SIZE, p=p):
            if crops:
                record, start = i, int(rng.integers(0, 3*WINDOW - length + 1))
            else:
                #shift by at most 1 s within the ECG, the tokens and labels are those of the shifted window
                record, start = i//3, int(np.clip(i%3*WINDOW + rng.integers(-FS, FS + 1), 0, 2*WINDOW))
            window = tokens(recs[record], start, length)
            if params["token_dropout"]:
                window = [w for w in window if w[0] != "beat" or rng.random() >= params["token_dropout"]]
            windows.append(window)
            ys.append(masks[record][:, start:start+length].sum(-1) >= MIN_OVERLAP)
        types, position, x = collate(windows, stats)
        size = x.shape[-1]//2
        x[..., :size] += params["noise"]*torch.randn_like(x[..., :size])*(types >= 0)[..., None]*(1 - x[..., size:])
        loss = nn.functional.binary_cross_entropy_with_logits(net(types, position, x), torch.from_numpy(np.array(ys, dtype=np.float32)))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        schedule.step()
    assert math.isfinite(loss.item())
    return net.eval(), stats


def predict(model, recs, complete=False):
    """Logits of the windows of 10 s, or of the complete recordings"""
    net, stats = model
    with torch.no_grad():
        return net(*collate([tokens(r, 0, 3*WINDOW) for r in recs] if complete else [tokens(r, k*WINDOW) for r in recs for k in range(3)], stats)).double().numpy()


def start_worker(*data):
    global DATA
    DATA = data
    torch.set_num_threads(1)


def evaluate(params, lr, seed):
    """AP and F1 on the inner validation patients"""
    train_recs, train_masks, val_recs, val_masks, crops = DATA
    logits, true = predict(train(train_recs, train_masks, lr, seed, params, crops), val_recs), window_labels(val_masks)
    return float(mean_ap(logits, true)), float(np.nanmean(f1_scores(decide(logits), true)))


def search(data, lr, n, workers, log, n_best=8):
    """The best parameters and the scores of all combinations"""
    rng, combinations = np.random.default_rng(0), [DEFAULT]
    while len(combinations) < n:
        c = {k: v[rng.integers(len(v))] for k, v in SEARCH.items()}
        if c not in combinations:
            combinations.append(c)
    scores = [{} for _ in combinations]
    ap = lambda i: np.mean([s[0] for s in scores[i].values()])
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), start_worker, data) as pool:
        for stage, seeds in enumerate(([0, 1], [2, 3, 4])):
            chosen = range(len(combinations)) if stage == 0 else sorted(range(len(combinations)), key=ap, reverse=True)[:n_best]
            jobs = {pool.submit(evaluate, combinations[i], lr, seed): (i, seed) for i in chosen for seed in seeds}
            for done, job in enumerate(as_completed(jobs), 1):
                i, seed = jobs[job]
                scores[i][seed] = job.result()
                log(f"search {stage + 1}/2, {done}/{len(jobs)}: combination {i} seed {seed}: AP {scores[i][seed][0]*100:.1f}% F1 {scores[i][seed][1]*100:.1f}% {combinations[i]}")
    #only combinations with all seeds can win
    best = max(chosen, key=ap)
    for i in sorted(chosen, key=ap, reverse=True):
        log(f"combination {i}: mean AP {ap(i)*100:.1f}% over {len(scores[i])} seeds {combinations[i]}")
    log(f"default: mean AP {ap(0)*100:.1f}% over {len(scores[0])} seeds")
    return combinations[best], [{"params": c, "scores": {str(k): v for k, v in sorted(s.items())}} for c, s in zip(combinations, scores)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transformer on beat tokens of ALADIN, Stanford dataset")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--cache", default="./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl")
    parser.add_argument("--results-folder", default="./new_weights/stanford", help="with split.json and the results of the other models")
    parser.add_argument("--output-folder", help="default: beat_transformer, with _crops and _search if used, in new_weights/stanford")
    parser.add_argument("--crops", type=int, nargs="+", choices=[10, 20, 30], help="lengths (s) of the random crops for the training")
    parser.add_argument("--search", type=int, help="number of combinations of hyperparameters, instead of the selection of the learning rate")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate with --search")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--selection-seeds", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.output_folder = args.output_folder or "./new_weights/stanford/beat_transformer" + ("_crops" if args.crops else "") + ("_search" if args.search else "")
    torch.set_num_threads(args.threads)
    maybe_mkdir_p(args.output_folder)

    def log(message):
        line = f"{datetime.now():%H:%M:%S} {message}"
        print(line, flush=True)
        with open(join(args.output_folder, "training.log"), "a") as f:
            f.write(line + "\n")

    records, _, masks = load_stanford(args.folder)
    with open(args.cache, "rb") as f:
        cache = pickle.load(f)
    recs = [prepare(cache[r]) for r in records]
    take = lambda idx: [recs[i] for i in idx]
    with open(join(args.results_folder, "split.json")) as f:
        split = {k: np.array([records.index(r) for r in v]) for k, v in json.load(f).items()}
    train_idx, held_out = split["train"], split["held_out"]
    assert len(train_idx) == 230 and len(held_out) == 98 and not set(train_idx) & set(held_out)
    inner = stratified_choice(window_labels(masks[train_idx]).reshape(-1, 3, len(CLASSES)), round(0.7*len(train_idx)), np.random.default_rng(1))
    inner_train, inner_val = train_idx[inner], np.delete(train_idx, inner)
    log(f"=== {sum(p.numel() for p in BeatTransformer().parameters())} parameters, {len(train_idx)} training patients (selection: {len(inner_train)} + {len(inner_val)}), {len(held_out)} held out")

    selection, val_true, params = {}, window_labels(masks[inner_val]), {**DEFAULT, "epochs": args.epochs}
    if args.search:
        lr = args.lr
        params, selection = search((take(inner_train), masks[inner_train], take(inner_val), masks[inner_val], args.crops), lr, args.search, args.workers, log)
    else:
        for lr in LEARNING_RATES:
            runs = [predict(train(take(inner_train), masks[inner_train], lr, seed, params, args.crops), take(inner_val)) for seed in range(args.selection_seeds)]
            selection[str(lr)] = {"ap": [float(mean_ap(l, val_true)) for l in runs], "f1": [float(np.nanmean(f1_scores(decide(l), val_true))) for l in runs]}
            log(f"selection lr {lr}: mean AP {np.mean(selection[str(lr)]['ap'])*100:.1f}% {np.round(np.array(selection[str(lr)]['ap'])*100, 1)}, mean F1 {np.mean(selection[str(lr)]['f1'])*100:.1f}%")
        lr = float(max(selection, key=lambda k: np.mean(selection[k]["ap"])))
    log(f"selected: lr {lr}, {params}")
    with open(join(args.output_folder, "selection.json"), "w") as f:
        json.dump({"lr": lr, "params": params, "selection": selection}, f, indent=1)

    #the first seed is the main result, the others show how much the result depends on chance
    true, true30, outputs, complete = window_labels(masks[held_out]), recording_labels(masks[held_out]), [], []
    for seed in range(args.seeds):
        net, stats = train(take(train_idx), masks[train_idx], lr, seed, params, args.crops)
        torch.save({"network_weights": net.state_dict(), "statistics": {k: [torch.from_numpy(a) for a in v] for k, v in stats.items()}, "lr": lr, "params": params, "crops": args.crops, "seed": seed,
                    "features": FEATURES, "classes": CLASSES}, join(args.output_folder, f"beat_transformer_seed{seed}.pth"))
        outputs.append(predict((net, stats), take(held_out)))
        complete.append(predict((net, stats), take(held_out), complete=True))
        log(f"seed {seed}: held out mean F1 {np.nanmean(f1_scores(decide(outputs[-1]), true))*100:.1f}%, mean AP {mean_ap(outputs[-1], true)*100:.1f}%, mean AUROC {auroc(outputs[-1], true).mean():.3f}" +
            (f" | 30 s: mean F1 {np.nanmean(f1_scores(decide(complete[-1]), true30))*100:.1f}%, mean AP {mean_ap(complete[-1], true30)*100:.1f}%" if args.crops else ""))

    names = [records[i] for i in held_out]
    models = {"Beat transformer": (decide(outputs[0]), outputs[0])}
    earlier = {"Logit transformer": "logit_transformer", "Logit crops": "logit_transformer_crops"}
    if args.crops or args.search:
        earlier["Beat, first version"] = "beat_transformer"
    long = {}
    for name, folder in earlier.items():
        if isfile(join(args.results_folder, folder, "results.json")):
            with open(join(args.results_folder, folder, "results.json")) as f:
                saved = json.load(f)
            assert saved["records"] == names and saved["classes"] == CLASSES
            first = np.array(saved["logits_per_seed"][0])
            models[name] = (decide(first), first)
            if "logits_30s_per_seed" in saved:
                first = np.array(saved["logits_30s_per_seed"][0])
                long[name] = (decide(first), first)
    models.update({"ALADIN logic": (logic_engine(args.cache, names), None), **other_models(args.results_folder, names, true)})
    results = {"lr": lr, "params": params, "crops": args.crops, "selection": selection, "classes": CLASSES, "records": names, "labels": true.astype(int).tolist(), "features": FEATURES,
               "logits_per_seed": [o.tolist() for o in outputs], "f1_per_seed": [float(np.nanmean(f1_scores(decide(o), true))) for o in outputs], "models": compare(models, true)}
    if args.crops:
        #other networks: a rhythm of the recording is a rhythm of one of its windows of 10 s
        highest = lambda s: s.reshape(-1, 3, len(CLASSES)).max(1)
        print("\nComplete recordings of 30 s, networks without training on 30 s with the maximum of their 3 windows")
        long = {"Beat transformer": (decide(complete[0]), complete[0]), "ALADIN logic": (logic_engine(args.cache, names, complete=True), None), **long,
                **{m: (highest(p), highest(s)) for m, (p, s) in models.items() if m not in ("Beat transformer", "ALADIN logic", *long)}}
        results.update({"labels_30s": true30.astype(int).tolist(), "logits_30s_per_seed": [o.tolist() for o in complete], "models_30s": compare(long, true30, per_patient=1)})
    with open(join(args.output_folder, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
