"""
NALA + MLP: ablation of the logic engine of ALADIN. The 31 measurements of nala_features.py go to a multilayer perceptron with one
hidden layer, as for the feature space plot in the paper, but with 13 sigmoid outputs (more than one rhythm is possible).

Patients, window labels, sampling, shifts of at most 1 s, loss, optimizer, folds and the search are those of
search_transformers_stanford.py: TPE with the median pruner, mean AP in 3-fold cross-validation over the 230 training
patients, at least 60 trials, and then until the best AP has risen by at most 0.5 percentage points in the last 30 trials
(at most 200). The first trial is the network of the paper (256 hidden units, no dropout). The best 5 trials and the first
one are trained with 4 new seeds, the winner is tested on the held out patients with 5 seeds.
Complete recordings of 30 s: maximum over the 3 windows of 10 s, as for the other networks.

The features has_vt, has_bigeminy, has_trigeminy and has_quadrigeminy of the feature space plot are not used: they are
symbolic rules on the sequence of the beats, which belong to the logic engine. --with-rules adds them, for comparison.

Run from the root of the repository: python benchmark/nala_mlp_stanford.py
"""
import argparse
import json
import math
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import optuna
import torch
from torch import nn

from auroc_stanford import auroc
from logit_transformer_stanford import BATCH_SIZE, WARMUP, compare, decide, f1_scores, logic_engine, mean_ap, other_models, recording_labels, window_labels
from nala_features import FEATURES, RULES, Recording
from train_stanford import CLASSES, FS, MIN_OVERLAP, WINDOW, load_stanford, stratified_choice

STEP = 20 #samples, the windows start at multiples of 0.1 s
PAPER = {"hidden": 256, "dropout": 0.0, "lr": 1e-3, "weight_decay": 0.05}


def suggest(trial):
    return {"hidden": trial.suggest_categorical("hidden", [32, 64, 128, 256, 512]), "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True), "weight_decay": trial.suggest_float("weight_decay", 1e-3, 0.3, log=True)}


class MLP(nn.Module):
    def __init__(self, mean, std, hidden, dropout):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("std", torch.as_tensor(std))
        self.layers = nn.Sequential(nn.Linear(len(mean), hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, len(CLASSES)))

    def forward(self, x):
        return self.layers(((x - self.mean)/self.std).clamp(-10, 10))


def features_of(d):
    """[start of the window, features]"""
    recording = Recording(d)
    return np.stack([recording.features(s, s + WINDOW) for s in range(0, 2*WINDOW + 1, STEP)])


def train(x, masks, params, epochs, seed):
    """x: [patients, starts, features]"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = window_labels(masks)
    p = 1/np.sqrt(np.where(labels, labels.sum(0), np.inf).min(1)) #same sampling as the other models
    p /= p.sum()
    starts = np.arange(3)*WINDOW//STEP
    windows = x[:, starts].reshape(-1, x.shape[-1])
    std = windows.std(0)
    net = MLP(windows.mean(0), np.where(std > 1e-6, std, 1).astype(np.float32), params["hidden"], params["dropout"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    steps = epochs*math.ceil(len(labels)/BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1)/(WARMUP*steps), 0.5*(1 + math.cos(math.pi*max(0, s/steps - WARMUP)/(1 - WARMUP)))))
    #labels of every shifted window
    total = np.concatenate([np.zeros((*masks.shape[:2], 1), dtype=int), np.cumsum(masks, -1)], -1)
    y = np.stack([total[..., s + WINDOW] - total[..., s] >= MIN_OVERLAP for s in range(0, 2*WINDOW + 1, STEP)], 1).astype(np.float32)
    net.train()
    for _ in range(steps):
        i = rng.choice(len(labels), BATCH_SIZE, p=p)
        s = np.clip(starts[i%3] + rng.integers(-FS//STEP, FS//STEP + 1, BATCH_SIZE), 0, x.shape[1] - 1)
        loss = nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(x[i//3, s])), torch.from_numpy(y[i//3, s]))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        schedule.step()
    assert math.isfinite(loss.item())
    return net.eval()


def predict(net, x):
    """Logits of the 3 windows of every patient"""
    with torch.no_grad():
        return net(torch.from_numpy(x[:, np.arange(3)*WINDOW//STEP].reshape(-1, x.shape[-1]))).double().numpy()


def start_worker(x, masks, names, epochs):
    global DATA
    torch.set_num_threads(1)
    DATA = x, masks, names, epochs


def fit_predict(params, seed, train_idx, test_idx, save=None):
    x, masks, names, epochs = DATA
    net = train(x[train_idx], masks[train_idx], params, epochs, seed)
    if save:
        torch.save({"network_weights": net.state_dict(), "params": params, "seed": seed, "features": names, "classes": CLASSES}, save)
    return predict(net, x[test_idx])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLP on the features of ALADIN, Stanford dataset")
    parser.add_argument("--with-rules", action="store_true")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--cache", default="./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl")
    parser.add_argument("--results-folder", default="./new_weights/stanford")
    parser.add_argument("--output-folder", help="default: nala_mlp or nala_mlp_with_rules in the results folder")
    parser.add_argument("--min-trials", type=int, default=60)
    parser.add_argument("--max-trials", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-gain", type=float, default=0.005)
    parser.add_argument("--best", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    folder = args.output_folder or os.path.join(args.results_folder, "nala_mlp" + ("_with_rules" if args.with_rules else ""))
    os.makedirs(folder, exist_ok=True)

    def log(message):
        line = f"{datetime.now():%H:%M:%S} {message}"
        print(line, flush=True)
        with open(os.path.join(folder, "training.log"), "a") as f:
            f.write(line + "\n")

    records, _, masks = load_stanford(args.folder)
    with open(os.path.join(args.results_folder, "split.json")) as f:
        split = {k: np.array([records.index(r) for r in v]) for k, v in json.load(f).items()}
    train_idx, held_out = split["train"], split["held_out"]
    assert len(train_idx) == 230 and len(held_out) == 98 and not set(train_idx) & set(held_out)
    with open(args.cache, "rb") as f:
        cache = pickle.load(f)
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        x = np.stack(list(pool.map(features_of, [cache[r] for r in records], chunksize=8)))
    names = [f for f in FEATURES if args.with_rules or f not in RULES]
    x = x[..., [FEATURES.index(f) for f in names]]

    #the folds of search_transformers_stanford.py
    true = window_labels(masks[train_idx]).reshape(-1, 3, len(CLASSES))
    rng = np.random.default_rng(2)
    first = stratified_choice(true, 77, rng)
    rest = np.delete(np.arange(230), first)
    second = rest[stratified_choice(true[rest], 77, rng)]
    folds = [np.sort(f) for f in (first, second, np.setdiff1d(rest, second))]
    assert sorted(np.concatenate(folds)) == list(range(230))
    log(f"=== {len(names)} features; patients per class " + ", ".join(f"{c} {[int(true[f].any(1)[:, i].sum()) for f in folds]}" for i, c in enumerate(CLASSES)))

    def score(outputs):
        p, t = np.concatenate(outputs), np.concatenate([true[f] for f in folds[:len(outputs)]]).reshape(-1, len(CLASSES))
        return float(mean_ap(p, t)), float(np.nanmean(f1_scores(decide(p.copy()), t)))

    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn"), start_worker, (x, masks, names, args.epochs)) as pool:
        def objective(trial):
            params, outputs, start = suggest(trial), [], time.time()
            for k, fold in enumerate(folds):
                outputs.append(pool.submit(fit_predict, params, 0, np.delete(train_idx, fold), train_idx[fold]).result())
                ap, f1 = score(outputs)
                trial.report(ap, k)
                if k < 2 and trial.should_prune():
                    log(f"trial {trial.number}: stopped after fold {k + 1}, AP {ap*100:.1f}% {params}")
                    raise optuna.TrialPruned()
            log(f"trial {trial.number}: AP {ap*100:.1f}% F1 {f1*100:.1f}%, {time.time() - start:.0f} s {params}")
            return ap

        def finished(study):
            return [t for t in study.trials if t.state.is_finished()]

        def after_trial(study, trial):
            values = [t.value if t.state == optuna.trial.TrialState.COMPLETE else -np.inf for t in finished(study)]
            if len(values) >= max(args.min_trials, args.patience + 1) and max(values) - max(values[:-args.patience]) <= args.min_gain:
                study.stop()

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=10, multivariate=True, constant_liar=True),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0))
        study.enqueue_trial(PAPER)
        study.optimize(objective, n_trials=args.max_trials, n_jobs=args.workers, callbacks=[after_trial])
        complete = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.value, reverse=True)
        assert study.trials[0].params == PAPER
        log(f"{len(study.trials)} trials, {len(complete)} complete, best AP {complete[0].value*100:.1f}% (trial {complete[0].number})")

        finalists = {0: PAPER, **{t.number: t.params for t in complete[:args.best]}}
        jobs = {(i, seed, k): pool.submit(fit_predict, p, seed, np.delete(train_idx, fold), train_idx[fold]) for i, p in finalists.items() for seed in range(1, 5) for k, fold in enumerate(folds)}
        final = {i: [score([jobs[i, seed, k].result() for k in range(3)]) for seed in range(1, 5)] for i in finalists}
        for i in sorted(final, key=lambda i: np.mean(final[i], 0)[0], reverse=True):
            log(f"finalist {i}{' (network of the paper)' if i == 0 else ''}: mean AP {np.mean(final[i], 0)[0]*100:.1f}% {[round(a*100, 1) for a, _ in final[i]]}, mean F1 {np.mean(final[i], 0)[1]*100:.1f}% {finalists[i]}")
        best = max(final, key=lambda i: np.mean(final[i], 0)[0])
        log(f"selected: trial {best} {finalists[best]}")
        with open(os.path.join(folder, "selection.json"), "w") as f:
            json.dump({"selected": best, "finalists": {str(i): {"params": finalists[i], "ap_f1_per_seed": final[i]} for i in finalists},
                       "trials": [{"number": t.number, "state": t.state.name, "params": t.params, "ap": t.value if t.state == optuna.trial.TrialState.COMPLETE else None,
                                   "ap_per_fold_so_far": t.intermediate_values} for t in finished(study)]}, f, indent=1)
        jobs = [pool.submit(fit_predict, finalists[best], seed, train_idx, held_out, os.path.join(folder, f"nala_mlp_seed{seed}.pth")) for seed in range(5)]
        outputs = [j.result() for j in jobs]

    held_names, true30, true10 = [records[i] for i in held_out], recording_labels(masks[held_out]), window_labels(masks[held_out])
    highest = lambda s: np.asarray(s).reshape(-1, 3, len(CLASSES)).max(1)
    summary = {"f1_30s": [float(np.nanmean(f1_scores(highest(decide(o.copy())), true30))) for o in outputs], "f1_10s": [float(np.nanmean(f1_scores(decide(o.copy()), true10))) for o in outputs],
               "ap_30s": [float(mean_ap(highest(o), true30)) for o in outputs], "auroc_30s": [float(auroc(highest(o), true30).mean()) for o in outputs]}
    log("held out: " + " | ".join(f"{k} {np.mean(v)*100:.1f} {np.round(np.array(v)*100, 1)}" for k, v in summary.items()))
    models = {"NALA + MLP": (highest(decide(outputs[0].copy())), highest(outputs[0])), "ALADIN logic": (logic_engine(args.cache, held_names, complete=True), None),
              **{m: (highest(p), highest(s)) for m, (p, s) in other_models(args.results_folder, held_names, true10).items()}}
    print("\nHeld out, complete recordings of 30 s, first seed")
    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump({"params": finalists[best], "features": names, "records": held_names, "classes": CLASSES, "logits_per_seed": [o.tolist() for o in outputs], "summary": summary,
                   "models_30s": compare(models, true30, per_patient=1)}, f, indent=1)
