"""
Search with Optuna over the training of the 1D ViT-Tiny of train_vit_stanford.py, with the method of search_transformers_stanford.py:
TPE, 3-fold cross-validation over the 230 training patients with the same folds, mean AP of the windows of 10 s, and the median pruner after every
fold (not in the first 20 trials). The first trial is the current network. The best 5 complete trials and the current network
get 4 new seeds, which decide. The winner is trained on all training patients with 5 seeds, and only then the held out
patients are used; seed 0 is the main result.

The size (12 layers, 3 heads, width 192) is fixed, as it defines a ViT-Tiny. Searched: learning rate, weight decay, drop path,
dropout, mixup, patch length (100, 200 or 250 ms) and number of batches of 64 windows (at most that of the ResNet).
Trials are saved in a database: an interrupted search continues where it stopped.

Run from the root of the repository: python benchmark/search_vit_stanford.py
"""
import argparse
import json
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import optuna
import torch
from torch import nn

import finetune_stanford as ft
from logit_transformer_stanford import decide, f1_scores, mean_ap, recording_labels, window_labels
from train_stanford import CLASSES, load_stanford, stratified_choice
from train_vit_stanford import ViTTiny

CURRENT = {"lr": 1e-4, "weight_decay": 0.05, "drop_path": 0.1, "dropout": 0.0, "mixup": 0.0, "patch": 20, "steps": 2500}
NETWORK = ("patch", "drop_path", "dropout")
FOLDER = "./new_weights/stanford/vit_optuna"


def suggest(trial):
    return {"lr": trial.suggest_float("lr", 1e-5, 3e-3, log=True), "weight_decay": trial.suggest_float("weight_decay", 1e-3, 0.3, log=True),
            "drop_path": trial.suggest_float("drop_path", 0.0, 0.3), "dropout": trial.suggest_float("dropout", 0.0, 0.3), "mixup": trial.suggest_float("mixup", 0.0, 0.8),
            "patch": trial.suggest_categorical("patch", [20, 40, 50]), "steps": trial.suggest_categorical("steps", [800, 1500, 2500])}


def fit(params, seed, ecgs, masks, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = ViTTiny(**{k: params[k] for k in NETWORK}).to(device).train()
    labels = ft.get_labels(masks)
    windows = [(i, k) for i in range(len(ecgs)) for k in range(3)]
    p = 1/np.sqrt(np.where(labels, labels.sum(0), np.inf).min(1)) #same sampling as the ResNet
    p /= p.sum()
    steps = params["steps"]
    optimizer = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1)/(0.1*steps), 0.5*(1 + math.cos(math.pi*max(0, s/steps - 0.1)/0.9))))
    for _ in range(steps):
        x, y = ft.training_batch(net, ecgs, masks, windows, p)
        if params["mixup"] > 0.01:
            share = np.random.beta(params["mixup"], params["mixup"])
            x, y = share*x + (1 - share)*x.flip(0), share*y + (1 - share)*y.flip(0)
        with torch.autocast(device.type, torch.bfloat16):
            output = net(x.to(device, torch.float32))
        loss = nn.functional.binary_cross_entropy_with_logits(output.float(), y.to(device, torch.float32))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        schedule.step()
    assert math.isfinite(loss.item())
    return net.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna search for the 1D ViT-Tiny, Stanford dataset")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--best", type=int, default=5)
    parser.add_argument("--smoke", action="store_true", help="2 trials of 20 batches, nothing is saved")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ft.BATCH_SIZE = 64
    os.makedirs(FOLDER, exist_ok=True)

    def log(message):
        line = f"{datetime.now():%m-%d %H:%M:%S} {message}"
        print(line, flush=True)
        if not args.smoke:
            with open(os.path.join(FOLDER, "training.log"), "a") as f:
                f.write(line + "\n")

    records, ecgs, masks = load_stanford("./data/STANFORD")
    with open("./new_weights/stanford/split.json") as f:
        split = {k: np.array([records.index(r) for r in v]) for k, v in json.load(f).items()}
    train_idx, held_out = split["train"], split["held_out"]
    assert len(train_idx) == 230 and len(held_out) == 98 and not set(train_idx) & set(held_out)
    #the folds of search_transformers_stanford.py
    true, rng = window_labels(masks[train_idx]).reshape(-1, 3, len(CLASSES)), np.random.default_rng(2)
    first = stratified_choice(true, 77, rng)
    rest = np.delete(np.arange(230), first)
    second = rest[stratified_choice(true[rest], 77, rng)]
    folds = [np.sort(f) for f in (first, second, np.setdiff1d(rest, second))]
    assert sorted(np.concatenate(folds)) == list(range(230))

    def score(outputs):
        p, t = np.concatenate(outputs), np.concatenate([true[f] for f in folds[:len(outputs)]]).reshape(-1, len(CLASSES))
        return float(mean_ap(p, t)), float(np.nanmean(f1_scores(decide(p.copy()), t)))

    def run_fold(params, seed, k):
        if args.smoke:
            params = {**params, "steps": 20}
        idx = np.delete(train_idx, folds[k])
        return ft.predict(fit(params, seed, ecgs[idx], masks[idx], device), ecgs[train_idx[folds[k]]], device).numpy()

    def objective(trial):
        params, outputs, start = suggest(trial), [], time.time()
        for k in range(3):
            outputs.append(run_fold(params, 0, k))
            ap, f1 = score(outputs)
            trial.report(ap, k)
            if k < 2 and trial.should_prune():
                log(f"trial {trial.number}: stopped after fold {k + 1}, AP {ap*100:.1f}%, {time.time() - start:.0f} s {params}")
                raise optuna.TrialPruned()
        log(f"trial {trial.number}: AP {ap*100:.1f}% F1 {f1*100:.1f}%, {time.time() - start:.0f} s {params}")
        return ap

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    states = optuna.trial.TrialState
    n_earlier = 0 if args.smoke or not os.path.exists(f"{FOLDER}/study.db") else len(optuna.load_study(study_name="vit", storage=f"sqlite:///{FOLDER}/study.db").trials) #other random draws after an interruption
    study = optuna.create_study(study_name="vit", storage=None if args.smoke else f"sqlite:///{FOLDER}/study.db", load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=n_earlier, n_startup_trials=20, multivariate=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=20, n_warmup_steps=0))
    if not study.trials:
        study.enqueue_trial(CURRENT)
    for t in study.trials: #interrupted during an earlier run
        if t.state == states.RUNNING:
            study.tell(t.number, state=states.FAIL)
            if t.number == 0:
                study.enqueue_trial(CURRENT)
    finished = lambda: [t for t in study.trials if t.state in (states.COMPLETE, states.PRUNED)]
    n_trials = 2 if args.smoke else args.trials
    log(f"=== {len(finished())} of {n_trials} trials finished")
    study.optimize(objective, n_trials=max(0, n_trials - len(finished())))
    complete = sorted((t for t in study.trials if t.state == states.COMPLETE), key=lambda t: t.value, reverse=True)
    log(f"{len(finished())} trials, {len(complete)} complete, best AP {complete[0].value*100:.1f}% (trial {complete[0].number})")
    if len(complete) > 10:
        log("importance: " + ", ".join(f"{k} {v:.2f}" for k, v in optuna.importance.get_param_importances(study).items()))
    if args.smoke:
        raise SystemExit

    #new seeds for the best trials and the current network, saved one by one
    path = os.path.join(FOLDER, "finalists.json")
    final = {}
    if os.path.exists(path):
        with open(path) as f:
            final = json.load(f)
    finalists = {"current": CURRENT, **{str(t.number): t.params for t in complete[:args.best] if t.params != CURRENT}}
    for name, params in finalists.items():
        final.setdefault(name, [])
        for seed in range(len(final[name]) + 1, 5):
            final[name].append(score([run_fold(params, seed, k) for k in range(3)]))
            with open(path, "w") as f:
                json.dump(final, f)
        log(f"finalist {name}: mean AP {np.mean(final[name], 0)[0]*100:.1f}% {[round(a*100, 1) for a, _ in final[name]]}, mean F1 {np.mean(final[name], 0)[1]*100:.1f}% {params}")
    best = max(finalists, key=lambda i: np.mean(final[i], 0)[0])
    params = finalists[best]
    log(f"selected: {best} {params}")

    outputs, true30 = [], recording_labels(masks[held_out])
    for seed in range(5):
        net = fit(params, seed, ecgs[train_idx], masks[train_idx], device)
        torch.save({"network_weights": {k: v.cpu() for k, v in net.state_dict().items()}, "config": {k: params[k] for k in ("lr", *NETWORK)}, "params": params, "seed": seed},
                   os.path.join(FOLDER, f"vit_seed{seed}.pth"))
        outputs.append(ft.predict(net, ecgs[held_out], device).numpy())
        f1 = np.nanmean(f1_scores(decide(outputs[-1].copy()).reshape(-1, 3, len(CLASSES)).any(1), true30))
        log(f"held out, seed {seed}: macro F1 of the complete recordings {f1*100:.1f}%")
    with open(os.path.join(FOLDER, "results.json"), "w") as f:
        json.dump({"params": params, "selected": best, "finalists": finalists, "ap_f1_per_seed": final, "records": [records[i] for i in held_out], "classes": CLASSES,
                   "logits_per_seed": [o.tolist() for o in outputs]}, f, indent=1)
