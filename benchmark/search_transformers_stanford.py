"""
Search with Optuna over the transformer (width, layers, heads, feedforward size) and its optimization (learning rate,
weight decay, dropout) for logit_transformer_stanford.py and beat_transformer_stanford.py, trained on windows of 10 s.

Both transformers get the same number of trials, search space, sampler (TPE), pruning rule, folds, seeds and number of
simultaneous trials. The first trial is the current network. Selection with 3-fold cross-validation over the 230 training
patients, as one split with 69 validation patients proved too small: its choices did not carry over to the held out
patients. A trial trains on the folds one after the other with seed 0, and stops if its mean AP over the left out
patients so far is below the median of the earlier trials at the same fold (MedianPruner, not in the first 10 trials).
The best 5 complete trials and the current network are then trained with 4 new seeds, and only these count for the final
choice, so that a trial cannot win by a lucky first seed. The held out patients are only used after that, for the winner
with 5 seeds on all training patients, next to the 5 saved seeds of the current network. Complete recordings of 30 s:
maximum over the 3 windows, as for the other networks.

After 60 trials the logit transformer had not converged: its last trial was the best. With --continue-from, the search goes
on from the saved trials until the best AP has risen by at most 0.5 percentage points in the last 30 trials, with at most
200 trials in total. This rule was fixed before continuing and is the same for both transformers. The results of
finalists that were already trained with the 4 new seeds are used again.

Run from the root of the repository:
python benchmark/search_transformers_stanford.py logit --device mps
python benchmark/search_transformers_stanford.py beat
python benchmark/search_transformers_stanford.py beat --continue-from ./new_weights/stanford/beat_transformer_optuna
"""
import argparse
import json
import multiprocessing
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import optuna
import torch
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p

import beat_transformer_stanford as beat
import logit_transformer_stanford as logit
from auroc_stanford import auroc
from logit_transformer_stanford import compare, decide, f1_scores, logic_engine, mean_ap, other_models, recording_labels, window_labels
from train_stanford import CLASSES, load_stanford, stratified_choice

def suggest(trial):
    return {"dim": trial.suggest_categorical("dim", [32, 64, 128]), "layers": trial.suggest_int("layers", 1, 4), "heads": trial.suggest_categorical("heads", [2, 4, 8]),
            "ff": trial.suggest_categorical("ff", [1, 2, 4]), "dropout": trial.suggest_float("dropout", 0.0, 0.5), "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-3, 0.3, log=True)}


CURRENT = {"dim": 64, "layers": 2, "heads": 4, "ff": 2, "dropout": 0.2, "weight_decay": 0.05}
CURRENT_LR = {"logit": 3e-4, "beat": 1e-3}


def fit_predict(params, seed, train_idx, test_idx, save=None):
    """Logits of the windows of 10 s of the test patients"""
    kind, x, masks, device, epochs = DATA
    network = {k: params[k] for k in ("dim", "layers", "heads", "ff")}
    if kind == "logit":
        net = logit.train(x[train_idx], masks[train_idx], params["lr"], epochs, seed, device, weight_decay=params["weight_decay"], network={**network, "dropout": params["dropout"]})
        output, extra = logit.predict(net, x[test_idx], device), {"channels": logit.CHANNELS}
    else:
        p = {**beat.DEFAULT, "epochs": epochs, "dropout": params["dropout"], "weight_decay": params["weight_decay"], "network": network}
        net, stats = beat.train([x[i] for i in train_idx], masks[train_idx], params["lr"], seed, p)
        output, extra = beat.predict((net, stats), [x[i] for i in test_idx]), {"statistics": {k: [torch.from_numpy(a) for a in v] for k, v in stats.items()}, "features": beat.FEATURES}
    if save:
        torch.save({"network_weights": {k: v.cpu() for k, v in net.state_dict().items()}, "params": params, "seed": seed, "classes": CLASSES, **extra}, save)
    return output


def start_worker(kind, folder, cache, device, epochs):
    global DATA
    torch.set_num_threads(1)
    records, _, masks = load_stanford(folder)
    if kind == "logit":
        x = logit.load_logits(cache, records)
    else:
        with open(cache, "rb") as f:
            saved = pickle.load(f)
        x = [beat.prepare(saved[r]) for r in records]
    DATA = kind, x, masks, device, epochs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search over the transformers on the output of ALADIN, Stanford dataset")
    parser.add_argument("kind", choices=["logit", "beat"])
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--cache", default="./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl")
    parser.add_argument("--results-folder", default="./new_weights/stanford")
    parser.add_argument("--output-folder", help="default: <kind>_transformer_optuna in the results folder")
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--continue-from", help="folder of an earlier search; go on with the stopping rule instead of --trials")
    parser.add_argument("--max-trials", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-gain", type=float, default=0.005)
    parser.add_argument("--best", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4, help="simultaneous trials; TPE depends on it, so use the same number for both transformers")
    args = parser.parse_args()
    folder = args.output_folder or join(args.results_folder, f"{args.kind}_transformer_optuna" + ("_extended" if args.continue_from else ""))
    maybe_mkdir_p(folder)

    def log(message):
        line = f"{datetime.now():%H:%M:%S} {message}"
        print(line, flush=True)
        with open(join(folder, "training.log"), "a") as f:
            f.write(line + "\n")

    records, _, masks = load_stanford(args.folder)
    with open(join(args.results_folder, "split.json")) as f:
        split = {k: np.array([records.index(r) for r in v]) for k, v in json.load(f).items()}
    train_idx, held_out = split["train"], split["held_out"]
    assert len(train_idx) == 230 and len(held_out) == 98 and not set(train_idx) & set(held_out)

    #3 folds with a similar distribution of the classes
    labels, rng = window_labels(masks[train_idx]).reshape(-1, 3, len(CLASSES)), np.random.default_rng(2)
    first = stratified_choice(labels, 77, rng)
    rest = np.delete(np.arange(230), first)
    second = rest[stratified_choice(labels[rest], 77, rng)]
    folds = [np.sort(f) for f in (first, second, np.setdiff1d(rest, second))]
    assert sorted(np.concatenate(folds)) == list(range(230))
    log(f"=== {args.kind}: folds of {[len(f) for f in folds]} patients; patients per class " + ", ".join(f"{c} {[int(labels[f].any(1)[:, i].sum()) for f in folds]}" for i, c in enumerate(CLASSES)))

    true = window_labels(masks[train_idx]).reshape(-1, 3, len(CLASSES))
    current = {**CURRENT, "lr": CURRENT_LR[args.kind]}

    def score(outputs):
        """Of the patients in the first len(outputs) folds, each predicted by a network that was not trained on them"""
        p, t = np.concatenate(outputs), np.concatenate([true[f] for f in folds[:len(outputs)]]).reshape(-1, len(CLASSES))
        return float(mean_ap(p, t)), float(np.nanmean(f1_scores(decide(p.copy()), t)))

    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn"), start_worker, (args.kind, args.folder, args.cache, args.device, args.epochs)) as pool:
        def objective(trial):
            params, outputs, start = suggest(trial), [], time.time()
            for k, fold in enumerate(folds):
                outputs.append(pool.submit(fit_predict, params, 0, np.delete(train_idx, fold), train_idx[fold]).result())
                ap, f1 = score(outputs)
                trial.report(ap, k)
                if k < 2 and trial.should_prune():
                    log(f"trial {trial.number}: stopped after fold {k + 1}, AP {ap*100:.1f}%, {time.time() - start:.0f} s {params}")
                    raise optuna.TrialPruned()
            log(f"trial {trial.number}: AP {ap*100:.1f}% F1 {f1*100:.1f}%, {time.time() - start:.0f} s {params}")
            return ap

        def trial_list(study):
            return [{"number": t.number, "state": t.state.name, "params": t.params, "ap": t.value if t.state == optuna.trial.TrialState.COMPLETE else None,
                     "ap_per_fold_so_far": t.intermediate_values} for t in study.trials if t.state.is_finished()]

        def converged(study):
            """Has the best AP risen by at most min_gain in the last trials?"""
            values = [t["ap"] if t["ap"] is not None else -np.inf for t in trial_list(study)]
            return len(values) > args.patience and max(values) - max(values[:-args.patience]) <= args.min_gain

        def after_trial(study, trial):
            with open(join(folder, "trials.json"), "w") as f:
                json.dump(trial_list(study), f, indent=1)
            if args.continue_from and converged(study):
                log(f"stopping rule reached after {len(trial_list(study))} trials, the trials that are running are finished")
                study.stop()

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1 if args.continue_from else 0, n_startup_trials=10, multivariate=True, constant_liar=True),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0))
        earlier_finalists = {}
        if args.continue_from:
            with open(join(args.continue_from, "selection.json")) as f:
                earlier_search = json.load(f)
            earlier_finalists = {int(i): v["ap_f1_per_seed"] for i, v in earlier_search["finalists"].items()}
            example = optuna.trial.FixedTrial(current)
            suggest(example)
            for t in earlier_search["trials"]:
                study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState[t["state"]], params=t["params"], distributions=example.distributions, value=t["ap"] if t["state"] == "COMPLETE" else None,
                                                          intermediate_values={int(k): v for k, v in t["ap_per_fold_so_far"].items()}))
            assert [t.params for t in study.trials] == [t["params"] for t in earlier_search["trials"]]
            log(f"continuing after {len(study.trials)} trials, best AP {study.best_value*100:.2f}% (trial {study.best_trial.number}), stopping rule reached: {converged(study)}")
            if not converged(study):
                study.optimize(objective, n_trials=args.max_trials - len(study.trials), n_jobs=args.workers, callbacks=[after_trial])
        else:
            study.enqueue_trial(current)
            study.optimize(objective, n_trials=args.trials, n_jobs=args.workers, callbacks=[after_trial])
        complete = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.value, reverse=True)
        log(f"{len(study.trials)} trials, {len(complete)} complete")
        assert study.trials[0].params == current
        if len(complete) > 10:
            log("importance: " + ", ".join(f"{k} {v:.2f}" for k, v in optuna.importance.get_param_importances(study).items()))

        #new seeds for the best trials and the current network
        finalists = {0: current, **{t.number: t.params for t in complete[:args.best]}}
        jobs = {(i, seed, k): pool.submit(fit_predict, p, seed, np.delete(train_idx, fold), train_idx[fold]) for i, p in finalists.items() if i not in earlier_finalists for seed in range(1, 5) for k, fold in enumerate(folds)}
        final = {i: earlier_finalists.get(i) or [score([jobs[i, seed, k].result() for k in range(3)]) for seed in range(1, 5)] for i in finalists}
        for i in sorted(final, key=lambda i: np.mean(final[i], 0)[0], reverse=True):
            log(f"finalist {i}{' (current network)' if i == 0 else ''}: mean AP {np.mean(final[i], 0)[0]*100:.1f}% {[round(a*100, 1) for a, _ in final[i]]}, mean F1 {np.mean(final[i], 0)[1]*100:.1f}% {finalists[i]}")
        best = max(final, key=lambda i: np.mean(final[i], 0)[0])
        log(f"selected: trial {best} {finalists[best]}")
        with open(join(folder, "selection.json"), "w") as f:
            json.dump({"selected": best, "finalists": {str(i): {"params": finalists[i], "ap_f1_per_seed": final[i]} for i in finalists},
                       "trials": trial_list(study)}, f, indent=1)
        jobs = [pool.submit(fit_predict, finalists[best], seed, train_idx, held_out, join(folder, f"{args.kind}_transformer_seed{seed}.pth")) for seed in range(args.seeds)]
        new = [j.result() for j in jobs]

    names, true30 = [records[i] for i in held_out], recording_labels(masks[held_out])
    true10 = window_labels(masks[held_out])
    highest = lambda s: np.asarray(s).reshape(-1, 3, len(CLASSES)).max(1)
    any_window = lambda p: np.asarray(p).reshape(-1, 3, len(CLASSES)).any(1)
    with open(join(args.results_folder, f"{args.kind}_transformer", "results.json")) as f:
        saved = json.load(f)
    assert saved["records"] == names and saved["classes"] == CLASSES
    earlier = [np.array(s) for s in saved["logits_per_seed"]]
    summary = {}
    for name, runs in (("searched", new), ("current", earlier)):
        f30 = [float(np.nanmean(f1_scores(any_window(decide(r.copy())), true30))) for r in runs]
        f10 = [float(np.nanmean(f1_scores(decide(r.copy()), true10))) for r in runs]
        summary[name] = {"f1_30s": f30, "f1_10s": f10, "ap_30s": [float(mean_ap(highest(r), true30)) for r in runs], "auroc_30s": [float(auroc(highest(r), true30).mean()) for r in runs]}
        log(f"held out, {name}: " + " | ".join(f"{k} {np.mean(v)*100:.1f} {np.round(np.array(v)*100, 1)}" for k, v in summary[name].items()))
    models = {"Searched": (any_window(decide(new[0].copy())), highest(new[0])), "Current": (any_window(decide(earlier[0].copy())), highest(earlier[0])),
              "ALADIN logic": (logic_engine(args.cache, names, complete=True), None),
              **{m: (any_window(p), highest(s)) for m, (p, s) in other_models(args.results_folder, names, true10).items()}}
    print("\nHeld out, complete recordings of 30 s, first seed")
    with open(join(folder, "results.json"), "w") as f:
        json.dump({"params": finalists[best], "records": names, "classes": CLASSES, "logits_per_seed": [o.tolist() for o in new], "summary": summary, "models_30s": compare(models, true30, per_patient=1)}, f, indent=1)
