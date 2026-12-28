# Experiments

Comparison of ALADIN with a ResNet, fine-tuned foundation models (ECG-JEPA, ST-MEM, ECGFounder, ECG-FM) and two
transformers on ALADIN's own output, trained on the Stanford dataset and tested on Stanford, AliveCor (CinC 2017) and the
Noise Holter Database. The published benchmark is described in [benchmark.md](benchmark.md).

All commands are run from the root of the repository, and all paths are relative to it.

## Set up a new environment

```bash
git clone https://github.com/fastlib/ALADIN.git && cd ALADIN   # and switch to the branch with the experiments
python -m venv VENV && source VENV/bin/activate
pip install -e ".[experiments]"                                # needs a C++ compiler
pip install -r benchmark/requirements_experiments.txt          # optional: exactly the versions that were used

python benchmark/checkpoints.py code                           # external model code, at fixed versions
hf auth login
python benchmark/checkpoints.py download --repo USER/NAME      # checkpoints and caches, see below
python benchmark/checkpoints.py status --hash                  # lists everything that is still missing
```

If you copy the checkpoints yourself, keep their paths (`new_weights/...`) and run only the last command.

Datasets (not part of the repository or the checkpoints):

| Folder | Dataset |
|---|---|
| `data/STANFORD/` | Stanford (iRhythm) test set, 328 recordings, see `benchmark.md` |
| `data/CINC/training2017/` | [CinC 2017](https://physionet.org/content/challenge-2017/1.0.0/), `training2017.zip` |
| `data/noise-holter-database-a.../` | Noise Holter Database 1.0.0, PhysioNet; keep the original folder name |

The weights of ALADIN itself are downloaded from Hugging Face at a fixed version (`ALADIN_WEIGHTS` in
`benchmark/cache_aladin_stanford.py`).

### Moving the checkpoints

`benchmark/checkpoints.json` lists every file with its size and SHA-256. On the computer that has the files:

```bash
python benchmark/checkpoints.py manifest                       # after new experiments, then commit checkpoints.json
python benchmark/checkpoints.py upload --repo USER/NAME        # a private Hugging Face dataset repository
```

`--groups` limits a command to `pretrained`, `models`, `caches` or `resnet_active_learning`. To continue only the searches,
`--groups models caches` is enough; fine-tuning also needs `pretrained`. Relabelled and private patient data are never
listed or uploaded.

### Other hardware

The results were made on a Mac (MPS and CPU). `finetune_stanford.py`, `train_stanford.py` and the external tests choose
CUDA, MPS or the CPU themselves; the scripts on the output of ALADIN have `--device` (for example `--device cuda`).
Networks that are trained again on other hardware are not identical, so compare new results with new baselines, or use the
saved checkpoints.

## Scripts

In `benchmark/`, in the order in which they depend on each other. The options are explained at the top of every script.

| Step | Script | Result in `new_weights/` |
|---|---|---|
| ResNet, and the split of the patients | `train_stanford.py` | `stanford/` |
| Fine-tuning of a foundation model | `finetune_stanford.py --model jepa` (`stmem`, `ecgfounder`, `ecgfm`) | `stanford/` |
| Output of ALADIN on Stanford | `cache_aladin_stanford.py` | `stanford_aladin_cache/` |
| Transformer on the logits, on the beats | `logit_transformer_stanford.py`, `beat_transformer_stanford.py` | `stanford/*_transformer*/` |
| Optuna search of both transformers | `search_transformers_stanford.py`, `plot_optuna_history.py` | `stanford/*_transformer_optuna*/` |
| Comparison on 30 s, thresholds, AUROC | `compare_30s_stanford.py`, `sweep_thresholds_stanford.py`, `youden_stanford.py`, `auroc_stanford.py` | `stanford/` |
| Output of ALADIN on the other datasets | `cache_aladin_batches.py`, `cache_aladin_beats.py` | `alivecor/`, `noise_holter/` |
| AliveCor | `alivecor.py`, also with `--models ALADIN` | `alivecor/` |
| Noise Holter: networks, ALADIN | `noise_holter.py`, `noise_holter_aladin.py` | `noise_holter/` |
| Transformers on AliveCor and Noise Holter | `transformers_external.py` | `alivecor/`, `noise_holter/` |
| Noise Holter: final scores, with labels per beat | `noise_holter_overlap.py`, `noise_holter_beats.py --without-overlap` | `noise_holter/` |
| Noise Holter: plots of the mismatches | `plot_mismatches.py`, `plot_false_alarms.py` | `noise_holter/` |
| Review of labels in the browser | `review_labels.py` | `../label_review/` |

`load.py`, `dataloader.py`, `model.py`, `net1d.py` and `train.py` are shared code. `new_weights/stanford/split.json` (230
training and 98 held out patients) and `new_weights/alivecor/sample.json` (1000 recordings) are in Git, as every
comparison depends on them.

## Rules of the comparison

- The 98 held out patients are only used for final networks; settings are chosen on the 230 training patients.
- Stanford: complete recordings of 30 s, the highest probability of three windows of 10 s, threshold 0.5.
- AliveCor: highest probability over windows of 10 s, threshold 0.5. ALADIN analyses the complete recording.
- Noise Holter: class N2 is noise. Rhythms per window of 10 s in clean segments, with the average of the leads for the
  networks and the lead with the least noise for ALADIN.

## Still to do

- [ ] Finish the extended Optuna search of the logit transformer:
      `python benchmark/search_transformers_stanford.py logit --device mps --continue-from ./new_weights/stanford/logit_transformer_optuna`.
      Its stopping rule is explained in the script.
- [ ] Run the final transformers on AliveCor and Noise Holter. `transformers_external.py` still uses the networks from before the search.
- [ ] Tune the foundation models with the same procedure as the transformers. So far, only their learning rate was tuned.
