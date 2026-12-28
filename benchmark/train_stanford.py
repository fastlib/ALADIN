"""
Train the multi-label ResNet (HannunNet) on the Stanford dataset (328 patients with one 30 s ECG each).

Every ECG gives 3 windows of 10 s. A window has a rhythm label if that rhythm covers at least 1 s of the window in the
committee (grp) annotation. The split is stratified and on patient level: 70% train and 30% held out, of which the held
out patients are divided in 15% validation and 15% test. Two results follow from the same training:
- 70-30:    network after the last epoch, tested on all held out patients. The number of epochs and the learning rate
            schedule are fixed beforehand, so the held out patients have no influence on the network.
- 70-15-15: epoch with the best validation F1, tested on the test patients.

Run from the root of the repository: python benchmark/train_stanford.py
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import wfdb
from sklearn.metrics import average_precision_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p

from load import MongoDataLoader, SegmentGenerator, SEGMENT_FS, augment_ecg, prepare_segments
from model import logits_to_labels
from train import Trainer, f1_per_class

FS = 200
WINDOW = 10*FS
MIN_OVERLAP = 1*FS
CLASSES = SegmentGenerator.class_names


def load_stanford(folder):
    """Returns the record names, lead II [n, 6000] and the rhythm masks [n, 13, 6000]."""
    records = sorted(os.path.basename(f)[:-4] for f in glob.glob(join(folder, "*.hea")))
    ecgs, masks = [], []
    for record in records:
        rec = wfdb.rdrecord(join(folder, record))
        assert rec.fs == FS and rec.sig_len == 3*WINDOW and rec.sig_name[0] == "II"
        annotation, = glob.glob(join(folder, record + "_grp*.episodes.json"))
        with open(annotation) as f:
            episodes = json.load(f)["episodes"]
        mask = np.zeros((len(CLASSES), rec.sig_len), dtype=bool)
        for episode in episodes:
            name = "AFIB/AFL" if episode["rhythm_name"] in ("AFIB", "AFL") else episode["rhythm_name"]
            mask[CLASSES.index(name), episode["onset"]-1:episode["offset"]] = True #onset is 1-based, offset inclusive
        ecgs.append(rec.p_signal[:, 0])
        masks.append(mask)
    patients = [r.rsplit("_", 1)[0] for r in records]
    assert len(set(patients)) == len(records), "more than one ECG per patient: split on patients instead of ECGs"
    return records, np.array(ecgs), np.array(masks)


def window_labels(mask, start):
    return mask[..., start:start+WINDOW].sum(-1) >= MIN_OVERLAP


def stratified_choice(labels, n, rng, n_candidates=200000):
    """
    Choose n patients whose class distribution resembles that of all patients. labels: [patients, windows, classes].
    Takes the best of many random choices; only labels are used. Both patients and windows per class are balanced.
    """
    counts = np.concatenate([labels.any(1), labels.sum(1)], 1).astype(np.float32)
    total = counts.sum(0)
    fraction = n/len(labels)
    best, best_error = None, np.inf
    for _ in range(n_candidates//2000):
        order = np.argsort(rng.random((2000, len(labels))), 1)[:, :n]
        chosen = np.zeros((2000, len(labels)), dtype=np.float32)
        np.put_along_axis(chosen, order, 1, 1)
        errors = ((chosen @ counts/total - fraction)**2).sum(1)
        if errors.min() < best_error:
            best_error = errors.min()
            best = np.sort(order[errors.argmin()])
    return best


def make_split(labels, seed=0):
    rng = np.random.default_rng(seed)
    n = len(labels)
    train = stratified_choice(labels, round(0.7*n), rng)
    held_out = np.setdiff1d(np.arange(n), train)
    val = held_out[stratified_choice(labels[held_out], len(held_out)//2, rng)]
    return {"train": train, "val": val, "test": np.setdiff1d(held_out, val)}


class StanfordWindows:
    """Data source for MongoDataLoader: 3 windows of 10 s per ECG."""
    def __init__(self, ecgs, masks):
        self.ecgs, self.masks = ecgs, masks
        self.labels = np.stack([window_labels(masks, k*WINDOW) for k in range(3)], 1).reshape(-1, len(CLASSES))
        self.xs = np.concatenate([prepare_segments(ecg, FS) for ecg in ecgs])
        assert len(self.xs) == len(self.labels) == 3*len(ecgs)

    def get_ids(self):
        return np.arange(len(self.xs))

    def get_data_shape(self):
        return self.xs[0].shape

    def get_label_shape(self):
        return self.labels[0].shape

    def get_sampling_probabilities(self):
        #square root of the class counts, by the rarest class of the window (like SegmentGenerator)
        return 1/np.sqrt(np.where(self.labels, self.labels.sum(0), np.inf).min(1))

    def load_case(self, idx):
        return self.xs[idx], self.labels[idx], {}

    def load_augmented_case(self, idx):
        #shift the window by at most 1 s within the ECG, the labels follow from the annotation of the shifted window
        ecg, k = divmod(idx, 3)
        start = np.clip(k*WINDOW + np.random.randint(-FS, FS + 1), 0, 2*WINDOW)
        x = prepare_segments(self.ecgs[ecg][start:start+WINDOW], FS)[0, 0]
        return augment_ecg(x, SEGMENT_FS, max_shift=0)[None], window_labels(self.masks[ecg], start), {}


def report(logits, true, records, title, output_folder, log, info):
    """Log and save the scores of a model. logits, true: [3*n_records, n_classes], ordered by record."""
    pred = logits_to_labels(logits).numpy()
    probabilities = torch.sigmoid(logits).numpy()

    def counts(p, t):
        return (p & t).sum(0), (p & ~t).sum(0), (~p & t).sum(0)

    tp, fp, fn = counts(pred, true)
    f1 = f1_per_class(tp, fp, fn)
    ap = np.array([average_precision_score(true[:, c], probabilities[:, c]) for c in range(len(CLASSES))])

    #95% confidence interval by resampling patients
    rng = np.random.default_rng(0)
    n = len(true)//3
    boot = []
    for _ in range(2000):
        idx = (rng.integers(0, n, n)[:, None]*3 + np.arange(3)).ravel()
        boot.append(f1_per_class(*counts(pred[idx], true[idx])))
    boot = np.array(boot)
    low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    mean_low, mean_high = np.percentile(np.nanmean(boot, 1), [2.5, 97.5])

    log(f"=== {title}: {n} patients, {len(true)} windows, {info}")
    for c, label in enumerate(CLASSES):
        log(f"{label:14s} F1 {f1[c]*100:5.1f}% [{low[c]*100:.0f}-{high[c]*100:.0f}]  AP {ap[c]*100:5.1f}%  tp {tp[c]} fp {fp[c]} fn {fn[c]}  patients {true.reshape(n, 3, -1)[..., c].any(1).sum()}")
    log(f"Mean F1 {np.nanmean(f1)*100:.1f}% [{mean_low*100:.1f}-{mean_high*100:.1f}], mean AP {ap.mean()*100:.1f}%, all labels correct in {(pred == true).all(1).mean()*100:.1f}% of the windows")

    result = {"title": title, **info, "classes": CLASSES,
              "f1": f1.tolist(), "f1_ci": [low.tolist(), high.tolist()], "average_precision": ap.tolist(),
              "mean_f1": float(np.nanmean(f1)), "mean_f1_ci": [float(mean_low), float(mean_high)],
              "records": records,
              "probabilities": probabilities.round(5).tolist(), "predictions": pred.astype(int).tolist(), "labels": true.astype(int).tolist()}
    with open(join(output_folder, f"results_{title}.json"), "w") as f:
        json.dump(result, f)
    return result


class StanfordTrainer(Trainer):
    def __init__(self, folder, output_folder, seed=0, split_seed=0, device=None):
        super().__init__(device=device, seed=seed)
        self.my_init_kwargs = {"seed": seed, "split_seed": split_seed}
        self.output_folder = output_folder
        maybe_mkdir_p(output_folder)
        self.log_file = join(output_folder, os.path.basename(self.log_file))

        self.batch_size = 64
        self.num_iterations_per_epoch = 25
        self.num_epochs = 100

        self.records, self.ecgs, self.masks = load_stanford(folder)
        labels = np.stack([window_labels(self.masks, k*WINDOW) for k in range(3)], 1)
        self.split = make_split(labels, split_seed)
        self.split["held_out"] = np.sort(np.concatenate([self.split["val"], self.split["test"]]))
        with open(join(output_folder, "split.json"), "w") as f:
            json.dump({k: [self.records[i] for i in v] for k, v in self.split.items()}, f, indent=1)

        self.print_to_log_file("Patients:", {k: len(v) for k, v in self.split.items()})
        self.print_to_log_file("Windows (patients) per class")
        for c, name in enumerate(CLASSES):
            self.print_to_log_file(f"{name:14s}", "  ".join(f"{k} {labels[v][..., c].sum():3d} ({labels[v][..., c].any(1).sum():3d})" for k, v in self.split.items()))

    def configure_optimizers(self):
        optimizer = AdamW(self.network.parameters(), lr=self.initial_lr, weight_decay=self.weight_decay, amsgrad=True)
        #fixed schedule that does not depend on held out patients
        return optimizer, CosineAnnealingLR(optimizer, self.num_epochs)

    def dataset(self, name):
        return StanfordWindows(self.ecgs[self.split[name]], self.masks[self.split[name]])

    def get_dataloaders(self):
        train = MongoDataLoader(self.dataset("train"), self.batch_size, do_sampling=True, multiple_labels=True, augment=True)
        val = MongoDataLoader(self.dataset("val"), self.batch_size, multiple_labels=True, infinite=False)
        return train, val

    def evaluate(self, checkpoint, name, title):
        self.load_checkpoint(join(self.output_folder, f"{self.network.name}_checkpoint_{checkpoint}.pth"))
        self.network.eval()
        data = self.dataset(name)
        with torch.no_grad():
            logits = torch.cat([self.network(torch.from_numpy(data.xs[i:i+64]).to(self.device)).cpu() for i in range(0, len(data.xs), 64)])
        report(logits, data.labels, [self.records[i] for i in self.split[name]], title, self.output_folder, self.print_to_log_file,
               {"checkpoint": checkpoint, "epoch": self.current_epoch - 1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the ResNet on the Stanford dataset")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--output-folder", default="./new_weights/stanford")
    parser.add_argument("--seed", type=int, default=0, help="initialisation, sampling and augmentation")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()

    trainer = StanfordTrainer(args.folder, args.output_folder, args.seed, args.split_seed)
    if args.epochs is not None:
        trainer.num_epochs = args.epochs
    trainer.run_training()
    trainer.evaluate("final", "held_out", "70-30")
    trainer.evaluate("best", "test", "70-15-15")
