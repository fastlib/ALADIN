"""
Fine-tune the pretrained ECG-JEPA, ST-MEM, ECGFounder and ECG-FM encoders on the Stanford dataset, with the same 70-30 split, labels,
sampling, augmentation and evaluation as the ResNet of train_stanford.py.

- ECG-JEPA (Kim, arXiv 2410.08559, github.com/sehunfromdaegu/ECG_JEPA): 10 s at 250 Hz, in mV.
- ST-MEM (Na et al., ICLR 2024, github.com/bakqui/ST-MEM, CC BY-NC 4.0): 9 s at 250 Hz, standardised. As in the
  original code the network is trained on random 9 s crops and tested on 3 crops, of which the outputs are averaged.
- ECGFounder (Li et al., NEJM AI 2025, github.com/PKUDigitalHealth/ECGFounder): 10 s at 500 Hz, standardised. Single-lead
  version, pretrained on lead I.
- ECG-FM (McKeen et al., arXiv 2408.05178, github.com/bowang-lab/ECG-FM): 5 s at 500 Hz, standardised. The features of
  the two halves of a 10 s window are averaged, the other 11 leads are zero as in the lead masking of the pretraining.
ECG-JEPA, ST-MEM and ECG-FM were pretrained on 12-lead ECGs. Only lead II is available here.

The settings are selected on 30% of the training patients. The network is then trained again on all training patients
and tested once on the held out patients. The external code and weights are not part of this repository, see --pretrained.

Run from the root of the repository: python benchmark/finetune_stanford.py --model jepa (or stmem, ecgfounder, ecgfm)
"""
import argparse
import json
import math
import random
import sys
import types
from datetime import datetime
from time import time

import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch, medfilt, resample_poly, sosfiltfilt
from sklearn.metrics import average_precision_score
from torch import nn
from batchgenerators.utilities.file_and_folder_operations import isfile, join, maybe_mkdir_p

from load import augment_ecg, normalise
from train import f1_per_class
from model import logits_to_labels
from net1d import Net1D
from train_stanford import CLASSES, FS, MIN_OVERLAP, load_stanford, make_split, report, stratified_choice, window_labels, WINDOW

BATCH_SIZE = 16
EPOCHS = 30
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 0.05
#contains the learning rate of the original fine-tuning configuration of ECG-JEPA (6.25e-6) and ST-MEM (6.25e-5)
#median standard deviation of the filtered lead II in Chapman, one of the databases that ECG-JEPA was pretrained on (mV)
TYPICAL_STD = 0.12
LEARNING_RATES = [6.25e-6, 2e-5, 6.25e-5, 2e-4]


def bandpass(ecgs):
    """Resample to 250 Hz with the band-pass filter (0.67-40 Hz) of the ST-MEM and ECG-JEPA fine-tuning code, in mV."""
    ecgs = resample_poly(ecgs/1000, 250, FS, axis=1) #the headers state mV, but the signals are in uV
    for cutoff, btype in ((0.67, "highpass"), (40, "lowpass")):
        ecgs = sosfiltfilt(butter(5, cutoff, btype=btype, fs=250, output="sos"), ecgs, axis=1)
    return ecgs


def ecgfounder_filter(ecgs):
    """Resample to 500 Hz with the filters of filter_bandpass of the ECGFounder code."""
    ecgs = resample_poly(ecgs, 500, FS, axis=1)
    ecgs = filtfilt(*iirnotch(50, 30, 500), ecgs, axis=1)
    ecgs = filtfilt(*butter(4, [0.67, 40], btype="bandpass", fs=500), ecgs, axis=1)
    return np.array([ecg - medfilt(ecg, 201) for ecg in ecgs])


def resample_500(ecgs):
    return resample_poly(ecgs, 500, FS, axis=1)


class JEPA(nn.Module):
    fs = 250
    preprocess = staticmethod(bandpass)
    length = 2500
    crops = [0]

    def __init__(self, folder, weights="multiblock", scale="mV"):
        super().__init__()
        sys.path.insert(0, join(folder, "ECG_JEPA"))
        from ecg_jepa import ecg_jepa
        self.scale = scale
        self.encoder = ecg_jepa(encoder_embed_dim=768, encoder_depth=12, encoder_num_heads=16, predictor_embed_dim=384,
                                predictor_depth=6, predictor_num_heads=12, c=8, pos_type="sincos", mask_scale=(0, 0), leads=[1]).encoder
        self.encoder.load_state_dict(torch.load(join(folder, f"ejepa_{weights}.pth"), map_location="cpu", weights_only=True)["encoder"])
        mask = self.encoder._cross_attention_mask() #constant, no need to construct it for every batch
        self.encoder._cross_attention_mask = lambda: mask
        self.head = nn.Linear(768, len(CLASSES))

    def forward(self, x):
        return self.head(self.encoder.representation(x))


class STMEM(nn.Module):
    fs = 250
    preprocess = staticmethod(bandpass)
    length = 2250
    crops = [0, 125, 250]
    scale = "standardised"

    def __init__(self, folder):
        super().__init__()
        sys.path.insert(0, join(folder, "ST-MEM"))
        from models.encoder.st_mem_vit import st_mem_vit_base
        weights = torch.load(join(folder, "st_mem_encoder.pth"), map_location="cpu", weights_only=True)["model"]
        #keep the embedding of lead II only: the original code would add all 12 lead embeddings to a single lead
        lead = weights["lead_embeddings.1"]
        weights = {k: v for k, v in weights.items() if not k.startswith("lead_embeddings")}
        self.encoder = st_mem_vit_base(num_leads=1)
        self.encoder.load_state_dict({**weights, "lead_embeddings.0": lead})
        self.head = nn.Linear(768, len(CLASSES))

    def forward(self, x):
        return self.head(self.encoder(x))


class ECGFounder(nn.Module):
    fs = 500
    length = 5000
    crops = [0]
    scale = "standardised"
    preprocess = staticmethod(ecgfounder_filter)

    def __init__(self, folder):
        super().__init__()
        self.encoder = Net1D(in_channels=1, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                             m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16, use_bn=False,
                             use_do=False, n_classes=150)
        #the checkpoint also holds a numpy scalar, hence the list of allowed types
        with torch.serialization.safe_globals([(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype(np.float64))]):
            weights = torch.load(join(folder, "1_lead_ECGFounder.pth"), map_location="cpu", weights_only=True)["state_dict"]
        missing, unexpected = self.encoder.load_state_dict(weights, strict=False)
        assert not unexpected and all("bn" in k for k in missing), (missing, unexpected) #batch norm is not used
        self.encoder.dense = nn.Linear(self.encoder.dense.in_features, len(CLASSES))

    def forward(self, x):
        return self.encoder(x)


class ECGFM(nn.Module):
    fs = 500
    length = 5000
    crops = [0]
    scale = "standardised"
    preprocess = staticmethod(resample_500)

    def __init__(self, folder):
        super().__init__()
        #only the layers of fairseq-signals are needed, not its training framework (hydra, omegaconf, ...)
        package = types.ModuleType("fairseq_signals")
        package.__path__ = [join(folder, "fairseq-signals", "fairseq_signals")]
        distributed = types.ModuleType("fairseq_signals.distributed")
        distributed.utils = None
        sys.modules.update({"fairseq_signals": package, "fairseq_signals.distributed": distributed})
        from fairseq_signals.modules import ConvFeatureExtraction, ConvPositionalEncoding, LayerNorm, TransformerEncoder

        checkpoint = torch.load(join(folder, "ecg_fm_pretrained.pt"), map_location="cpu", weights_only=True)
        #dropout of the published fine-tuning configuration
        cfg = types.SimpleNamespace(**{**checkpoint["cfg"]["model"], "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.1,
                                       "encoder_layerdrop": 0.0, "saliency": False})
        layers = eval(cfg.conv_feature_layers, {"__builtins__": {}})
        self.feature_extractor = ConvFeatureExtraction(layers, in_d=cfg.in_d, mode=cfg.extractor_mode, conv_bias=cfg.conv_bias)
        self.layer_norm = LayerNorm(layers[-1][0])
        self.post_extract_proj = nn.Linear(layers[-1][0], cfg.encoder_embed_dim)
        self.conv_pos = ConvPositionalEncoding(cfg)
        self.encoder = TransformerEncoder(cfg)
        missing, unexpected = self.load_state_dict(checkpoint["model"], strict=False)
        #parts that are only used by the pretraining task
        unused = ("mask_emb", "quantizer.", "project_q.", "final_proj.")
        assert not missing and all(k.startswith(unused) for k in unexpected), (missing, unexpected)
        self.feature_extractor.requires_grad_(False) #as in the published configuration (feature_grad_mult 0)
        self.head = nn.Linear(cfg.encoder_embed_dim, len(CLASSES))

    def forward(self, x):
        n = len(x)
        segments = x.new_zeros(2*n, 12, 2500)
        segments[:, 1] = x.reshape(2*n, 2500) #lead II
        x = self.layer_norm(self.feature_extractor(segments).transpose(1, 2))
        x = self.post_extract_proj(x)
        x = self.encoder(x + self.conv_pos(x))["x"]
        return self.head(x.mean(1).reshape(n, 2, -1).mean(1))


def scale_window(x, scale):
    real = np.isfinite(x)
    if not real.all(): #end of a recording shorter than 10 s: zeros after the scaled signal
        out = np.zeros_like(x)
        out[real] = scale_window(x[real], scale)
        return out
    if scale == "mV":
        return x
    #"fixed": standard deviation of a typical lead II (in mV), "standardised": standard deviation of 1
    return normalise(x)*(TYPICAL_STD if scale == "fixed" else 1)


def training_batch(net, ecgs, masks, windows, p):
    xs, ys = [], []
    for idx in np.random.choice(len(windows), BATCH_SIZE, p=p):
        ecg, k = windows[idx]
        #shift by at most 1 s within the ECG, the labels follow from the annotation of the signal that is used
        low = max(0, (10*k - 1)*net.fs)
        high = min((10*k + 11)*net.fs, ecgs.shape[1]) - net.length
        start = np.random.randint(low, high + 1)
        x = ecgs[ecg, start:start+net.length]
        x = augment_ecg(normalise(x), net.fs, max_shift=0)*(np.std(x) if net.scale == "mV" else TYPICAL_STD if net.scale == "fixed" else 1)
        first, last = round(start*FS/net.fs), round((start + net.length)*FS/net.fs)
        xs.append(x)
        ys.append(masks[ecg][:, first:last].sum(-1) >= MIN_OVERLAP)
    return torch.from_numpy(np.array(xs, dtype=np.float32)[:, None]), torch.from_numpy(np.array(ys, dtype=np.float32))


def predict(net, ecgs, device):
    return predict_windows(net, [ecg[k*10*net.fs:(k+1)*10*net.fs] for ecg in ecgs for k in range(3)], device)


def predict_windows(net, windows, device):
    """Outputs (logits) for preprocessed windows of 10 s."""
    net.eval()
    probabilities = []
    with torch.no_grad():
        for crop in net.crops:
            x = np.array([scale_window(w[crop:crop+net.length], net.scale) for w in windows], dtype=np.float32)[:, None]
            probabilities.append(torch.cat([torch.sigmoid(net(torch.from_numpy(x[i:i+64]).to(device))).cpu() for i in range(0, len(x), 64)]))
    return torch.logit(torch.stack(probabilities).double().mean(0), eps=1e-12)


def get_labels(masks):
    return np.stack([window_labels(masks, k*WINDOW) for k in range(3)], 1).reshape(-1, len(CLASSES))


def finetune(build, lr, ecgs, masks, device, log, epochs, seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = build().to(device)
    labels = get_labels(masks)
    windows = [(i, k) for i in range(len(ecgs)) for k in range(3)]
    p = 1/np.sqrt(np.where(labels, labels.sum(0), np.inf).min(1)) #same sampling as the ResNet
    p /= p.sum()

    optimizer = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr=lr, weight_decay=WEIGHT_DECAY)
    loss_function = nn.BCEWithLogitsLoss()
    iterations = math.ceil(len(windows)/BATCH_SIZE)
    for epoch in range(epochs):
        net.train()
        t, losses = time(), []
        for i in range(iterations):
            e = epoch + i/iterations
            factor = e/WARMUP_EPOCHS if e < WARMUP_EPOCHS else 0.5*(1 + math.cos(math.pi*(e - WARMUP_EPOCHS)/(epochs - WARMUP_EPOCHS)))
            for group in optimizer.param_groups:
                group["lr"] = lr*factor
            x, y = training_batch(net, ecgs, masks, windows, p)
            loss = loss_function(net(x.to(device)), y.to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 13)
            optimizer.step()
            losses.append(loss.detach())
        loss = torch.stack(losses).mean().item()
        assert math.isfinite(loss)
        if epoch % 5 == 4 or epoch == epochs - 1:
            log(f"  epoch {epoch} train_loss {loss:.4f} ({time() - t:.1f} s per epoch)")
    return net


def quick_scores(logits, true):
    pred = logits_to_labels(logits).numpy()
    f1 = f1_per_class((pred & true).sum(0), (pred & ~true).sum(0), (~pred & true).sum(0))
    ap = [average_precision_score(true[:, c], logits[:, c].numpy()) for c in range(len(CLASSES)) if true[:, c].any()]
    return float(np.nanmean(f1)), float(np.mean(ap))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained ECG model on the Stanford dataset")
    parser.add_argument("--model", choices=["jepa", "stmem", "ecgfounder", "ecgfm"], required=True)
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--pretrained", default="./new_weights/pretrained", help="folder with ECG_JEPA/, ST-MEM/ and fairseq-signals/ (git repositories) and the weights ejepa_multiblock.pth, ejepa_random.pth, st_mem_encoder.pth, 1_lead_ECGFounder.pth and ecg_fm_pretrained.pt")
    parser.add_argument("--output-folder", default="./new_weights/stanford")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, help="use this learning rate instead of selecting the settings")
    parser.add_argument("--scale", choices=["mV", "fixed"], default="fixed", help="ECG-JEPA input if --learning-rate is given: signal in mV, or every window scaled to the typical strength of lead II in mV")
    parser.add_argument("--selection-only", action="store_true", help="stop after the selection of the settings, without using the held out patients")
    parser.add_argument("--final-only", action="store_true", help="with --learning-rate: skip the selection run, only train and test the final network")
    args = parser.parse_args()
    if args.final_only and args.learning_rate is None:
        parser.error("--final-only requires --learning-rate")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    maybe_mkdir_p(args.output_folder)

    def log(*message):
        line = f"{datetime.now():%H:%M:%S} " + " ".join(str(m) for m in message)
        print(line, flush=True)
        with open(join(args.output_folder, f"finetune_{args.model}.log"), "a") as f:
            f.write(line + "\n")

    records, ecgs, masks = load_stanford(args.folder)
    network = {"jepa": JEPA, "stmem": STMEM, "ecgfounder": ECGFounder, "ecgfm": ECGFM}[args.model]
    ecgs = network.preprocess(ecgs)
    split = make_split(get_labels(masks).reshape(-1, 3, len(CLASSES)))
    train, held_out = split["train"], np.sort(np.concatenate([split["val"], split["test"]]))
    with open(join(args.output_folder, "split.json")) as f:
        assert json.load(f)["held_out"] == [records[i] for i in held_out], "not the split of the ResNet"

    #inner split of the training patients, for the selection of the settings
    inner = stratified_choice(get_labels(masks[train]).reshape(-1, 3, len(CLASSES)), round(0.7*len(train)), np.random.default_rng(1))
    inner_train, inner_val = train[inner], np.delete(train, inner)
    log(f"=== {args.model}: {len(train)} training patients (selection: {len(inner_train)} + {len(inner_val)}), {len(held_out)} held out")

    results = []

    def select(**config):
        if args.final_only: #settings were selected in an earlier run
            results.append((None, None, config))
            return
        net_config = {k: v for k, v in config.items() if k != "lr"}
        net = finetune(lambda: build(**net_config), config["lr"], ecgs[inner_train], masks[inner_train], device, log, args.epochs)
        f1, ap = quick_scores(predict(net, ecgs[inner_val], device), get_labels(masks[inner_val]))
        results.append((ap, f1, config))
        log(f"selection {config}: mean AP {ap*100:.1f}%, mean F1 {f1*100:.1f}%")

    if args.model == "jepa":
        build = lambda **config: network(args.pretrained, **config)
        if args.learning_rate is not None:
            select(lr=args.learning_rate, weights="multiblock", scale=args.scale)
        else:
            for lr in LEARNING_RATES:
                select(lr=lr, weights="multiblock", scale="mV")
            best = max(results, key=lambda r: r[0])[2]
            select(**{**best, "scale": "fixed"})
            best = max(results, key=lambda r: r[0])[2]
            select(**{**best, "weights": "random"})
    else:
        build = lambda **config: network(args.pretrained)
        for lr in LEARNING_RATES if args.learning_rate is None else [args.learning_rate]:
            select(lr=lr)

    #average precision instead of F1: does not depend on the threshold, less noisy for the rare classes
    best = max(results, key=lambda r: r[0])[2]
    log("selected:", best)
    if args.selection_only:
        sys.exit()
    net = finetune(lambda: build(**{k: v for k, v in best.items() if k != "lr"}), best["lr"], ecgs[train], masks[train], device, log, args.epochs)
    torch.save({"network_weights": net.state_dict(), "config": best}, join(args.output_folder, f"{args.model}_finetuned.pth"))
    report(predict(net, ecgs[held_out], device), get_labels(masks[held_out]), [records[i] for i in held_out], f"70-30_{args.model}",
           args.output_folder, log, {"config": best, "epochs": args.epochs, "selection": [{"mean_ap": a, "mean_f1": f, **c} for a, f, c in results]})
