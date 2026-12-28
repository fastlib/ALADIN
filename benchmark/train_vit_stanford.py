"""
Train a ViT-Tiny (12 layers, 3 heads, width 192) from scratch on the Stanford dataset, as a supervised baseline next to the ResNet.
The image patches are replaced by patches of 100 ms of one lead: 100 tokens for a window of 10 s, plus a class token.

Split, windows of 10 s, labels, sampling, augmentation and loss are those of train_stanford.py, and so is the amount of training
(100 epochs of 25 batches of 64 windows). As for the pretrained networks in finetune_stanford.py, the learning rate is the one
with the highest mean average precision on 30% of the training patients. The final network is trained on all training
patients, with a number of epochs that is fixed beforehand, and tested once on the held out patients.

Run from the root of the repository: python benchmark/train_vit_stanford.py
"""
import argparse
import json
import math
from datetime import datetime

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from timm.models.vision_transformer import Block
from torch import nn

import finetune_stanford as ft
from train_stanford import CLASSES, FS, load_stanford, make_split, report, stratified_choice

LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3]
SAMPLES = 100*25*64 #as the ResNet


class ViTTiny(nn.Module):
    fs = FS
    length = 10*FS
    crops = [0]
    scale = "standardised" #as the ResNet
    preprocess = staticmethod(lambda ecgs: ecgs)

    def __init__(self, folder=None, patch=20, dim=192, depth=12, heads=3, drop_path=0.1, dropout=0.0):
        super().__init__()
        self.embed = nn.Conv1d(1, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.position = nn.Parameter(torch.zeros(1, self.length//patch + 1, dim))
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_ratio=4, qkv_bias=True, proj_drop=dropout, drop_path=float(p)) for p in np.linspace(0, drop_path, depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, len(CLASSES))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        x = self.embed(x).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.position
        return self.head(self.norm(self.blocks(x))[:, 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a ViT-Tiny on the Stanford dataset")
    parser.add_argument("--folder", default="./data/STANFORD")
    parser.add_argument("--output-folder", default="./new_weights/stanford")
    parser.add_argument("--select", type=float, help="only try this learning rate on the validation patients and save its score")
    parser.add_argument("--smoke", type=int, help="number of epochs for a quick test, without saving")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    def log(*message):
        line = f"{datetime.now():%H:%M:%S} " + " ".join(str(m) for m in message)
        print(line, flush=True)
        if not args.smoke:
            with open(join(args.output_folder, f"train_vit{'' if args.select is None else f'_{args.select:g}'}.log"), "a") as f:
                f.write(line + "\n")

    records, ecgs, masks = load_stanford(args.folder)
    split = make_split(ft.get_labels(masks).reshape(-1, 3, len(CLASSES)))
    train, held_out = split["train"], np.sort(np.concatenate([split["val"], split["test"]]))
    with open(join(args.output_folder, "split.json")) as f:
        assert json.load(f)["held_out"] == [records[i] for i in held_out], "not the split of the ResNet"
    inner = stratified_choice(ft.get_labels(masks[train]).reshape(-1, 3, len(CLASSES)), round(0.7*len(train)), np.random.default_rng(1))
    inner_train, inner_val = train[inner], np.delete(train, inner) #the same validation patients as the pretrained networks

    ft.BATCH_SIZE = 64
    def fit(lr, idx):
        epochs = args.smoke or round(SAMPLES/ft.BATCH_SIZE/math.ceil(3*len(idx)/ft.BATCH_SIZE))
        ft.WARMUP_EPOCHS = max(1, round(0.1*epochs))
        log(f"learning rate {lr:g}: {len(idx)} patients, {epochs} epochs of {math.ceil(3*len(idx)/ft.BATCH_SIZE)} batches")
        return ft.finetune(ViTTiny, lr, ecgs[idx], masks[idx], device, log, epochs), epochs

    selection = lambda lr: join(args.output_folder, f"vit_selection_{lr:g}.json")
    if args.select is not None:
        net, _ = fit(args.select, inner_train)
        f1, ap = ft.quick_scores(ft.predict(net, ecgs[inner_val], device), ft.get_labels(masks[inner_val]))
        log(f"selection {args.select:g}: mean AP {ap*100:.1f}%, mean F1 {f1*100:.1f}%")
        if not args.smoke:
            with open(selection(args.select), "w") as f:
                json.dump({"lr": args.select, "mean_ap": ap, "mean_f1": f1}, f)
        raise SystemExit

    results = []
    for lr in LEARNING_RATES:
        with open(selection(lr)) as f: #run --select with every learning rate first
            results.append(json.load(f))
    best = max(results, key=lambda r: r["mean_ap"])
    log("selected:", best, "parameters:", sum(p.numel() for p in ViTTiny().parameters()))
    net, epochs = fit(best["lr"], train)
    torch.save({"network_weights": net.state_dict(), "config": {"lr": best["lr"]}}, join(args.output_folder, "vit_finetuned.pth"))
    report(ft.predict(net, ecgs[held_out], device), ft.get_labels(masks[held_out]), [records[i] for i in held_out], "70-30_vit", args.output_folder, log,
           {"config": {"lr": best["lr"]}, "epochs": epochs, "selection": results})
