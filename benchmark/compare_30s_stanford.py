"""
Compare all models on the complete 30 s recordings of the held out Stanford patients. ALADIN analysed the complete
recording. Transformers trained with crops of up to 30 s see the complete recording at once. For all other networks the
maximum over the 3 windows of 10 s is used. A rhythm of at least 1 s in the recording is a label.
Run from the root of the repository: python benchmark/compare_30s_stanford.py
"""
import json

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import isfile, join

from logit_transformer_stanford import compare, decide, f1_scores, logic_engine, other_models, recording_labels, window_labels
from train_stanford import CLASSES, load_stanford

FOLDER = "./new_weights/stanford"
CACHE = "./new_weights/stanford_aladin_cache/aladin_stanford_to_dict.pkl"
TRANSFORMERS = {"Logit transf.": "logit_transformer", "Logit crops": "logit_transformer_crops", "Beat transf.": "beat_transformer", "Beat crops+search": "beat_transformer_crops_search"}

if __name__ == "__main__":
    records, _, masks = load_stanford("./data/STANFORD")
    with open(join(FOLDER, "split.json")) as f:
        names = json.load(f)["held_out"]
    saved = {}
    for name, folder in TRANSFORMERS.items():
        if isfile(join(FOLDER, folder, "results.json")):
            with open(join(FOLDER, folder, "results.json")) as f:
                saved[name] = json.load(f)
            assert saved[name]["classes"] == CLASSES
            names = saved[name]["records"] #same patients, in the order of the results
    masks = masks[[records.index(r) for r in names]]
    true, true10 = recording_labels(masks), window_labels(masks)
    highest = lambda s: np.asarray(s).reshape(-1, 3, len(CLASSES)).max(1)

    models = {"ALADIN": (logic_engine(CACHE, names, complete=True), None)}
    models.update({m: (highest(p), highest(s)) for m, (p, s) in other_models(FOLDER, names, true10).items()})
    seeds = {}
    for name, r in saved.items():
        assert r["records"] == names
        outputs = [np.array(o) for o in r["logits_30s_per_seed"]] if "logits_30s_per_seed" in r else [highest(o) for o in r["logits_per_seed"]]
        #as for the windows: a recording without any score above the threshold gets the highest class. Pooled decisions are the union of the windows
        decisions = [decide(o) for o in outputs] if "logits_30s_per_seed" in r else [highest(decide(np.array(o))) for o in r["logits_per_seed"]]
        models[name] = (decisions[0], outputs[0])
        seeds[name] = [float(np.nanmean(f1_scores(d, true))) for d in decisions]
    results = compare(models, true, per_patient=1)
    for name, f1 in seeds.items():
        print(f"{name}: mean F1 per seed {np.round(np.array(f1)*100, 1)}, average {np.mean(f1)*100:.1f}")
        results[name]["f1_per_seed"] = f1
    with open(join(FOLDER, "comparison_30s.json"), "w") as f:
        json.dump({"classes": CLASSES, "records": names, "models": results}, f, indent=1)
