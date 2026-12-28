"""
Move the checkpoints and cached outputs of the experiments (EXPERIMENTS.md) between computers. They are too large for Git;
checkpoints.json lists every file with its size and SHA-256. All paths are relative to the root of the repository.

python benchmark/checkpoints.py status                      what is missing here: files, external code and datasets
python benchmark/checkpoints.py status --hash               also compare the contents of the files
python benchmark/checkpoints.py code                        clone the external model code at the versions that were used
python benchmark/checkpoints.py download --repo USER/NAME   from a private Hugging Face dataset repository
python benchmark/checkpoints.py upload --repo USER/NAME     to that repository, which is created as private if needed
python benchmark/checkpoints.py manifest                    after new experiments: update checkpoints.json

With --groups, only these groups: pretrained (original weights of the foundation models), models (trained on Stanford),
caches (output of ALADIN, needed for the transformers and the scores of ALADIN) and resnet_active_learning.

The files contain other people's weights (ST-MEM: CC BY-NC 4.0) and signals derived from datasets with their own terms, so
upload refuses a public repository. Relabelled and private patient data (label_review, HannunNet_AL_*.pkl, the
MongoDB dump, ICENTIA) are never listed; copy those yourself if they are needed.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "benchmark", "checkpoints.json")
GROUPS = {
    "pretrained": ["new_weights/pretrained/*.pt", "new_weights/pretrained/*.pth", "new_weights/pretrained/*.yaml"],
    "models": ["new_weights/stanford/*.pth", "new_weights/stanford/*.json", "new_weights/stanford/*.log", "new_weights/stanford/ecgfounder_lr6e-4/*",
               "new_weights/stanford/*_transformer*/*"],
    "caches": ["new_weights/stanford_aladin_cache/*.*", "new_weights/alivecor/*.*", "new_weights/alivecor/aladin/*", "new_weights/noise_holter/*.*",
               "new_weights/noise_holter/aladin/*"],
    "resnet_active_learning": ["new_weights/HannunNet_checkpoint_best.pth"]}
CODE = {"ECG_JEPA": ("https://github.com/sehunfromdaegu/ECG_JEPA.git", "d937ad2c2c8a1e22856ce7e4a23a30f84a71217c"),
        "ST-MEM": ("https://github.com/bakqui/ST-MEM.git", "311c6446894dee4126db8d2520024e9f62cf1616"),
        "fairseq-signals": ("https://github.com/Jwoo5/fairseq-signals.git", "6ffdec72fcb3c42b162ccf98e3e0842ab75d9f7b")}
#pattern: (number of files, where to get it)
DATA = {"data/STANFORD/*.hea": (328, "the Stanford (iRhythm) test set, see benchmark.md"),
        "data/CINC/training2017/*.hea": (8528, "https://physionet.org/content/challenge-2017/1.0.0/ (training2017.zip)"),
        "data/noise-holter-database-a*/segments/*.hea": (6130, "the Noise Holter Database 1.0.0 on PhysioNet, unpacked in data/")}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make_manifest():
    files = {}
    for group, patterns in GROUPS.items():
        for path in sorted({p for pattern in patterns for p in glob.glob(os.path.join(ROOT, pattern)) if os.path.isfile(p)}):
            folder = os.path.dirname(path)
            #a search that is still running, or was interrupted
            if "_optuna" in os.path.basename(folder) and not os.path.exists(os.path.join(folder, "results.json")):
                continue
            files[os.path.relpath(path, ROOT).replace(os.sep, "/")] = {"group": group, "size": os.path.getsize(path), "sha256": sha256(path)}
    with open(MANIFEST, "w") as f:
        json.dump(files, f, indent=1)
    print(len(files), "files,", round(sum(v["size"] for v in files.values())/1e9, 2), "GB")


def check(files, use_hash):
    """Files that are missing or different"""
    wrong = []
    for path, v in files.items():
        full = os.path.join(ROOT, path)
        if not os.path.exists(full):
            wrong.append((path, "missing"))
        elif os.path.getsize(full) != v["size"] or (use_hash and sha256(full) != v["sha256"]):
            wrong.append((path, "different"))
    return wrong


def status(files, use_hash):
    wrong = check(files, use_hash)
    for group in GROUPS:
        paths = [p for p, v in files.items() if v["group"] == group]
        if paths:
            bad = [(p, why) for p, why in wrong if p in paths]
            print(f"{group}: {len(paths) - len(bad)} of {len(paths)} files, {sum(files[p]['size'] for p in paths)/1e9:.2f} GB")
            for p, why in bad[:10]:
                print("  ", why, p)
            if len(bad) > 10:
                print(f"   and {len(bad) - 10} more")
    complete = not wrong
    for name, (url, commit) in CODE.items():
        folder = os.path.join(ROOT, "new_weights", "pretrained", name)
        found = subprocess.run(["git", "-C", folder, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if os.path.isdir(os.path.join(folder, ".git")) else None
        print(f"code {name}:", "ok" if found == commit else "missing, see the command code" if found is None else f"other version ({found[:8]})")
        complete &= found == commit
    for pattern, (n, source) in DATA.items():
        found = len(glob.glob(os.path.join(ROOT, pattern)))
        print(f"data {pattern}:", "ok" if found == n else f"{found} of {n} recordings, get it from {source}")
        complete &= found == n
    return complete


def clone_code():
    for name, (url, commit) in CODE.items():
        folder = os.path.join(ROOT, "new_weights", "pretrained", name)
        if os.path.exists(folder):
            print(name, "exists already, not changed")
            continue
        subprocess.run(["git", "clone", "--quiet", url, folder], check=True)
        subprocess.run(["git", "-C", folder, "checkout", "--quiet", commit], check=True)
        print(name, commit[:8])


def download(files, repo):
    from huggingface_hub import hf_hub_download
    #files that are different are kept, they can be newer results
    for path, why in check(files, False):
        if why == "different":
            print("different from checkpoints.json, not overwritten:", path)
        else:
            hf_hub_download(repo, path, repo_type="dataset", local_dir=ROOT)
            assert sha256(os.path.join(ROOT, path)) == files[path]["sha256"], f"{path} is damaged or another version"


def upload(files, repo):
    from huggingface_hub import HfApi
    wrong = check(files, True)
    if wrong:
        sys.exit(f"{len(wrong)} files are missing or different, run manifest first: {wrong[:3]}")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        sys.exit(f"{repo} is public. These files must not be public, choose a private repository.")
    present = {f.rfilename for f in api.repo_info(repo, repo_type="dataset").siblings}
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=ROOT, allow_patterns=list(files), commit_message="Checkpoints and caches of the experiments")
    print(f"{len(files)} files are now in {repo} ({len(present)} before)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "code", "download", "upload", "manifest"])
    parser.add_argument("--repo", help="Hugging Face dataset repository; log in with: hf auth login")
    parser.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    parser.add_argument("--hash", action="store_true", help="status: also compare the contents")
    args = parser.parse_args()
    if args.command == "manifest":
        make_manifest()
    elif args.command == "code":
        clone_code()
    else:
        with open(MANIFEST) as f:
            files = {p: v for p, v in json.load(f).items() if v["group"] in args.groups}
        if args.command == "status":
            sys.exit(0 if status(files, args.hash) else 1)
        if not args.repo:
            parser.error("--repo is required")
        (download if args.command == "download" else upload)(files, args.repo)
