import numpy as np
import os
import neurokit2 as nk 
import scipy.signal as sps
import torch

import scipy.signal as sps

from aladin import ALADIN
from aladin.utils.benchmark_utils import Data, Model, DelineationBenchmark, PerArrhythmiaBenchmark
from aladin.core import Record, RecordCollection
from aladin.utils.martinez_v2 import QRSdelineation
import psutil
import skimage
import dill

import argparse
import gc
import math

# sak (Jimenez-Perez et al.) still uses matplotlib.cm.get_cmap, removed in matplotlib 3.9
import matplotlib
import matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):
    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap

import sak
import sak.signal.wavelet
import sak.data.augmentation
import sak.data.preprocessing
import sak.visualization.signal
import sak.torch.nn
import sak.torch.train
import sak.torch.data
import sak.torch.models
import sak.torch.models.lego
import sak.torch.models.variational
import sak.torch.models.classification

import faulthandler
faulthandler.enable()


def monitor_memory():
    process = psutil.Process(os.getpid())
    print(f"Memory usage: {process.memory_info().rss / 1024**2:.2f} MB")

class ALADINModel(Model):
    def __init__(self, modelpaths=[], batch_size=None):
        super().__init__()
        self.batch_size = batch_size  # records per segmentation batch in predict_batch (None: all at once)
        self.output_binary = True
        self.name = "ALADIN"
        self.savelogits = False
        self.modelpaths = modelpaths
        self.predict_abnorm = True

        self.aladin = ALADIN(modelpaths=modelpaths)

    def predict(self, sig, fs, meta=None, preprocess=False): 
        
        #monitor_memory()
        recordname = str(meta["record"]).replace("/", "_")

        record = Record({"II": sig}, fs, "bench", recordname)
        self.aladin.segmenter.segment(record)
        
        p_hat = record.delineations.p.binary
        qrs_hat = record.delineations.qrs.binary
        qrs_abnorm_hat = record.delineations.abnormal_qrs.binary
        t_hat = record.delineations.t.binary
        hasafib = record.delineations.afib.binary

        del record

        return p_hat, qrs_hat, qrs_abnorm_hat, t_hat, hasafib
    
    def predict_batch(self, data):
        """
        Predicts the delineation for a batch of data.
        """
        results = {}
        recordnames = list(data.keys())
        # Records are segmented independently, so chunking only limits peak memory
        # (all 2,399 RDB records at once does not fit in 26 GB of RAM).
        batch_size = self.batch_size or len(recordnames)

        for start in range(0, len(recordnames), batch_size):
            chunk = recordnames[start:start+batch_size]
            if batch_size < len(recordnames):
                print(f"Segmenting records {start+1}-{start+len(chunk)} of {len(recordnames)}")
            records = []
            for recordname in chunk:
                record = data[recordname]
                sig = record["signal"]
                fs = record["fs"]
                records.append(Record({"II": sig}, fs, "bench", recordname))

            recordCollection = RecordCollection(records)
            recordCollection.preprocess()
            self.aladin.segmenter.batch(records)

            for record in records:

                results[record.recordname] = {
                    "p": record.delineations.p.binary,
                    "qrs": record.delineations.qrs.binary,
                    "qrs_abnorm": record.delineations.abnormal_qrs.binary,
                    "t": record.delineations.t.binary,
                    "hasafib": record.delineations.afib.binary
                }

            del records, recordCollection
            gc.collect()

        return results

class Martinez(Model):
        
        def __init__(self):
            super().__init__()
            self.name = "martinez"
            self.savelogits = False
            self.predict_abnorm = False
            self.output_binary = False
    
        def predict(self, sig, fs, meta=None, preprocess=False):
            
            ms200 = int(0.2 * fs)
            ms600 = int(0.6 * fs)
            ms200 = ms200 if ms200 % 2 == 1 else ms200 + 1
            ms600 = ms600 if ms600 % 2 == 1 else ms600 + 1
            baseline = sps.medfilt(sps.medfilt(sig, ms200), ms600)
            signal = sig - baseline

            b, a = sps.butter(3, 40/(fs/2), btype='lowpass')
            sig = sps.filtfilt(b, a, signal)
            sig -= np.mean(sig)
            sig /= np.std(sig)

            rpeaks, _ = QRSdelineation(sig, fs)

            if len(rpeaks) > 3:
                #get nearest power of 2
                po2 = 2**int(np.ceil(np.log2(len(sig))))
                sig = np.pad(sig, (0, po2-len(sig)), 'constant')
                _, waves = nk.ecg_delineate(sig, rpeaks, sampling_rate=fs)
                
                p_on = np.array(waves["ECG_P_Onsets"])
                p_off = np.array(waves["ECG_P_Offsets"])
                qrs_on = np.array(waves["ECG_R_Onsets"])
                qrs_off = np.array(waves["ECG_R_Offsets"])
                t_on = np.array(waves["ECG_T_Onsets"])
                t_off = np.array(waves["ECG_T_Offsets"])

            else:
                p_on = np.array([])
                p_off = np.array([])
                qrs_on = np.array([])
                qrs_off = np.array([])
                t_on = np.array([])
                t_off = np.array([])

            #zip p_on and p_off to get the regions
            p = np.array(list(zip(p_on, p_off)))
            qrs = np.array(list(zip(qrs_on, qrs_off)))
            t = np.array(list(zip(t_on, t_off)))

            p = p[~np.isnan(p).any(axis=1)] if len(p) > 0 else np.array([])
            qrs = qrs[~np.isnan(qrs).any(axis=1)] if len(qrs) > 0 else np.array([])
            t = t[~np.isnan(t).any(axis=1)] if len(t) > 0 else np.array([])

            return p, qrs, t

class DelineatorSwitchAndCompose(Model):
     
    def __init__(self, out_of_fold=False):
        """out_of_fold: predict each record that appears in one of the cross-validation folds (e.g. LUDB) with only the
        fold model that did not train on it, instead of the 5-model ensemble. Records without a fold get the ensemble."""
        super().__init__()
        self.output_binary = True
        self.out_of_fold = out_of_fold
        self.name = 'DelineatorSwitchAndCompose' + ('_OOF' if out_of_fold else '')
        self.records_without_fold = []
        self.savelogits = False
        self.basedir = "./DelineatorSwitchAndCompose"
        self.predict_abnorm = False

        self.valid_folds = sak.load_data(os.path.join(self.basedir,'TrainedModels',"v0",'validation_files.csv'),dtype=None)
        self.fold_of_file = {fname: k for k in self.valid_folds for fname in self.valid_folds[k]}

        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        #########################################################################
        # Load models
        self.models = {}

    def predict_mask(self, signal, N, stride, model, thr_dice, batch_size = 16):
        # Data structure for computing the segmentation
        windowed_signal = skimage.util.view_as_windows(signal,(N,1),(stride,1))

        # Flat batch shape
        new_shape = (windowed_signal.shape[0]*windowed_signal.shape[1],*windowed_signal.shape[2:])
        windowed_signal = np.reshape(windowed_signal,new_shape)

        # Exchange channel position
        windowed_signal = np.swapaxes(windowed_signal,1,2)

        # Output structures
        windowed_mask = np.zeros((windowed_signal.shape[0],3,windowed_signal.shape[-1]),dtype=float)
        
        # Compute segmentation for all leads independently
        with torch.no_grad():
            for i in range(0,windowed_signal.shape[0],batch_size):
                inputs = {"x": torch.tensor(windowed_signal[i:i+batch_size]).to(self.device).float()}
                windowed_mask[i:i+batch_size] = model.to(self.device)(inputs)["sigmoid"].cpu().detach().numpy() > thr_dice

        # Retrieve mask as 1D
        counter = np.zeros((signal.shape[0]), dtype=int)
        segmentation = np.zeros((3,signal.shape[0]))

        for i in range(windowed_mask.shape[0]):
            counter[i*stride:i*stride+N] += 1
            segmentation[:,i*stride:i*stride+N] += windowed_mask[i]
        segmentation = (segmentation/counter).astype(int)

        return segmentation

    def predict(self, signal, fs, meta=None, preprocess=False):

        window_size = 2**11
        stride = 128
        thr_dice = 0.8
        ptg_voting = 0.5
        target_fs = 250.
        batch_size = 16
        use_morph = False

        oldoldlength = signal.shape[0]
        oldsignal = signal
        signal = self.resize_signal(signal, int(signal.shape[0]*500/fs))
        fs = 500

        down_factor = int(fs/250.)
        signal = sps.decimate(signal,down_factor,axis=0)
        
        # Filter signal
        signal = sps.filtfilt(*sps.butter(4, 75.0/250.,  'low'),signal.T).T

        # Compute moving operation for matching amplitude criteria to development set
        ampl = np.median(sak.signal.moving_lambda(signal,200,lambda x: np.max(x,axis=0)-np.min(x,axis=0)),axis=0)

        signal = np.expand_dims(signal,1)
        oldlength = signal.shape[0]

        # Normalize and pad signal for inputing in algorithm
        if signal.shape[0] < window_size:
            signal = np.pad(signal,((0,math.ceil(signal.shape[0]/window_size)*window_size-signal.shape[0]),(0,0)),mode='edge')
        if (signal.shape[0]-window_size)%stride != 0:
            signal = np.pad(signal,((0,math.ceil((signal.shape[0]-window_size)/stride)*stride-(signal.shape[0]%window_size)),(0,0)),mode='edge')
        
        # Correct amplitudes
        signal = signal/ampl
        
        # Obtain segmentation
        models = self.models
        if self.out_of_fold and meta is not None:
            recordname = str(meta.get("record", "")).split("/")[-1]
            fold = self.fold_of_file.get(recordname)
            if fold in self.models:
                models = {fold: self.models[fold]}
            else:
                self.records_without_fold.append(recordname)
                print(f"WARNING: record {recordname} is in no validation fold; using the {len(self.models)}-model ensemble")
        segmentation = np.zeros((signal.shape[1],3,signal.shape[0]),dtype=int)
        for l,lead in enumerate(signal.T):
            sig = lead[:,None]
            for j,fold in enumerate(models):
                m = models[fold]
                segmentation[l,...] += self.predict_mask(sig, window_size, stride, m, thr_dice, batch_size)

        # majority vote (3 of 5 folds); a single out-of-fold model decides on its own
        segmentation = (segmentation >= (1 if len(models) == 1 else 3))

        # Morphological operations
        if use_morph:
            p                   = cv2.morphologyEx(segmentation[0,0,:].astype('float32'), cv2.MORPH_CLOSE, np.ones((5,))).squeeze()
            qrs                 = cv2.morphologyEx(segmentation[0,1,:].astype('float32'), cv2.MORPH_CLOSE, np.ones((5,))).squeeze()
            t                   = cv2.morphologyEx(segmentation[0,2,:].astype('float32'), cv2.MORPH_CLOSE, np.ones((5,))).squeeze()
            segmentation[0,0,:] = cv2.morphologyEx(p,   cv2.MORPH_OPEN,  np.ones((5,))).squeeze().astype(bool)
            segmentation[0,1,:] = cv2.morphologyEx(qrs, cv2.MORPH_OPEN,  np.ones((5,))).squeeze().astype(bool)
            segmentation[0,2,:] = cv2.morphologyEx(t,   cv2.MORPH_OPEN,  np.ones((5,))).squeeze().astype(bool)

        p = np.array(segmentation[0,0,:], dtype=int)[:oldlength]
        qrs = np.array(segmentation[0,1,:], dtype=int)[:oldlength]
        t = np.array(segmentation[0,2,:], dtype=int)[:oldlength]

        p = np.array(self.resize_signal(p, oldoldlength), dtype=int)
        qrs = np.array(self.resize_signal(qrs, oldoldlength), dtype=int)
        t = np.array(self.resize_signal(t, oldoldlength), dtype=int)
        #self.visualize(oldsignal, p, qrs, t, fs)

        return p, qrs, t

    def load_checkpoint(self, file):
        # The model_best.model files are dill pickles that embed the model's Python bytecode,
        # which breaks on newer Python versions (e.g. 3.14). Rebuild the architecture with the
        # installed sak from the training config and only take the (best-epoch) weights from them.
        import json
        with open(os.path.join(self.basedir,'TrainedModels',"v0",'WNet5LevelsSelfAttentionConvDiceOnly.json')) as f:
            model_config = json.load(f)["model"]
        for i in range(5):
            path = os.path.join(self.basedir,'TrainedModels',"v0",'fold_{}'.format(i+1),'model_best.model')
            if os.path.isfile(path):
                state_dict = torch.load(path,pickle_module=dill,map_location='cpu').state_dict()
                model = sak.from_dict(model_config).float()
                model.load_state_dict(state_dict, strict=True)
                self.models['fold_{}'.format(i+1)] = model.to(self.device).eval()
            else:
                print("File for fold {} not found. Continuing...".format(i+1))

    def visualize(self, signal, p, qrs, t, fs):
        plt.figure(figsize=(15, 5))
        plt.plot(signal)
        plt.plot(p)
        plt.plot(qrs)
        plt.plot(t)

        plt.savefig('ecg.png')

class SemiSegECG(Model):
    """
    Wrapper around the SemiSegECG delineation models (Park et al., CIKM 2025,
    https://github.com/vuno/semi-seg-ecg, Apache-2.0). Uses the released
    cross-domain checkpoints (trained on LUDB, QTDB, ISP and Zhejiang + PTB-XL unlabeled).

    The repository is expected at ./semi-seg-ecg (see benchmark/Dockerfile); the checkpoint
    is read from ./semi-seg-ecg/checkpoints/<backbone>_<algorithm>.pth and downloaded from
    the authors' Google Drive when missing.

    Input pipeline mirrors the original: lead II, resampled to 250 Hz, 0.67-40 Hz
    5th order zero-phase Butterworth, per-window standardisation, 2500-sample (10 s)
    windows. Output classes: 0 background, 1 P, 2 QRS, 3 T.
    """

    FS = 250
    WINDOW = 2500

    # Google Drive file ids of the released cross-domain checkpoints (README of vuno/semi-seg-ecg)
    CHECKPOINT_IDS = {
        "resnet18_scratch": "1uGO-YHayjO4bWRnK4MzT0CMgaoUOgHB0",
        "resnet18_mean_teacher": "1PunUIEsGjffxSipyE5QDGu5HYeIP7E9F",
        "resnet18_fixmatch": "1AuEBaNzm7z100VZBztPcknRY8rKdeSg4",
        "resnet18_cps": "1pey2eB6jw55opMlcKiMtPLZaNuFdYO3d",
        "resnet18_reco": "1GBCTzRu3NSkWfzrwH6oNjCogjhkoPQzS",
        "resnet18_stpp": "108AnHQwSCrkrgbqwfLoGCbBXV7Jzh17G",
        "vit_tiny_scratch": "15XwxdlwpK9ldJJA8B44oYE2uXfZk3Hj6",
        "vit_tiny_mean_teacher": "1RxOu4i8UIHLJDZehRI-tjtfuJFhJBE7D",
        "vit_tiny_fixmatch": "1kZ3boW1xQv7ZZABsfzit-zlO27LtlOzx",
        "vit_tiny_cps": "1g_Yo0BdU_Y1ABtFjhHDTrL9TDFJbmhcd",
        "vit_tiny_reco": "1NB1J-6HrG8k5gG7PB_k0hdSiV73F-U9b",
        "vit_tiny_stpp": "16nF9okPSkd8tTnHiwbrNZrBjZkP6x2eH",
    }

    def __init__(self, backbone="resnet18", algorithm="fixmatch", basedir="./semi-seg-ecg"):
        super().__init__()
        import sys
        import yaml

        self.output_binary = True
        self.name = f"SemiSegECG_{backbone}_{algorithm}"
        self.savelogits = False
        self.predict_abnorm = False
        self.basedir = basedir
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        srcdir = os.path.join(basedir, "src")
        if srcdir not in sys.path:
            sys.path.insert(0, srcdir)
        import models.backbones as ssbackbones
        import models.decode_heads as ssdecode_heads
        from models.encoder_decoder import EncoderDecoder

        with open(os.path.join(basedir, "configs", "base", backbone, algorithm+".yaml"), "r") as f:
            config = yaml.safe_load(f)

        backbone_name, backbone_kwargs = list(config["backbone"].items())[0]
        decoder_name, decoder_kwargs = list(config["decode_head"].items())[0]
        backbone_kwargs = dict(backbone_kwargs)
        backbone_kwargs.pop("fp16_enabled", None)  # inference runs in fp32
        self.model = EncoderDecoder(
            backbone=ssbackbones.__dict__[backbone_name](**backbone_kwargs),
            decode_head=ssdecode_heads.__dict__[decoder_name](**decoder_kwargs),
            decode_head_loss=torch.nn.CrossEntropyLoss(),
            use_latent_projection=config.get("use_latent_projection", False),
            projection_in_dim=config.get("projection_in_dim", None),
            projection_out_dim=config.get("projection_out_dim", None),
        )

        checkpoint = os.path.join(basedir, "checkpoints", f"{backbone}_{algorithm}.pth")
        if not os.path.isfile(checkpoint):
            import gdown
            os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
            gdown.download(id=self.CHECKPOINT_IDS[f"{backbone}_{algorithm}"], output=checkpoint, quiet=False)
        # the released checkpoints are full training snapshots (pickled), from the authors' Google Drive
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("auxiliary_head")}
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()

        self.sos_hp = sps.butter(5, 0.67, btype="highpass", fs=self.FS, output="sos")
        self.sos_lp = sps.butter(5, 40, btype="lowpass", fs=self.FS, output="sos")

    def predict(self, sig, fs, meta=None, preprocess=False):
        sig = np.nan_to_num(np.asarray(sig, dtype=float))
        length = len(sig)

        # resample to 250 Hz (Fourier, as in the original pipeline) and filter
        n = int(round(length*self.FS/fs))
        x = sps.resample(sig, n)
        x = sps.sosfiltfilt(self.sos_hp, x)
        x = sps.sosfiltfilt(self.sos_lp, x)

        # split into 10 s windows; the last window is aligned to the end of the signal
        if n < self.WINDOW:
            x = np.pad(x, (0, self.WINDOW-n), mode="reflect" if n > self.WINDOW-n else "edge")
        starts = list(range(0, max(len(x)-self.WINDOW, 0)+1, self.WINDOW))
        if starts[-1]+self.WINDOW < len(x):
            starts.append(len(x)-self.WINDOW)

        windows = []
        for st in starts:
            w = x[st:st+self.WINDOW]
            windows.append((w-np.mean(w))/(np.std(w)+1e-8))
        windows = torch.tensor(np.stack(windows)[:, None, :], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            probs = torch.softmax(self.model(windows, return_loss=False)["seg_logits"], dim=1).cpu().numpy()

        acc = np.zeros((4, len(x)))
        cnt = np.zeros(len(x))
        for st, prob in zip(starts, probs):
            acc[:, st:st+self.WINDOW] += prob
            cnt[st:st+self.WINDOW] += 1
        labels = np.argmax(acc/np.maximum(cnt, 1), axis=0)[:n]

        # back to the original sampling rate (nearest neighbour)
        idx = np.minimum(np.round(np.arange(length)*n/length).astype(int), n-1)
        labels = labels[idx]

        return (labels == 1).astype(int), (labels == 2).astype(int), (labels == 3).astype(int)

class OpenECG(Model):
    """
    Wrapper around the OpenECG layered codec (VitalDB / SNUH, https://github.com/vitaldb/openecg,
    Apache-2.0), installed from PyPI (openecg==0.14.0). Uses the frame head of the bundled
    codec_v7 checkpoint (other / P / QRS / T per sample). The frame head comes from codec_v6 and
    was trained on LUDB, QTDB and ISP wave annotations only, so LUDB results are not out-of-sample.

    Input pipeline mirrors the training cache (scripts/build_real_multilayer_cache.py): single lead,
    resampled to 500 Hz without filtering, rank-normalised per 10 s (5000-sample) window. The model
    accepts at most 512 patches (5120 samples), so longer signals are split into 10 s windows, the
    last one aligned to the end of the signal, and overlapping softmax outputs are averaged.
    """

    FS = 500
    WINDOW = 5000
    SHA256 = {"codec_v7": "762de655366e6d5a58e03257a8874532b21734611a828e14581ae691a7d9366c"}

    def __init__(self, version="codec_v7"):
        super().__init__()
        import hashlib
        import openecg
        from openecg.layered import load_codec
        from openecg.dsp import rank_normalize

        self.output_binary = True
        self.name = f"OpenECG_{version}"
        self.savelogits = False
        self.predict_abnorm = False
        self.rank_normalize = rank_normalize
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        ckpt = os.path.join(os.path.dirname(openecg.__file__), "models", f"{version}.pt")
        # load_codec unpickles the checkpoint, so check it is the published file first
        with open(ckpt, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if version in self.SHA256 and digest != self.SHA256[version]:
            raise RuntimeError(f"{ckpt} has sha256 {digest}, expected {self.SHA256[version]}")
        self.model = load_codec(ckpt, device=str(self.device)).eval()
        self.patch = int(getattr(self.model, "patch_size", 10) or 1)

    def predict(self, sig, fs, meta=None, preprocess=False):
        sig = np.nan_to_num(np.asarray(sig, dtype=float))
        length = len(sig)

        n = int(round(length*self.FS/fs))
        x = sig if n == length else sps.resample(sig, n)

        starts = list(range(0, max(n-self.WINDOW, 0)+1, self.WINDOW))
        if starts[-1]+self.WINDOW < n:
            starts.append(n-self.WINDOW)

        acc = np.zeros((4, n))
        cnt = np.zeros(n)
        lead = torch.tensor([0], dtype=torch.long, device=self.device)
        for st in starts:
            w = np.asarray(self.rank_normalize(x[st:st+self.WINDOW].astype(np.float32)), dtype=np.float32)
            m = len(w)
            if m % self.patch:
                w = np.concatenate([w, np.zeros(self.patch - m % self.patch, np.float32)])
            with torch.no_grad():
                frame = self.model(torch.from_numpy(w)[None].to(self.device), lead)[0]
            prob = torch.softmax(frame[0], dim=-1).cpu().numpy()[:m].T
            acc[:, st:st+m] += prob
            cnt[st:st+m] += 1
        labels = np.argmax(acc/np.maximum(cnt, 1), axis=0)

        # back to the original sampling rate (nearest neighbour)
        idx = np.minimum(np.round(np.arange(length)*n/length).astype(int), n-1)
        labels = labels[idx]

        return (labels == 1).astype(int), (labels == 2).astype(int), (labels == 3).astype(int)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Run benchmark')
    parser.add_argument('--method', type=str, help='ALADIN, Martinez, Jiminez, SemiSegECG or OpenECG', required=True)
    parser.add_argument('--openecg-version', type=str, default='codec_v7', help='OpenECG checkpoint bundled with the openecg package (codec_v7, codec_v6)')
    parser.add_argument('--semiseg-backbone', type=str, default='resnet18', help='SemiSegECG backbone (resnet18, vit_tiny)')
    parser.add_argument('--semiseg-algorithm', type=str, default='fixmatch', help='SemiSegECG checkpoint (scratch, mean_teacher, fixmatch, cps, reco, stpp)')
    parser.add_argument('--dataset', type=str, help='Dataset used to benchmark (VAL, RDB, LUDB)', required=True)
    parser.add_argument('--perarrhythmia', action='store_true', help='Run per arrhythmia benchmark')
    parser.add_argument('--jimenez-out-of-fold', action='store_true', help='Jiminez: predict records from its cross-validation folds (LUDB) with only the fold model that did not train on them')
    parser.add_argument('--batch-size', type=int, default=None, help='ALADIN: number of records segmented per batch (default: all at once)')
    parser.add_argument('--exclude', type=str, default="auto", help='File with record ids to leave out of the dataset (one per line). '
                        'Default for RDB: benchmark/RDB_exclude_aladin_training.txt (records whose Chapman recording is in the ALADIN training data)')
    parser.add_argument('--no-exclude', action='store_true', help='Use all records of the dataset')
    #modelpaths is a list of strings
    parser.add_argument('--modelpaths', nargs='+', help='Paths to the models used in the benchmark', required=False, default="auto")

    args = parser.parse_args()
    method = args.method
    dataset = args.dataset
    models = args.modelpaths
    perarrhythmia = args.perarrhythmia

    resultsfolder = os.environ.get('benchmark_results')
    datafolder = os.environ.get('benchmark_data')

    if resultsfolder is None:
        print("ERROR: Please set the environment variable benchmark_results to the folder where you want to save the results")
        exit(1)
    if datafolder is None:
        print("ERROR: Please set the environment variable benchmark_data to the folder where the data is located")
        exit(1)

    if method == "ALADIN":
        model = ALADINModel(modelpaths=models, batch_size=args.batch_size)
    elif method == "Martinez":
        model = Martinez()
    elif method == "Jiminez":
        model = DelineatorSwitchAndCompose(out_of_fold=args.jimenez_out_of_fold)
        model.load_checkpoint('')
    elif method == "SemiSegECG":
        model = SemiSegECG(backbone=args.semiseg_backbone, algorithm=args.semiseg_algorithm)
    elif method == "OpenECG":
        model = OpenECG(version=args.openecg_version)
    else:
        print("ERROR: Please select a valid method (ALADIN, Martinez, Jiminez, SemiSegECG, OpenECG)")
        exit(1)

    DEFAULT_EXCLUDE = {"RDB": os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark", "RDB_exclude_aladin_training.txt")}
    exclude = None if args.no_exclude else (DEFAULT_EXCLUDE.get(dataset) if args.exclude == "auto" else args.exclude)
    if exclude is not None and not os.path.exists(exclude):
        print(f"ERROR: exclusion file {exclude} not found (use --no-exclude to use all records)")
        exit(1)

    if dataset == "VAL":
        data = Data("VAL", "", exclude=exclude)
    elif dataset == "RDB":
        data = Data("RDB", "", exclude=exclude)
    elif dataset == "LUDB":
        data = Data("LUDB", "", exclude=exclude)
    else:
        print("ERROR: Please select a valid dataset (VAL, RDB, LUDB)")
        exit(1)

    if not os.path.exists(resultsfolder+"/delineation"):
        os.makedirs(resultsfolder+"/delineation")
    
    if perarrhythmia:
        #Per arrhythmia benchmarks
        experiment = PerArrhythmiaBenchmark(data, model, trim=1)
    else:
        #Overall benchmark
        experiment = DelineationBenchmark(data, model, trim=1)

    if method != "ALADIN":
        experiment.run()
    else:
        experiment.run_batch()
