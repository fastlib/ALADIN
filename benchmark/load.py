import numpy as np
import pandas as pd
import pickle
import torch
from typing import Tuple, Union, List
import glob
import hashlib
import os
import wfdb
import json

import multiprocessing
from tqdm import tqdm
import scipy.signal as sps
from scipy.signal import butter, filtfilt

from dataloader import MongoDBDatasetGenerator

from batchgenerators.dataloading.data_loader import DataLoader


#input of the ResNet: 10 s at the sampling frequency of the database
SEGMENT_FS = 204.8
SEGMENT_LENGTH = 2048


def augment_ecg(ecg, fs, max_shift=1.0):
    """
    Random augmentation of a normalised single-lead ECG. The heart rate, polarity and wave order are left intact, as
    these determine the rhythm label. The added noise is mild, so that it does not turn a window into class NOISE.
    """
    t = np.arange(len(ecg))/fs
    ecg = ecg.copy()

    #slow amplitude modulation (e.g. breathing)
    if np.random.random() < 0.5:
        ecg *= 1 + np.random.uniform(0, 0.2)*np.sin(2*np.pi*(np.random.uniform(0.1, 0.5)*t + np.random.random()))
    #baseline wander
    if np.random.random() < 0.5:
        ecg += np.random.uniform(0, 0.3)*np.sin(2*np.pi*(np.random.uniform(0.05, 0.5)*t + np.random.random()))
    #white (muscle/sensor) noise
    if np.random.random() < 0.5:
        ecg += np.random.uniform(0, 0.15)*np.random.standard_normal(len(ecg))
    #powerline interference
    if np.random.random() < 0.2:
        ecg += np.random.uniform(0, 0.1)*np.sin(2*np.pi*(np.random.choice([50, 60])*t + np.random.random()))

    #normalise as is done during inference, followed by amplitude scaling
    ecg = normalise(ecg)*np.random.uniform(0.8, 1.25)

    #time shift of at most max_shift s, padded with zeros (like short recordings during inference)
    shift = np.random.randint(-int(max_shift*fs), int(max_shift*fs) + 1)
    shifted = np.zeros_like(ecg)
    shifted[max(0, shift):len(ecg)+min(0, shift)] = ecg[max(0, -shift):len(ecg)-max(0, shift)]
    return shifted


def prepare_segments(ecg, fs):
    """
    Split a single-lead ECG in 10 s segments and preprocess them exactly like the training data. A last segment that is
    shorter than 10 s is padded with zeros, or dropped if it is shorter than 2.5 s. Returns [n_segments, 1, 2048].
    """
    ecg = np.asarray(ecg, dtype=float)
    length = int(round(len(ecg)*SEGMENT_FS/fs))
    if length != len(ecg):
        ecg = np.interp(np.linspace(0, len(ecg) - 1, length), np.arange(len(ecg)), ecg)

    segments = []
    for start in range(0, len(ecg), SEGMENT_LENGTH):
        segment = ecg[start:start+SEGMENT_LENGTH]
        if start > 0 and len(segment) < SEGMENT_LENGTH/4:
            break
        segments.append(np.pad(normalise(segment), (0, SEGMENT_LENGTH - len(segment))))
    return np.array(segments, dtype=np.float32)[:, None]


def normalise(ecg):
    std = np.std(ecg)
    return (ecg - np.mean(ecg))/std if std > 0 else ecg - np.mean(ecg)


class MongoDBChunkGenerator(MongoDBDatasetGenerator):
    extra_config = {}

    def __init__(self, detector="gt", cachenames=[""], split=True, type="train", expid=None, size=256, batch_size=16, augment=False, multiple_labels=False, diagnoses=[], patientsplit=False, trainsplit=None, testsplit=None, valsplit=None, train_ratio=0.5, message="Preprocessing...", folder="./data/", dump_folder=None, expname=None, split_seed=0):
        
        self.split_seed = split_seed
        self.define_labels()
        self.multiple_labels = multiple_labels
        self.sampling_probablities = [
            1,
            1,
            20,
            20,
            5,
            10,
            10,
            20,
            20,
            5,
            20,
            40,
            20
        ]
        # self.sampling_probablities = [
        #     1,
        #     1,
        #     1,
        #     1,
        #     1,
        #     1,
        #     1,
        #     1,
        #     1,
        #     1,
        #     1,
        #     1
        # ]
        
        #the cache name contains a hash of everything that determines its content, so that a cache made with another
        #record selection, label definition or split is never reused silently
        config = {
            "version": 5,
            "selection": [expname, os.path.abspath(dump_folder)] if type in ("al_train", "al_val") else [type.split("_", 1)[-1], str(expid), sorted(diagnoses)],
            "label_mapper": self.label_mapper, "excluded": self.excluded_rhythms,
            "sampling": self.sampling_probablities, "multiple_labels": multiple_labels, "size": size,
            "split": split, "train_ratio": train_ratio, "split_seed": split_seed, **self.extra_config,
        }
        cachenames = [*cachenames, hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]]

        super().__init__(detector=detector, cachenames=cachenames, split=False, type=type, expid=expid, size=size, batch_size=batch_size, augment=augment, diagnoses=diagnoses, patientsplit=patientsplit, trainsplit=trainsplit, testsplit=testsplit, valsplit=valsplit, train_ratio=train_ratio, message=message, folder=folder, dump_folder=dump_folder, expname=expname)


        if split and not os.path.isfile(self.folder+self.cachename+"_processed.pkl"):
            self.random_balanced_split(train_ratio=train_ratio)

            with open((self.folder+self.cachename+"_processed.pkl"), "wb") as f:
                pickle.dump(self.df, f, protocol=4)


        if(self.type=="train" or self.type=="pool" or self.type=="train_only_labels" or self.type=="al_train"):
            self.df = self.df[self.df["istrain"]==1]
        if(self.type=="test"):
            self.df = self.df[self.df["istrain"]==0]
        if(self.type=="val" or self.type=="val_only_labels" or self.type=="al_val"):
            self.df = self.df[self.df["isval"]==1]

        print(self.type+" set size: ", len(self.df))

        #tally up the number of each label
        self.label_counts = [0]*len(self.label_mapper)
        for i in range(len(self.df)):
            labels = self.df.iloc[i]["label"]
            if self.multiple_labels:
                unique_labels = np.where(labels == 1)[0]
                for label in unique_labels:
                    self.label_counts[label] += 1
            else:
                unique_labels = np.unique(labels)
                for label in unique_labels:
                    self.label_counts[label] += 1

        #print the number of each label
        for i in range(len(self.label_mapper)):
            print(self.label_mapper[i], self.label_counts[i])

        #reset index
        self.df = self.df.reset_index(drop=True)

    def define_labels(self):
        self.label_mapper = [
            ["SR","SB","ST","SA","AVBI"], #NSR (1st degree AV block is regarded as NSR)
            ["AFIB","AFL","AFIBAFL","AFIB/AFL"], #AFIB/AFL
            ["HAY","AVB II"], #AVB2/CHB
            ["CHB"],
            ["BIG"], #BIGEMINY
            ["TRI"], #TRIGEMINY
            ["AT","AR","AER"], #EAR
            ["IVR","AIVR"], #IVR
            ["JR","AJR","AVJR"], #JR
            ["SVT","AVRT","AVNRT"], #SVT (not SVA: supraventricular arrhythmia is not a tachycardia, regarded as NSR)
            ["VT"], #VT
            ["WENCK"], #Wenckebach
            ["NOISE"] #Noise
        ]
        #rhythms that have no class: these records can not be regarded as NSR when no other rhythm is present
        self.excluded_rhythms = ["VFIB","VFLUT","PR","AAPR","AVPR"]
        #NSR,AFIB,CHB,BIG,TRI,EAR,IVR,JR,SVT,VT,WENCK,NOISE

    def preprocess_ecg(self, ecg, fs):

        ecg = self.resize_signal(ecg, 2000)
        
        if np.sum(ecg) == 0:
            return ecg
        ecg = ecg - np.mean(ecg)
        ecg = (ecg) / (np.std(ecg))

        return ecg
    
    def preprocess_ecg_ecgfounder(self, ecg, fs):

        ecg = self.resize_signal(ecg, 5000)
        fs = 500

        #highpass filter 1hz
        b, a = butter(4, 1/(fs/2), btype='highpass')
        ecg = filtfilt(b, a, ecg)

        #lowpass filter 30hz
        b, a = butter(2, 30/(fs/2), btype='lowpass')
        ecg = filtfilt(b, a, ecg)

        #notch filter 50hz
        b, a = sps.iirnotch(50, 30, fs)
        ecg = filtfilt(b, a, ecg)
        #notch filter 60hz
        b, a = sps.iirnotch(60, 30, fs)
        ecg = filtfilt(b, a, ecg)
        
        if np.sum(ecg) == 0:
            return ecg
        
        ecg = ecg - np.mean(ecg)
        ecg = (ecg) / (np.std(ecg))

        return ecg

    def to_one_hot(self, label):
        one_hot = np.zeros((len(self.label_mapper),))
        one_hot[label] = 1
        return one_hot

    def get_noise_regions(self, data):
        #prefer the manual annotations (type 3 is noise), fall back on model predictions for unannotated records
        if data["status"] == "labelled" and len(data.get("annotations") or []) > 0:
            return [ann for ann in data["annotations"] if ann["type"] == 3]

        channels = {channel["name"]: channel["predictions"] for channel in data.get("predictions") or []}
        for name in ["Prediction Single", "Prediction New", "Prediction Old"]:
            if name in channels:
                return [pred for pred in channels[name] if pred["type"] == 3]

        return []

    def worker(self, data):
        fs = 200

        #monitor_memory()
        rawII = np.array(data["ecg"])[:,0]
        if self.multiple_labels:
            rawII = self.preprocess_ecg_ecgfounder(rawII, fs) #ecgfounder model
        else:
            rawII = self.preprocess_ecg(rawII, fs)
        signal_fs = len(rawII)/(data["offset"] - data["onset"])

        trimmedlen = np.floor(len(rawII)/self.size).astype(int)*self.size
        rawII = rawII[:trimmedlen]
        signal = np.array([rawII])

        length = len(rawII)

        label = data["diagnoses"]
        labels = []
        for i in range(len(label)):
            for k in range(len(self.label_mapper)):
                if label[i] in self.label_mapper[k]:
                    labels.append(k)

        if len(labels) == 0:
            if any(l in self.excluded_rhythms for l in label):
                print("Warning: Rhythm without class.", label)
                return None
            #no rhythm code (e.g. only PVC, PAC or a bundle branch block): regarded as NSR
            labels.append(0)

        labels = sorted(set(labels))

        if not self.multiple_labels:
            if len(labels) > 1 and 0 in labels:
                labels.remove(0)

            if len(labels) > 1:
                print("Warning: Multiple labels detected: ", labels)
                return None

            labels = [labels[0]]*7
            labels = np.array(labels)

        #seconds to samples of the preprocessed signal (ResNet: 200 Hz, ECGFounder: 500 Hz)
        noise = np.zeros(len(rawII))
        for region in self.get_noise_regions(data):
            onset = max(0, int(region["start"]*signal_fs)) #annotations can start slightly before 0 s
            offset = int(region["end"]*signal_fs)
            noise[onset:offset] = 1

        # if np.sum(noise) > len(rawII)/3:
        #     labels = [11]
        #     print("Warning: Noise detected in signal.")
        noise_per_256 = np.array([int(np.mean(noise[i:i+self.size])>0.5) for i in range(0, len(noise), self.size)])

        if not self.multiple_labels:
            noise_per_256_idx = np.where(noise_per_256 == 1)[0]
            labels[noise_per_256_idx] = 12
        else:
            if np.sum(noise_per_256) > 0:
                labels.append(12)

        ids = str(data["_id"])
        records = str(data["recordname"])
        dbs = data["database"]
        onsets = data["onset"]

        if self.multiple_labels:
            unique_labels = list(set(labels))
            one_hot_label = np.zeros((len(self.label_mapper),), dtype=int)
            for i in range(len(unique_labels)):
                one_hot_label[unique_labels[i]] = 1
        else:
            one_hot_label = np.array(labels)

        return {"xs":signal, "ys":one_hot_label, "records":records, "dbs":dbs, "ids":ids, "onsets":onsets, "label": one_hot_label, "sampling_probability": self.sampling_probablities[labels[0]]}

    def random_balanced_split(self, train_ratio=0.5, trainrecords = None):
        print("Random balanced split calculation while accounting for patients with multiple records")
        recordnames = self.df["records"]
        uniquerecordnames = recordnames.unique()
        print("Unique record names: ", uniquerecordnames)

        label_counts = [0]*13
        main_labels = [[] for _ in label_counts]
        rng = np.random.default_rng(self.split_seed)
        df_unique = self.df.drop_duplicates(subset='records', keep='first')
        for i in tqdm(range(len(df_unique))):
            labels = df_unique.iloc[i]["label"]
            recordname = df_unique.iloc[i]["records"]

            if self.multiple_labels:
                unique_labels = np.where(labels == 1)[0]
                if len(unique_labels) > 1 and 0 in unique_labels:
                    unique_labels = unique_labels[unique_labels != 0]
                label_counts[unique_labels[0]] += 1
                main_labels[unique_labels[0]].append(recordname)
                #self.df.loc[self.df["records"] == recordname, "main_label"] = unique_labels[0]
            else:
                unique_labels = np.unique(labels)
                label_counts[unique_labels[0]] += 1
                main_labels[unique_labels[0]].append(recordname)
                #self.df.loc[self.df["records"] == recordname, "main_label"] = unique_labels[0]

        print("Label counts: ", label_counts)
        
        #sample df using goal counts for each label
        alltrainrecords = []
        self.df["istrain"] = 0
        self.df["isval"] = 1
        for i in range(len(label_counts)):
            if label_counts[i] == 0:
                continue
            trainrecords = rng.choice(main_labels[i], int(label_counts[i]*train_ratio), replace=False)
            alltrainrecords.extend(trainrecords)
            self.df.loc[self.df["records"].isin(trainrecords),"istrain"] = 1
            self.df.loc[self.df["records"].isin(trainrecords),"isval"] = 0
        
        return alltrainrecords

    def get_data_shape(self):
        return self.df.iloc[0]["xs"].shape

    def get_label_shape(self):
        return self.df.iloc[0]["ys"].shape

    def get_sampling_probabilities(self):
        return self.df["sampling_probability"].values
    
    def get_sampled_data(self, p):
        #sample df using p
        return self.df.sample(frac=p)

    def get_balanced_data(self):
        label_counts = [0]*13
        main_labels = []
        for i in range(len(self.df)):
            labels = self.df.iloc[i]["label"]
            if self.multiple_labels:
                unique_labels = np.where(labels == 1)[0]
                if len(unique_labels) > 1 and 0 in unique_labels:
                    unique_labels = unique_labels[unique_labels != 0]
                label_counts[unique_labels[0]] += 1
                main_labels.append(unique_labels[0])
            else:
                unique_labels = np.unique(labels)
                label_counts[unique_labels[0]] += 1
                main_labels.append(unique_labels[0])


        self.df["main_label"] = main_labels

        print("Label counts: ", label_counts)

        goal_counts = [min(200,c) for c in label_counts]

        #sample df using goal counts for each label
        dfs = []
        for i in range(13):
            dfs.append(self.df[self.df["main_label"] == i].sample(n=goal_counts[i]))
            label_counts[i] = len(dfs[-1])

        print("Label counts: ", label_counts)
        
        return pd.concat(dfs)

    def get_balanced_ids(self):
        label_counts = [0]*13
        main_labels = []
        for i in range(len(self.df)):
            labels = self.df.iloc[i]["label"]
            if self.multiple_labels:
                unique_labels = np.where(labels == 1)[0]
                if len(unique_labels) > 1 and 0 in unique_labels:
                    unique_labels = unique_labels[unique_labels != 0]
                main_labels.append(unique_labels[0])
                label_counts[unique_labels[0]] += 1
            else:
                unique_labels = np.unique(labels)
                main_labels.append(unique_labels[0])
                label_counts[unique_labels[0]] += 1

        self.df["main_label"] = main_labels

        #NSR,AFIB,CHB,BIG,TRI,EAR,IVR,JR,SVT,VT,WENCK,NOISE
        goal_counts = [400,300,200,200,200,200,200,200,200,200,200,200,200]

        actual_goal_counts = [min(goal_counts[i],c) for i, c in enumerate(label_counts)]
        print("Goal counts: ", actual_goal_counts)

        #sample df using goal counts for each label
        dfs = []
        for i in range(12):
            print("Sampling label ", i, " with goal count ", actual_goal_counts[i], len(self.df[self.df["main_label"] == i]))
            dfs.append(self.df[self.df["main_label"] == i].sample(n=actual_goal_counts[i]))
            label_counts[i] = len(dfs[-1])

        print("Label counts: ", label_counts)
        
        return pd.concat(dfs).index.tolist()

    def get_ids(self):
        return np.arange(len(self.df))

    def load_case(self, idx):
        row = self.df.iloc[idx]
        return row["xs"], row["ys"], {"records":row["records"], "dbs":row["dbs"], "ids":row["ids"]}

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sig = np.array(row["xs"]).astype(np.float32)
        lbl = np.array(row["ys"]).astype(np.int16)

        if len(sig.shape) == 1:
            sig = np.expand_dims(sig, 0)
        if len(lbl.shape) == 1:
            lbl = np.expand_dims(lbl, 0)

        return {"xs":sig, "ys":lbl, "records":row["records"], "dbs":row["dbs"], "id":row["ids"]}

class SegmentGenerator(MongoDBChunkGenerator):
    """
    ECGs selected by an active learning run with one multi-hot label vector per 10 s ECG: more than one rhythm can be
    present. `corrections` is the json file written by review_labels.py, its labels replace those of the database.
    """
    class_names = ["NSR","AFIB/AFL","AVB_TYPE2","SUDDEN_BRADY","BIGEMINY","TRIGEMINY","EAR","IVR","JUNCTIONAL","SVT","VT","WENCKEBACH","NOISE"]

    def __init__(self, corrections=None, **kwargs):
        self.corrections = {}
        if corrections is not None:
            with open(corrections, "r") as f:
                #only what influences the labels, so that editing a note does not lead to a new dataset
                self.corrections = {k: {"labels": sorted(v["labels"]), "exclude": bool(v["exclude"])} for k, v in json.load(f).items()}
        self.extra_config = {"segments": 1, "corrections": self.corrections}

        super().__init__(multiple_labels=True, **kwargs)

        if self.type == "al_train":
            self.balance_sampling_probabilities()

    def get_rhythms(self, codes):
        """Returns the set of rhythm classes for the diagnosis codes of a record, None if there is no suitable class."""
        labels = {k for k, mapped in enumerate(self.label_mapper) for code in codes if code in mapped and code != "AVBI"}
        if len(labels) == 0:
            if any(code in self.excluded_rhythms for code in codes):
                return None
            #1st degree AV block or no rhythm code at all: regarded as NSR
            labels = {0}
        return labels

    def get_labels(self, data):
        """Returns the sorted class indices of a record, None if the record can not be used."""
        correction = self.corrections.get(str(data["_id"]))
        if correction is not None:
            if correction["exclude"] or len(correction["labels"]) == 0:
                return None
            return sorted(self.class_names.index(l) for l in correction["labels"])

        labels = self.get_rhythms(data["diagnoses"])
        if labels is None:
            return None

        #noise is present if it covers most of at least one of the 8 windows of 1.25 s
        noise = np.zeros(SEGMENT_LENGTH)
        for region in self.get_noise_regions(data):
            noise[max(0, int(region["start"]*SEGMENT_FS)):max(0, int(region["end"]*SEGMENT_FS))] = 1
        noisy = noise.reshape(8, -1).mean(1) > 0.5
        if noisy.all():
            return [12] #the rhythm can not be determined
        if noisy.any():
            labels.add(12)

        return sorted(labels)

    def worker(self, data):
        labels = self.get_labels(data)
        if labels is None:
            print("Warning: Record excluded.", data["diagnoses"])
            return None

        ecg = np.array(data["ecg"])[:,0]
        assert len(ecg) == SEGMENT_LENGTH and data["fs"] == SEGMENT_FS
        one_hot_label = np.zeros(len(self.label_mapper), dtype=int)
        one_hot_label[labels] = 1

        return {"xs":normalise(ecg)[None], "ys":one_hot_label, "records":str(data["recordname"]), "dbs":data["database"], "ids":str(data["_id"]), "onsets":data["onset"], "label":one_hot_label, "sampling_probability":1}

    def balance_sampling_probabilities(self):
        """
        Sampling by the square root of the class counts of this (training) split: a compromise between the natural
        distribution and full balancing, which would repeat the few ECGs of the rarest classes too often. An ECG with
        more than one label is sampled according to its rarest class.
        """
        labels = np.stack(list(self.df["ys"])) == 1
        counts = labels.sum(0)
        self.df["sampling_probability"] = 1/np.sqrt(np.where(labels, counts, np.inf).min(1))
        print("Square root sampling, number of ECGs per class:", counts.tolist())

    def load_augmented_case(self, idx):
        sig, lbl, properties = self.load_case(idx)
        return augment_ecg(sig[0], SEGMENT_FS)[None], lbl, properties

class FromFolderGenerator(MongoDBDatasetGenerator):
    def __init__(self, detector="gt", cachenames=[""], split=False, type="train", source_folder="", multiple_labels=False, size=256, batch_size=16, augment=False, diagnoses=[], patientsplit=False, trainsplit=None, testsplit=None, valsplit=None, train_ratio=0.5, message="Preprocessing...", folder="./data/"):
        
        self.source_folder = source_folder
        self.size = size
        self.multiple_labels = multiple_labels
        records = np.loadtxt(os.path.join(self.source_folder, "RECORDS"), dtype=str)
        db = os.path.basename(self.source_folder)

        print("Data retrieved", len(records))

        cpus = 32
        
        print("Using ", cpus, " cores")
        print(message)
        obj = {}

        processed_records = None

        with multiprocessing.get_context("spawn").Pool(cpus) as export_pool:
            worker_list = [i for i in export_pool._pool]
            r = []

            for i, record in tqdm(enumerate(records), desc="Processing records"):
                #print(record)
                r.append(
                    export_pool.starmap_async(
                        self.worker,
                        ((record,db),)
                    )
                )
            
            processed_records = []
            for res in tqdm(r, desc="Collecting results"):
                if res.get()[0] is not None:
                    processed_records.extend(res.get()[0])

            #print(processed_records)
            self.df = pd.DataFrame.from_dict(processed_records)

        if source_folder.split("/")[-1] == "STANFORD":
            print("Processing Stanford labels")
            self.process_json_labels()

        print(self.df.head())

    def process_json_labels(self):

        self.stanford_label_mapper = [
            #same order as the training labels (MongoDBChunkGenerator.label_mapper)
            ["NSR"], #NSR
            ["AFIB", "AFL"], #AFIB/AFL
            ["AVB_TYPE2"], #AVB2
            ["SUDDEN_BRADY"], #CHB
            ["BIGEMINY"], #BIGEMINY
            ["TRIGEMINY"], #TRIGEMINY
            ["EAR"], #EAR
            ["IVR"], #IVR
            ["JUNCTIONAL"], #JR
            ["SVT"], #SVT
            ["VT"], #VT
            ["WENCKEBACH"], #Wenckebach
            ["NOISE"] #Noise
        ]

        label_256 = []
        label_2000 = []

        for i in range(len(self.df)):
            record = self.df.iloc[i]["ids"]
            annfile = glob.glob(os.path.join(self.source_folder, record + "_grp*.episodes.json"))[0]

            with open(annfile, "r") as f:
                ann = json.load(f)

            episodes = ann["episodes"]
            labels = np.zeros(self.df.iloc[i]["xs"].shape[1], dtype=int)

            for episode in episodes:
                diagnosis = episode["rhythm_name"]
                #print(diagnosis)
                diagnosis = [i for i in range(len(self.stanford_label_mapper)) if diagnosis in self.stanford_label_mapper[i]][0]
                start = episode["onset"]
                end = episode["offset"]
                labels[start:end] = diagnosis

            label_256.append(np.array([np.argmax(np.bincount(labels[i:i+256])) for i in range(0, len(labels), 256)]))
            label_2000.append(np.array([np.argmax(np.bincount(labels[i:i+2000])) for i in range(0, len(labels), 2000)]))

        self.df["label_256"] = label_256
        self.df["label_2000"] = label_2000

                # for diagnosis, start, end in matches:
                #     labelregions.append([diagnosis, float(start)*200, float(end)*200])
                #     labels.append(diagnosis)


    def preprocess_ecg_ecgfounder(self, ecg, fs):

        ecg = self.resize_signal(ecg, int(ecg.shape[-1]*(500/fs)))
        fs = 500

       #highpass filter 1hz
        b, a = butter(4, 1/(fs/2), btype='highpass')
        ecg = filtfilt(b, a, ecg)

        #lowpass filter 30hz
        b, a = butter(2, 30/(fs/2), btype='lowpass')
        ecg = filtfilt(b, a, ecg)

        #notch filter 50hz
        b, a = sps.iirnotch(50, 30, fs)
        ecg = filtfilt(b, a, ecg)
        #notch filter 60hz
        b, a = sps.iirnotch(60, 30, fs)
        ecg = filtfilt(b, a, ecg)
        
        if np.sum(ecg) == 0:
            return ecg
        ecg = ecg - np.mean(ecg)
        ecg = (ecg) / (np.std(ecg))

        return ecg

    def preprocess_ecg(self, ecg, fs):

        ecg = self.resize_signal(ecg, int(ecg.shape[-1]*(200/fs)))
        
        if np.sum(ecg) == 0:
            return ecg
        ecg = ecg - np.mean(ecg)
        ecg = (ecg) / (np.std(ecg))

        return ecg

    def to_one_hot(self, label):
        one_hot = np.zeros((len(self.label_mapper),))
        one_hot[label] = 1
        return one_hot

    def worker(self, record, db):
        
        record = os.path.join(self.source_folder, record)

        #get file without extension
        record = os.path.splitext(record)[0]

        rec = wfdb.rdrecord(record)
        ecg = rec.p_signal
        fs = rec.fs

        #monitor_memory()
        rawII = np.array(ecg)[:,0]
        if self.multiple_labels:
            rawII = self.preprocess_ecg_ecgfounder(rawII, fs)
        else:
            rawII = self.preprocess_ecg(rawII, fs)

        rawII = rawII[:int(len(rawII)/self.size)*self.size]
        outs = []
        outs.append({"xs":np.array([rawII]), "ids":record.split("/")[-1], "dbs":db})

        # for i in range(len(rawII)//self.size):
        #     signal = np.array([rawII[i*self.size:(i+1)*self.size]])

        #     ids = record.split("/")[-1]

        #     outs.append({"xs":signal, "ids":ids, "dbs":db})

        return outs

    def get_data_shape(self):
        return self.df.iloc[0]["xs"].shape

    def get_label_shape(self):
        return self.df.iloc[0]["ys"].shape

    def get_sampling_probabilities(self):
        return self.df["sampling_probability"].values

    def get_ids(self):
        return np.arange(len(self.df))

    def load_case(self, idx):
        row = self.df.iloc[idx]
        return row["xs"], row["ys"], {"records":row["records"], "dbs":row["dbs"], "ids":row["ids"]}

    def get_sampled_data(self, p):
        #sample df using p
        return self.df.sample(frac=p)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sig = np.array(row["xs"]).astype(np.float32)

        if len(sig.shape) == 1:
            sig = np.expand_dims(sig, 0)

        return {"xs":sig, "id":row["ids"], "dbs":row["dbs"]}

class MongoDataLoader(DataLoader):
    def __init__(self,
                 data: MongoDBChunkGenerator,
                 batch_size: int,
                 do_sampling=False,
                 do_balanced=False,
                 multiple_labels=False,
                 transforms=None,
                 infinite=True,
                 augment=False):
        #infinite=False: one full pass over the data, including the last incomplete batch
        super().__init__(data, batch_size, 1, None, True, False, infinite, None)

        if do_balanced:
            self.indices = list(data.get_balanced_ids())
        else:
            self.indices = list(data.get_ids())
        #self.indices = list(data.get_balanced_ids())

        #self.list_of_keys = list(self._data.get_balanced_ids())
        # need_to_pad denotes by how much we need to pad the data so that if we sample a patch of size final_patch_size
        # (which is what the network will get) these patches will also cover the border of the images
        
        self.data_shape, self.lbl_shape = self.determine_shapes()
        self.multiple_labels = multiple_labels
        if do_sampling and not do_balanced:
            self.sampling_probabilities = list(self._data.get_sampling_probabilities())
            self.sampling_probabilities = self.sampling_probabilities / np.sum(self.sampling_probabilities)
        else:
            self.sampling_probabilities = None
        self.transforms = transforms
        self.augment = augment

    def determine_shapes(self):
        data_shape = (self.batch_size, *self._data.get_data_shape())
        lbl_shape = (self.batch_size, *self._data.get_label_shape())

        return data_shape, lbl_shape

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        # preallocate memory for data and seg
        data_all = np.zeros((len(selected_keys), *self.data_shape[1:]), dtype=np.float32)
        lbl_all = np.zeros((len(selected_keys), *self.lbl_shape[1:]), dtype=np.float32)

        for j, current_key in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)
            load = self._data.load_augmented_case if self.augment else self._data.load_case
            data, lbl, properties = load(current_key)

            data_all[j] = data
            lbl_all[j] = lbl

        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):

                    data_all = torch.from_numpy(data_all).float()
                    if self.multiple_labels:
                        lbl_all = torch.from_numpy(lbl_all)
                    else:
                        lbl_all = torch.from_numpy(lbl_all).to(torch.int64)
                    ecgs = []
                    lbls = []
                    for b in range(self.batch_size):
                        tmp = self.transforms(**{'image': data_all[b], 'label': seg_all[b]})
                        ecgs.append(tmp['image'])
                        lbls.append(tmp['label'])
                    data_all = torch.stack(ecgs)
                    if isinstance(segs[0], list):
                        lbl_all = [torch.stack([s[i] for s in lbls]) for i in range(len(lbls[0]))]
                    else:
                        lbl_all = torch.stack(lbls)
                    del lbls, ecgs

            return {'xs': data_all, 'ys': lbl_all, 'keys': selected_keys}

        data_all = torch.from_numpy(data_all).float()
        if self.multiple_labels:
            lbl_all = torch.from_numpy(lbl_all)
        else:
            lbl_all = torch.from_numpy(lbl_all).to(torch.int64)

        return {'xs': data_all, 'ys': lbl_all, 'keys': selected_keys}
