"""
The 35 features of ALADIN (NALA) of the feature space plot in the paper (Extended Table 5), from the saved output of
cache_aladin_stanford.py. Port of aladin/logicengine/embed.py, which needs the interface of an older version of ALADIN.

Every beat gets its P wave from the complete recording, as ALADIN analysed the complete recording. The features are then
calculated over the beats in a window. As in embed.py, the standard deviation, kurtosis and skewness of the heart rate are
those of the RR intervals in seconds, and a feature that cannot be calculated is 0. Differences with embed.py:
- filt_hr_kurtosis, filt_hr_skewness, entropy_filt and cv_filt skip the abnormal beats, which have no filtered RR interval.
  In embed.py one abnormal beat makes them empty, and then 0.
- dangling_pwaves: P waves of ALADIN that belong to no beat, per beat. The list unmatched_p does not exist anymore.
- pwave_power is the mean over the P waves before a QRS complex, of the normalized ECG.
"""
import re

import numpy as np
from scipy.stats import kurtosis, skew

FEATURES = ["pc_of_noise", "raw_hr_mean", "raw_hr_std", "raw_hr_min", "raw_hr_max", "raw_hr_kurtosis", "raw_hr_skewness",
            "filt_hr_mean", "filt_hr_std", "filt_hr_min", "filt_hr_max", "filt_hr_kurtosis", "filt_hr_skewness", "cosen_filt", "entropy_filt",
            "cv_filt", "qrsw_mean", "qrsw_std", "qrs_abnorm", "qrs_snr", "has_vt", "has_bigeminy", "has_trigeminy", "has_quadrigeminy",
            "pwave_count", "pwave_power", "pwave_polarity", "pwave_pr_mean", "pwave_pr_std", "pwave_pr_kurtosis", "pwave_pr_skewness",
            "pwave_behind", "dangling_pwaves", "twave_tp_mean", "twave_tp_std"]
RULES = ["has_vt", "has_bigeminy", "has_trigeminy", "has_quadrigeminy"] #resemble the rules of the logic engine


def cosen(rr):
    if len(rr) < 2:
        return 0
    d1 = np.abs(rr[:, None] - rr[None])
    d2 = np.maximum(d1[:-1, :-1], d1[1:, 1:])
    matches = lambda d, r: (d <= r).sum() - len(d) #without the diagonal
    r = 0.025
    a = b = 0
    while a < 5 and r < 0.5:
        r += 0.005
        b, a = matches(d1, r), matches(d2, r)
    if b == 0:
        return 0
    return (-np.log(a/b) if a else 0) + np.log(2*r) - np.log(rr.mean())


def entropy_af(rr):
    if len(rr) < 2:
        return 0
    r, d1 = 0.05, np.abs(rr[:, None] - rr[None])
    low, high = np.minimum(d1[:-1, :-1], d1[1:, 1:]), np.maximum(d1[:-1, :-1], d1[1:, 1:])
    d = (high - low)/(high + low + 1e-5)
    #with vectors of one interval the distance is always 0 and the similarity 1; the power is the number of vectors, as in embed.py
    return -np.log(np.exp(-d**len(d)/r).mean()) + np.log(2*r) - 0.8*np.log(rr.mean())


class Recording:
    def __init__(self, d):
        fs = self.fs = d["fs"]
        self.noise = d["delineations"]["noise"]["binary_mask"] & ~d["delineations"]["afib"]["binary_mask"]
        ecg = np.asarray(d["ecg_normalized"][1]) #lead II
        q = d["qrs"]
        get = lambda k: np.array([b[k] for b in q], dtype=float)
        self.r, self.rr, self.rr_raw, self.snr, self.abnormal = get("r"), get("rr"), get("rr_raw"), get("snr"), get("abnormal") > 0
        self.width = (get("offset") - get("onset"))/fs
        mask = np.concatenate([[0], d["delineations"]["p"]["binary_mask"].astype(int), [0]])
        regions = list(zip(np.flatnonzero(np.diff(mask) == 1), np.flatnonzero(np.diff(mask) == -1)))
        polarity = np.ones(len(ecg))
        for p in d["p"]:
            if p["inverted"]:
                polarity[int(p["onset"]):int(p["offset"])] = -1
        n = len(q)
        self.pr, self.polarity, self.power, self.tp = (np.full(n, np.nan) for _ in range(4))
        self.behind, waves = np.zeros(n, dtype=bool), [None]*n
        for i, b in enumerate(q):
            onset, offset = int(b["onset"]), int(b["offset"])
            candidates = [p for p in regions if (self.r[i-1] if i else 0) + int(0.2*fs) < p[0] < onset]
            if not candidates: #as in embed.py, a P wave behind the QRS complex is only searched if another one was too close or too short
                continue
            p = candidates[-1]
            self.power[i] = np.mean(ecg[p[0]:p[1]]**2)
            if onset - p[0] >= int(0.075*fs) and p[1] - p[0] >= 0.025*fs:
                waves[i], self.pr[i], self.polarity[i] = p, (onset - p[0])/fs, np.round(polarity[p[0]:p[1]].mean())
            else:
                candidates = [p for p in regions if onset < p[0] < offset + int(0.2*fs)]
                if candidates and candidates[-1][1] - candidates[-1][0] >= 0.025*fs:
                    waves[i], self.behind[i] = candidates[-1], True
        for i in range(1, n):
            if waves[i] is not None and q[i-1]["t"]:
                self.tp[i] = (waves[i][0] - q[i-1]["t"]["offset"])/fs
        used = {b["p"]["onset"] for b in q if b["p"]}
        self.dangling = np.array([p["onset"] for p in d["p"] if p["onset"] not in used], dtype=float)

    def features(self, start, end):
        """The features of the samples start to end, in the order of FEATURES"""
        f, inside = dict.fromkeys(FEATURES, 0.0), (self.r >= start) & (self.r < end)
        f["pc_of_noise"] = self.noise[start:end].mean()
        i, n = np.flatnonzero(inside), inside.sum()
        if n > 3:
            for name, rr in (("raw", self.rr_raw[i[1:]]), ("filt", self.rr[i[1:]])):
                rr = rr[np.isfinite(rr)]
                if len(rr):
                    f.update({f"{name}_hr_mean": 60/rr.mean(), f"{name}_hr_std": rr.std(), f"{name}_hr_min": 60/rr.max(), f"{name}_hr_max": 60/rr.min()})
                    if rr.std() > 1e-6:
                        f.update({f"{name}_hr_kurtosis": kurtosis(rr), f"{name}_hr_skewness": skew(rr)})
            if len(rr):
                f.update(cosen_filt=cosen(rr), entropy_filt=entropy_af(rr), cv_filt=rr.std()/rr.mean())
        beats = "".join("V" if a else "N" for a in self.abnormal[i]).replace("VVVNVVV", "VVVVVVV").replace("VVVNNVVV", "VVVVVVVV")
        for name, pattern in (("vt", "V{3,}"), ("bigeminy", "(NV){3,}|(VN){3,}"), ("trigeminy", "(VNN){3,}|(NNV){3,}"), ("quadrigeminy", "(VNNN){3,}|(NNNV){3,}")):
            f["has_" + name] = float(re.search(pattern, beats) is not None)
        if n >= 2:
            snr = self.snr[i][np.isfinite(self.snr[i])]
            f.update(qrsw_mean=self.width[i].mean(), qrsw_std=self.width[i].std(), qrs_abnorm=self.abnormal[i].mean(), qrs_snr=snr.mean() if len(snr) else 0)
            found = i[np.isfinite(self.pr[i])]
            f.update(pwave_count=len(found)/n, pwave_behind=self.behind[i].mean(), dangling_pwaves=((self.dangling >= start) & (self.dangling < end)).sum()/n)
            if len(found):
                pr = self.pr[found]
                f.update(pwave_power=np.nansum(self.power[i])/len(found), pwave_polarity=self.polarity[found].mean(), pwave_pr_mean=pr.mean(), pwave_pr_std=pr.std())
                if pr.std() > 1e-6:
                    f.update(pwave_pr_kurtosis=kurtosis(pr), pwave_pr_skewness=skew(pr))
            tp = self.tp[i[1:]][np.isfinite(self.tp[i[1:]])]
            if len(tp):
                f.update(twave_tp_mean=tp.mean(), twave_tp_std=tp.std())
        out = np.array([f[k] for k in FEATURES], dtype=np.float32)
        assert len(f) == len(FEATURES) and np.isfinite(out).all()
        return out


def normalized_ecg(path, lead, length):
    """The ECG after the preprocessing of ALADIN, at 200 Hz, for a recording that is not in the Stanford cache"""
    import contextlib
    import io
    import wfdb
    from aladin.backend.segmenter import UNetSegmenter
    from aladin.core import Record
    r = wfdb.rdrecord(path)
    with contextlib.redirect_stdout(io.StringIO()):
        record = Record({"II": r.p_signal[:, lead]*1000}, r.fs, "bench", "x") #mV to uV, as in cache_aladin_batches.py
        record = UNetSegmenter.preprocess(None, record) or record
    ecg = np.nan_to_num(np.asarray(record.normalized_ecg)[1])
    return np.interp(np.arange(length)*len(ecg)/length, np.arange(len(ecg)), ecg).astype(np.float32)


def from_beats(d, ecg):
    """Recording from the beats of cache_aladin_beats.py, which leaves out the RR intervals: they follow from the R peaks"""
    r = np.array([q["r"] for q in d["qrs"]], dtype=float)
    rr = (np.diff(r, prepend=np.nan)/d["fs"]).astype(np.float32).astype(float) #precision of ALADIN, matters for the thresholds of cosen
    if len(rr) > 1:
        rr[0] = rr[1]
    qrs = [{**q, "rr_raw": t, "rr": np.nan if q["abnormal"] else t} for q, t in zip(d["qrs"], rr)]
    return Recording({**d, "qrs": qrs, "ecg_normalized": [None, ecg]})
