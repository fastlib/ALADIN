"""
Find segments of the Noise Holter Database that contain the same signal as another segment of the same patient. The scaling
differs per segment, so the first and last 3 s of every segment are correlated with all other segments of the patient, and
a match must hold (correlation above 0.99) over the whole overlap. Of every pair, the shorter segment is written to
new_weights/noise_holter/overlapping_segments.json, for noise_holter_beats.py --without-overlap.

Run from the root of the repository: python benchmark/noise_holter_overlap.py
"""
import collections
import glob
import json
from multiprocessing import Pool

import numpy as np
import wfdb
from scipy.signal import fftconvolve

from noise_holter import load_annotations

L = 600 #samples


def patient(records):
    X=[wfdb.rdrecord(f"{FOLDER}/segments/{r}").p_signal[:,0].astype(float) for r in records]
    X=[np.nan_to_num(x) for x in X]; gap=np.zeros(L); start=[]; parts=[]; n=0
    for x in X: start.append(n); parts+= [x,gap]; n+=len(x)+L
    y=np.concatenate(parts); c1=np.r_[0,np.cumsum(y)]; c2=np.r_[0,np.cumsum(y*y)]
    sd=np.sqrt(np.maximum(c2[L:]-c2[:-L]-(c1[L:]-c1[:-L])**2/L,1e-9)); start=np.array(start); out=[]
    for i,x in enumerate(X):
        if len(x)<L: continue
        for at in {0,len(x)-L}:
            w=x[at:at+L]-x[at:at+L].mean(); s=np.sqrt((w**2).sum())
            if s<0.2: continue
            r=fftconvolve(y,w[::-1],mode="valid")/(s*sd); r[sd<0.2]=0
            for k in np.flatnonzero(r>0.9995):
                j=int(np.searchsorted(start,k,"right")-1)
                if j==i: continue
                shift=k-start[j]-at; lo=max(0,shift); hi=min(len(X[j]),len(x)+shift)
                if hi-lo<400: continue
                out.append((records[i],records[j],int(shift),(hi-lo)/200, float(np.corrcoef(X[j][lo:hi],x[lo-shift:hi-shift])[0,1])))
    return out


FOLDER, = glob.glob("./data/noise-holter-database-a*")

if __name__ == "__main__":
    segments, by_patient = {s["record"]: s for s in load_annotations(FOLDER)}, collections.defaultdict(list)
    for r, s in segments.items():
        by_patient[s["patient"]].append(r)
    with Pool(4) as pool:
        hits = [h for o in pool.imap_unordered(patient, list(by_patient.values())) for h in o]
    pairs = {tuple(sorted((a, b))): seconds for a, b, _, seconds, correlation in hits if correlation > 0.99}
    drop = set()
    for (a, b), _ in sorted(pairs.items(), key=lambda x: -x[1]):
        if a not in drop and b not in drop:
            drop.add(min((a, b), key=lambda r: segments[r]["length"]))
    print(f"{len(pairs)} pairs, {len({r for p in pairs for r in p})} of {len(segments)} segments, {len({p[0][:3] for p in pairs})} patients; {len(drop)} segments to leave out")
    with open("./new_weights/noise_holter/overlapping_segments.json", "w") as f:
        json.dump(sorted(drop), f)
