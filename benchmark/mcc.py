import numpy as np


def paired(first, other, boot_first, boot_other):
    """Difference, its 95% interval and the two-sided p value of a paired bootstrap"""
    d = np.asarray(boot_first) - np.asarray(boot_other)
    p = min(1, 2*(1 + min((d <= 0).sum(), (d >= 0).sum()))/(len(d) + 1))
    return [float(first - other), *np.percentile(d, [2.5, 97.5]).tolist(), float(p)]


def mcc(tp, fp, fn, tn):
    """Matthews correlation coefficient. 0 if a model gives only one answer, NaN if the class is always or never present"""
    tp, fp, fn, tn = (np.asarray(x, dtype=np.float64) for x in (tp, fp, fn, tn))
    product = (tp + fp)*(tp + fn)*(tn + fp)*(tn + fn)
    out = np.where(product > 0, (tp*tn - fp*fn)/np.sqrt(np.where(product > 0, product, 1)), 0)
    return np.where((tp + fn > 0) & (tn + fp > 0), out, np.nan)


def mcc_of(pred, true, axis=0):
    return mcc((pred & true).sum(axis), (pred & ~true).sum(axis), (~pred & true).sum(axis), (~pred & ~true).sum(axis))
