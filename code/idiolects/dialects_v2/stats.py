"""Paired contrasts for the fixed panel. All contrasts are on probability scale."""
import itertools
import numpy as np
from scipy import stats
from .design import MODELS


def weights(models=MODELS, cross_only=False):
    roles = {"M1":1,"M2":1,"M3":2,"M4":2,"M5":3,"M6":4}
    n = len(models)
    pairs = list(itertools.product(models, repeat=2))
    same = np.array([w!=r and roles[w]==roles[r] for w,r in pairs])
    X = np.array([[1, w==r, f, *[w==m for m in models[1:]], *[r==m for m in models[1:]]]
                  for (w,r), f in zip(pairs,same)], dtype=float)
    use = ~same if cross_only else np.ones(n*n, bool)
    coef = np.zeros(n*n)
    coef[use] = np.linalg.pinv(X[use])[1]
    return coef.reshape(n,n)


def delta(table):
    return np.sum(table * weights(), axis=(-1,-2))


def ranks(mat):
    n = len(mat)
    scores = mat[np.arange(n), np.array(list(itertools.permutations(range(n))))].mean(axis=1)
    higher = int((scores > scores[0]+1e-12).sum())
    eq = int((np.abs(scores-scores[0]) < 1e-12).sum())
    return dict(first=higher+1, last=higher+eq, tied=eq, total=len(scores), p=(higher+eq)/len(scores))


def leave_out(mat):
    out = {}
    for i,m in enumerate(MODELS):
        subset = [k for k in MODELS if k != m]
        submat = np.delete(np.delete(mat,i,axis=0),i,axis=1)
        out[m] = dict(delta=float((submat*weights(subset)).sum()), rank=ranks(submat))
    return out


def describe(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all() or len(a) < 2:
        raise ValueError("Invalid sample for inference")
    m = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(len(a)))
    if se < 1e-12:
        return dict(n=len(a), estimate=m, se=0., ci95=None, p=None, tost=None, decision="degenerate")
    df = len(a)-1
    span = stats.t.ppf(.975,df)*se
    p = float(2*stats.t.sf(abs(m/se),df))
    tost = float(max(stats.t.sf((m+.02)/se,df),stats.t.cdf((m-.02)/se,df)))
    decision = (("positive" if m>0 else "negative") if p<.05 else
                ("equivalent" if tost<.05 else "inconclusive"))
    return dict(n=len(a),estimate=m,se=se,ci95=[m-span,m+span],p=p,tost=tost,decision=decision)


def adjusted(ps):
    order = sorted(ps, key=lambda k: 1.0 if ps[k] is None else ps[k])
    prev, result = 0., {}
    for i,k in enumerate(order):
        p = ps[k] if ps[k] is not None else 1.
        prev = max(prev, min(1., (len(order)-i)*p))
        result[k] = prev
    return result


def planning(contrast):
    a = np.asarray(contrast)
    sd = float(np.std(a, ddof=1))
    if sd < 1e-12:
        return dict(n=None, passed=False, reason="zero variance")
    hi = float(sd*np.sqrt((len(a)-1)/stats.chi2.ppf(.1,len(a)-1)))
    required = ((stats.norm.ppf(.975)+stats.norm.ppf(.90))*hi/.02)**2
    n = max(160,8*int(np.ceil(required/8)))
    trials = []
    while n<=800:
        draws = np.random.default_rng(13).choice((a-a.mean())*hi/sd,(2000,n))+.02
        yes = (np.abs(draws.mean(axis=1)) > stats.t.ppf(.975,n-1)*draws.std(axis=1,ddof=1)/np.sqrt(n))
        trials.append(dict(n=n,power=float(yes.mean())))
        if yes.mean()>=.9:
            break
        n+=8
    return dict(sd=sd, upper_sd=hi, n=n, passed=n<=800, trials=trials)


def cluster_ci(y, groups):
    """Instance-weighted, resampling all rows belonging to each sampled cluster."""
    y = np.asarray(y, float)
    _, idx = np.unique(groups,return_inverse=True)
    counts = np.bincount(idx)
    totals = np.bincount(idx, weights=y)
    picks = np.random.default_rng(13).integers(0,len(counts),(2000,len(counts)))
    values = totals[picks].sum(1)/counts[picks].sum(1)
    return dict(estimate=float(y.mean()),n=len(y),clusters=len(counts),
                ci95=np.quantile(values,[.025,.975]).tolist())
