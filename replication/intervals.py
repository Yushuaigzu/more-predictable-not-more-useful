"""Reproduce the four exploratory 95% CIs from the released observations.
Usage: python -B intervals.py ROOT OUTPUT.json    # Python 3.12, numpy 2.3.5
ROOT is the extracted release. No other input files,
paper text or expected estimates are used. Do not reorder the graph draws.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

PRIMARY_CLIP = .005
WIDE_CLIP = .001
ARMS = ('explicit', 'b50', 'b30', 'b20', 'b10', 'b5')
MODELS = range(6)
FAMILY = np.array([0, 0, 1, 1, 2, 3])
CROSS = FAMILY[:, None] != FAMILY[None, :]
# Writer and reader fixed effects, own note, and non-self same-family term.
DESIGN = np.array([
    [1, w == r, w != r and not CROSS[w, r],
     *[w == j for j in range(1, 6)], *[r == j for j in range(1, 6)]]
    for w in MODELS for r in MODELS], dtype=float)
W = np.linalg.pinv(DESIGN)[1].reshape(6, 6)

def effect(y):
    return (W * y).sum(axis=(-1, -2))

def interval(x):
    if not np.isfinite(x).all():
        raise ValueError('Undefined estimate or draw')
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5], method='linear').tolist()]

def model(y, floor=False):
    """Alternate reader regressions and writer projections for exactly 300 steps.
    The rows of the first axis are independent fits. Vectorized OLS replaces the
    original per-reader polyfit of degree one, with the same intercept and slope.
    """
    q = y.mean(-1) - (.25 if floor else y.mean((1, 2))[:, None]) + 1e-6
    mean_y = (y*CROSS).sum(1, keepdims=True) / CROSS.sum(0) if not floor else .25
    for _ in range(300):
        x = q[:, :, None]
        mean_x = (x*CROSS).sum(1, keepdims=True) / CROSS.sum(0) if not floor else 0.
        slope = (((x-mean_x)*(y-mean_y)*CROSS).sum(1, keepdims=True) /
                 (((x-mean_x)**2)*CROSS).sum(1, keepdims=True))
        offset = mean_y - slope*mean_x
        q = ((y-offset)*slope*CROSS).sum(2) / ((slope**2)*CROSS).sum(2)
        if not floor:
            q = (q-q.mean(1,keepdims=True))/q.std(1,keepdims=True)
    return offset + slope*q[:, :, None]

def graphs(z, derived):
    dom = z['domain']
    strata = [np.flatnonzero(dom == label) for label in np.unique(dom)]
    if [len(idx) for idx in strata] != [120,120]:
        raise ValueError('Expected two topics with 120 graphs each')
    np.testing.assert_array_equal(dom, derived['domain'])
    rng = np.random.default_rng(0)
    def sample(count):
        # Sample topic 1 then topic 2 for each draw. Keep one stream for all arms.
        return np.array([np.concatenate([rng.choice(idx, len(idx)) for idx in strata])
                         for _ in range(count)])
    result = {}
    for k, arm in enumerate(ARMS):
        c = z[arm].mean(3)
        np.testing.assert_array_equal(c, derived['acc'][k])
        boot = c[sample(400)].mean(1)
        if arm == 'explicit':
            # Draws precede b50 in the original script, even though the fitted
            # explicit model is not needed for the three CIs in this analysis.
            continue
        y = np.concatenate([c.mean(0,keepdims=True), boot])
        pred = model(y)
        adjusted = (y-.25)/.75
        def adj(eps):
            p = np.clip(adjusted, eps, 1-eps)
            return interval(effect(np.log(p/(1-p))))
        result[arm] = dict(
            observed_pp=float(100*effect(y[0])),
            predicted_pp=float(100*effect(pred[0])),
            rmse_pp=float(100*np.sqrt(np.mean(np.diag(y[0]-pred[0])**2))),
            residual_pp=interval(100*effect(y-pred)),
            floor_predicted_pp=float(100*effect(model(y[:1],floor=True)[0])),
            adjusted_logit=adj(PRIMARY_CLIP),
            sensitivity_eps001=adj(WIDE_CLIP), sensitivity_eps010=adj(.01),
            clipped_cells=int(((adjusted[0]<PRIMARY_CLIP)|(adjusted[0]>1-PRIMARY_CLIP)).sum()))
    c = z['explicit'].mean(3)
    tied = z['tie'].any(-1)
    numerator = np.zeros(240)
    denom = np.zeros(240)
    n = total = 0
    for j, k in itertools.combinations(MODELS, 2):
        if not CROSS[j, k]:
            continue
        contrast = 50*(c[:,j,j] - c[:,k,j] + c[:,k,k] - c[:,j,k])
        keep = ~(tied[:,j] | tied[:,k])
        pair_weight = -2*W[j,k]
        numerator += pair_weight*contrast*keep
        denom += pair_weight*keep
        n += int(keep.sum())
        total += len(keep)
    idx = sample(1000)
    values = np.r_[numerator.sum()/denom.sum(), numerator[idx].sum(1)/denom[idx].sum(1)]
    result['clear_votes'] = dict(pp=interval(values), pairs=n, eligible=total,
                                 weight=float(denom.mean()), graphs=int((denom>0).sum()))
    return result

def shuffle(d):
    """Exact shuffle expectation within reader and task. Re-estimate the writer
    frequencies and success means in EACH stratified cluster bootstrap draw.
    """
    m = d['matched']
    y = d['success'][m]
    choice = d['pred'][1][m].argmax(1)
    picked = np.take_along_axis(y,choice[:,None,:],axis=1)[:,0]
    rng = np.random.default_rng(13)
    tasks = d['tasks'][m]
    groups = d['groups'][m]
    cluster_count = {}
    count, actual, expected = np.zeros((3,2001))
    for label in np.unique(tasks):
        mask = tasks == label
        clusters, inv = np.unique(groups[mask], return_inverse=True)
        k = len(clusters)
        cluster_count[str(label)] = k
        draws = rng.integers(0,k,size=(2000,k))
        freq = np.vstack([np.ones(k),[np.bincount(row,minlength=k) for row in draws]])
        weights = freq[:,inv]
        rows = weights.sum(1)
        chosen = np.eye(6)[choice[mask]].transpose(0,2,1)
        writer_counts = (weights @ chosen.reshape(len(inv),36)).reshape(-1,6,6)
        rates = (weights @ y[mask].reshape(len(inv),36)).reshape(-1,6,6)/rows[:,None,None]
        expected += (writer_counts*rates).sum((1,2))
        actual += weights @ picked[mask].sum(1)
        count += rows*6
    if sum(cluster_count.values()) != len(np.unique(groups)):
        raise ValueError('A cluster spans tasks')
    return dict(items=int(len(y)), groups=cluster_count, selected_hits=int(actual[0]),
                expected_hits=float(expected[0]), trials=int(count[0]),
                selected_pct=float(100*actual[0]/count[0]),
                expected_pct=float(100*expected[0]/count[0]),
                diff_pp=interval(100*(actual-expected)/count))

def paths(root):
    return (root/'data/baseline/project/final_prep_2026-12-14/review_recompute/test-d.npz',
            root/'code/analysis/derived.npz')

def compute(root):
    g, h = paths(root)
    with np.load(g, allow_pickle=False) as z, np.load(h, allow_pickle=False) as d:
        result = dict(inputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (g,h)}, graph=graphs(z,d), shuffle_R=shuffle(d))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    result=compute(args.root)
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    for name, obj in result['graph'].items():
        print(name,obj['pp'] if name=='clear_votes' else (obj['residual_pp'],obj['adjusted_logit']))
    print('shuffle_R',result['shuffle_R'])
