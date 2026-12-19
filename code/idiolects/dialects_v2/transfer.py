"""Exploratory held-out-task transfer. No self or same-family cells enter the fits."""
import numpy as np

from idiolects import config
from .audit import SERVER, TASKS, snapshot, require, primary
from .design import MODELS
from .legacy import records, groups, matrix
from .worker import OUT, load, save


def panel():
    families = [config.models()[m]["family"] for m in MODELS]
    w, r = np.nonzero(np.not_equal.outer(families, families))
    require(len(w) == 26, "Unexpected cross-family roster")
    design = np.column_stack((np.eye(6)[w], np.eye(6)[r]))
    residual = np.eye(len(w)) - design @ np.linalg.pinv(design)
    return w, r, residual


def moments(x, y, clusters, rng, reps):
    """Raw moments across cells. Row 0 is observed. Remaining rows resample entire clusters."""
    _, idx = np.unique(clusters, return_inverse=True)
    sizes = np.bincount(idx)
    n = len(sizes)
    vals = np.stack([x, x**2, y], axis=1)
    require(np.isfinite(vals).all() and len(idx)==len(x), "Bad observed rows")
    sums = np.zeros((n, 3, x.shape[-1]))
    np.add.at(sums, idx, vals)
    counts = rng.multinomial(n, np.ones(n)/n, size=reps)
    counts = np.vstack((np.ones(n), counts))
    return ((counts @ sums.reshape(n,-1)) / (counts @ sizes)[:,None]).reshape(reps+1,3,-1)


def slopes(train, test, readers, resid):
    by_reader = np.eye(6)[readers]
    by_reader /= by_reader.sum(axis=0)
    mean = train[:,0] @ by_reader
    scale2 = train[:,1] @ by_reader - mean**2
    require(np.min(scale2)>1e-14, "Degenerate training scale")
    scale = np.sqrt(scale2[:,readers])
    def features(batch):
        return (-batch[:,0]/scale) @ resid, batch[:,2] @ resid
    x, y = features(train)
    u, v = features(test)
    def slope(a,b):
        rms = np.sqrt(np.mean(a*a, axis=1))
        require(np.min(rms)>1e-12, "Degenerate training residual")
        return np.mean(a*b, axis=1)/rms
    return np.stack([slope(x,u), 100*slope(x,v), 100*slope(y,v)], axis=1)


def summarize(arr):
    names = ("familiarity_to_familiarity_z", "familiarity_to_success_pp", "success_to_success_pp")
    return {name:dict(estimate=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist())
            for name,v in zip(names,arr.T)}


def run():
    require(load(OUT/"audit.json")["source_sha256"]==SERVER, "Audit missing")
    with snapshot() as z:
        success = records(z, "E4/runs.jsonl")
        xs = records(z, "E12/xsur.jsonl", column="xsur")
    require(set(success)==set(xs) and len(success)==36000,"Input mismatch")
    w, r, resid = panel()
    rng = np.random.default_rng(13)
    data, results, sizes = {}, {}, {}
    for task, expected in zip(TASKS,[300,400,282]):
        ids = sorted({(t,i) for t,i,_,_ in success if t==task and primary(t,i)})
        require(len(ids)==expected, "Cohort mismatch")
        labels = groups(ids)
        sizes[task] = dict(n=len(ids),clusters=len(set(labels)))
        data[task] = moments(matrix(xs,ids)[:,w,r], matrix(success,ids)[:,w,r],labels,rng,2000)
    for task in TASKS:
        train = np.mean([data[t] for t in TASKS if t!=task], axis=0)
        results[task] = slopes(train,data[task],r,resid)
    results["equal_task"] = np.mean(list(results.values()),axis=0)
    report = dict(source=SERVER, status="exploratory", seed=13, replicates=2000, sizes=sizes,
                  cells=[[MODELS[a],MODELS[b]] for a,b in zip(w,r)],
                  transfer={task:summarize(v) for task,v in results.items()})
    save(OUT/"transfer.json",report)
    return report


if __name__=="__main__":
    print(run()["transfer"])
