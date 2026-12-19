"""Secondary analyses of archived observations, always separate from the new pilot."""
import argparse
import csv
import io
import json
import re
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from idiolects.attribution import fit_char_ngram
from .audit import TASKS, RESULT, SERVER, snapshot, require, primary, key, rows, cases
from .design import MODELS as M
from .worker import OUT, save, load
from .stats import cluster_ci, delta, ranks, leave_out, describe


def groups(ids):
    result = []
    for t, i in ids:
        unit = i.rsplit("-c",1)[0] if t == "alfworld" else i.rsplit("_",1)[-1] if t == "musique" else i
        result.append(t+"/"+unit)
    return result


def records(z, name, pred=lambda x: True, column="success"):
    buf = {}
    for r in rows(z, name):
        if not pred(r):
            continue
        k = key(r)
        require(k not in buf and r[column] is not None, (name,k))
        buf[k] = float(r[column])
    return buf


def matrix(values, ids):
    return np.array([[[values[t,i,w,r] for r in M] for w in M] for t,i in ids])


def attribution(z):
    data = defaultdict(dict)
    for row in rows(z, "E4/summaries.jsonl"):
        t, i, w = row["task"], row["instance_id"], row["writer"]
        if primary(t,i):
            data[t,i][w] = row["text"]
    report = {}
    for variant in ("first12","middle12","format","full"):
        x, y, ts, gs = [], [], [], []
        for k in sorted(data):
            docs = [data[k][w] for w in M]
            toks = [re.findall("[a-z]+", doc.lower()) for doc in docs]
            if min(map(len,toks)) < 12:
                continue
            for w, raw, words in zip(M,docs,toks):
                if variant == "full":
                    val = raw
                elif variant == "format":
                    val = [len(raw.split()),len(raw),len(raw.splitlines()),
                           sum(c.isupper() for c in raw),sum(c.isdigit() for c in raw),
                           *[raw.count(c) for c in ".;:,-*/#()[]"]]
                else:
                    start = 0 if variant=="first12" else (len(words)-12)//2
                    val = " ".join(words[start:start+12])
                x.append(val)
                y.append(w)
                ts.append(k[0])
                gs.extend(groups([k]))
        ts, y, gs = np.array(ts),np.array(y),np.array(gs)
        report[variant] = {}
        for task in TASKS:
            hold = ts==task
            train_x = [v for v, keep in zip(x, ~hold) if keep]
            test_x = [v for v, keep in zip(x, hold) if keep]
            if variant == "format":
                norm = StandardScaler().fit(train_x)
                clf = LogisticRegression(C=10,max_iter=2000,random_state=13).fit(norm.transform(train_x),y[~hold])
                pred = clf.predict(norm.transform(test_x))
            else:
                pred = fit_char_ngram(train_x, y[~hold]).predict(test_x)
            a = cluster_ci(pred==y[hold],gs[hold])
            a.update(macro_f1=float(f1_score(y[hold],pred,average="macro")),
                     train_n=len(train_x), confusion=confusion_matrix(y[hold],pred,labels=list(M)).tolist())
            report[variant][task] = a
            print("E1", variant, task, a["n"], round(a["estimate"],4), flush=True)
    return dict(models=M, variants=report, known_exploratory="first12", n_excluded=982-len(y)//6)


def csv_rows(z, path):
    return list(csv.DictReader(io.StringIO(z.read(RESULT+path).decode())))


def familiarity(z, ids, base):
    xs = matrix(records(z,"E12/xsur.jsonl",column="xsur"),ids)
    y = matrix(base,ids)
    zscores = (xs-xs.mean((0,1)))/xs.std((0,1),ddof=1)
    out = {}
    for task in [*TASKS, "pooled"]:
        ix = [j for j,k in enumerate(ids) if k[0]==task or task=="pooled"]
        zmat = zscores[ix].mean(0)
        dc = zmat-zmat.mean(0)-zmat.mean(1)[:,None]+zmat.mean()
        out[task] = dict(n=len(ix), xsur=zmat.tolist(), success=y[ix].mean(0).tolist(),
                         raw_rank=ranks(-xs[ix].mean(0)), xsur_rank=ranks(-zmat),
                         success_rank=ranks(y[ix].mean(0)),
                         self_nll_z=cluster_ci(delta(zscores[ix]),groups([ids[j] for j in ix])),
                         centered_diagonal=np.diag(dc).tolist(),
                         own_rank=(1+np.sum(zmat<zmat.diagonal(),axis=0)).tolist(),
                         leave_one_out=leave_out(-zmat),
                         family_swaps={M[a]+"_"+M[b]:float((zmat[a,b]+zmat[b,a]-zmat[a,a]-zmat[b,b])/2)
                                       for a,b in [(0,1),(2,3)]})
    out["equal_task_rank"] = ranks(-np.mean([out[t]["xsur"] for t in TASKS],axis=0))
    out["legacy_normalizations"] = [v for v in csv_rows(z,"diagnostics/e12_xsur_byte_summary.csv")
                                    if v["scope"]=="pooled"]
    return out


def utility(z, ids, base):
    probes = records(z,"E5/runs.jsonl")
    alt = {b:records(z,"E7/runs.jsonl",lambda r:r["budget"]==b) for b in ("tight","loose")}
    require(all(set(v)==set(base) for v in alt.values()),"Budget cohort mismatch")
    bounds = {b:records(z,"E3/runs.jsonl",lambda r:r["condition"]==b) for b in ("none","full")}
    old = {r["task"]:r for r in csv_rows(z, "E4/equivalence.csv")}
    out = {}
    for task in [*TASKS, "pooled"]:
        keys = [k for k in ids if k[0]==task or task=="pooled"]
        m = matrix(base,keys)
        effect = delta(m)
        rec = dict(primary=cluster_ci(effect,groups(keys)), per_instance=describe(effect),
                   success=float(m.mean()), by_writer=m.mean((0,2)).tolist(), by_reader=m.mean((0,1)).tolist())
        if task!="pooled":
            require(abs(float(old[task]["estimate_pp"])-100*effect.mean())<1e-6,"Old Δ")
            require(abs(float(old[task]["p_tost"])-rec["per_instance"]["tost"])<1e-6,"TOST")
            rec["v1_holm"]=float(old[task]["primary_holm_p"])
            rec["bounds"]={b:{r:float(np.mean([v for (t,i,w,reader),v in data.items()
                                               if t==task and primary(t,i) and reader==r])) for r in M}
                           for b,data in bounds.items()}
        if task in TASKS[:2]:
            rec["probe"] = cluster_ci(delta(matrix(probes,keys)),groups(keys))
        for b,data in alt.items():
            values = delta(matrix(data,keys))
            rec[b]=cluster_ci(values,groups(keys))
            rec[b+"_minus_medium"]=cluster_ci(values-effect,groups(keys))
        out[task] = rec
    out["sensitivity"] = {f:csv_rows(z,"E4/"+f+".csv") for f in
                          ("alfworld_parse_abort_sensitivity","musique_source_split_sensitivity","episode_sensitivity")}
    out["abstention"]=json.loads(z.read(RESULT+"E4/lme_abstention_secondary.json"))
    return out


def run(selected):
    require(load(OUT/"audit.json")["source_sha256"]==SERVER,"Missing archive check")
    with snapshot() as z:
        base = records(z,"E4/runs.jsonl")
        ids = sorted({k[:2] for k in base if primary(*k[:2])})
        require(len(ids)==982,"Primary n")
        for exp in selected:
            if exp=="E1":
                result = attribution(z)
            elif exp=="E2":
                result = familiarity(z,ids,base)
            elif exp=="E3":
                result = utility(z,ids,base)
            else:
                from .review import extension, limitations
                result = (extension if exp=="E9" else limitations)(z,base)
            save(OUT/(exp+".json"),dict(source=SERVER, status="exploratory", **result))
            print(exp, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments",nargs="*",metavar="E1|E2|E3|E9|E10")
    args = parser.parse_args()
    require(set(args.experiments) <= {"E1","E2","E3","E9","E10"}, "Invalid stage")
    run(args.experiments or ["E2","E3","E1","E9","E10"])
