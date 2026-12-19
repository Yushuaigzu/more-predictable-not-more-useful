"""Score verified V2 results. No inference is made from partial runs."""
import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

from . import design as d
from .worker import OUT, load, save, verified, read_jobs, verify_rows, file_hash
from .phase_b import PILOT, TEST, get_writers, protocol
from .stats import adjusted, delta, describe, planning, weights, leave_out
from .audit import require


def analysis_version():
    files = [Path(__file__), Path(__file__).with_name("stats.py")]
    return {p.name: file_hash(p) for p in files}


def style_check(cases, writers):
    codes = np.array([[writers[w][i]["style"]["code"] for w in d.MODELS] for i in range(len(cases))])
    def classify(x):
        features = np.eye(6)[x].reshape(-1,24)
        labels = np.tile(np.arange(6),len(cases))
        ids = np.repeat(np.arange(len(cases)),6)
        pred = cross_val_predict(LogisticRegression(C=1., max_iter=1000), features, labels,
                                 groups=ids, cv=GroupKFold(n_splits=4))
        return float(np.mean(pred==labels))
    menu = np.array([case["menu"] for case in cases])
    positions = (codes[:,:,:,None]==menu[:,None,:,:]).argmax(-1)
    distinct = [len(set(map(tuple,row))) for row in codes]
    return dict(four_fraction=float(np.mean(np.asarray(distinct)>=4)),
                accuracy=classify(codes), position_accuracy=classify(positions),
                distinct_histogram={str(k):v for k,v in Counter(distinct).items()},
                most_common={w:[[list(code), n] for code, n in
                                Counter(map(tuple,codes[:,j].tolist())).most_common(3)]
                             for j,w in enumerate(d.MODELS)})


def note_features(text):
    # Remove the changing IDs to avoid scoring repeated entity names as convergence.
    return re.sub(r"[a-zA-Z]\d{2}", "#", text.lower())


def similarity(a,b):
    def trigrams(t):
        s = "  " + note_features(t) + "  "
        return {s[i:i+3] for i in range(len(s)-2)}
    x,y=trigrams(a),trigrams(b)
    return len(x&y)/len(x|y)


def note_diagnostics(cases, writers):
    summary = {}
    for arm in writers["M1"][0]["notes"]:
        notes = [row["notes"][arm] for w in d.MODELS for row in writers[w]]
        summary[arm] = dict(n=len(notes),mean_words=float(np.mean([x["words"] for x in notes])),
                            mean_chars=float(np.mean([x["chars"] for x in notes])),
                            first_ok=float(np.mean([len(x["raw"])==1 for x in notes])),
                            cut=float(np.mean([x["truncated"] for x in notes])))
        kept=[]
        for i,c in enumerate(cases):
            ids={v for layer in c["stages"][0] for edge in layer for v in edge}
            for w in d.MODELS:
                chars=writers[w][i]["notes"][arm]["note"].upper()
                kept.append(len(ids & set(re.findall(r"[A-Z]\d{2}",chars)))/len(ids))
        summary[arm]["node_recall"]=float(np.mean(kept))
    pairs = [("b50","turn2"),("turn2","turn3"),("turn3","turn4"),("turn4","turn5"),("turn5","fresh5")]
    similarity_by_step = {}
    for a,b in pairs:
        aligned, other = [],[]
        for i in range(len(cases)):
            notes = [writers[w][i]["notes"] for w in d.MODELS]
            for w in range(6):
                for v in range(6):
                    s = similarity(notes[w][a]["note"],notes[v][b]["note"])
                    (aligned if w==v else other).append(s)
        similarity_by_step[a+"_"+b] = dict(same=float(np.mean(aligned)),other=float(np.mean(other)))
    return summary, similarity_by_step


def aggregate(cases, writers, readers):
    n = len(cases)
    ids = {case["uid"]:i for i,case in enumerate(cases)}
    jobs = list(read_jobs(cases,writers))
    cubes = {k:np.full((n,6,6),np.nan) for k in d.COND}
    refs = {k:np.full((n,6),np.nan) for k in d.BASE}
    parse = {}
    for j, mid in enumerate(d.MODELS):
        verify_rows(readers[mid], jobs)
        rates = {k:[] for k in (*d.BASE,*d.COND)}
        for r in readers[mid]:
            k, i = r["condition"], ids[r["uid"]]
            rates[k].append(r["answer"] is not None)
            hit = float(r["answer"] == cases[i]["answer"])
            if k in d.BASE:
                refs[k][i,j] = hit
            else:
                cubes[k][i,d.MODELS.index(r["writer"]),j] = hit
        parse[mid] = {k:float(np.mean(v)) for k,v in rates.items()}
    require(all(np.isfinite(a).all() for a in [*cubes.values(), *refs.values()]), "Incomplete matrices")
    effects = {k:delta(v) for k,v in cubes.items()}
    arms = {}
    for k, v in cubes.items():
        m = v.mean(0)
        arms[k]=dict(matrix=m.tolist(),acc=float(m.mean()),effect=describe(effects[k]),
                     raw_diagonal_minus_others=float(m.diagonal().mean()-m[~np.eye(6,dtype=bool)].mean()),
                     domain={domain:describe(effects[k][[c["domain"]==domain for c in cases]])
                             for domain,_ in d.DOMAINS})
    comparisons = dict(E5=("implicit","explicit"),E6=("b5","b50"),
                       E7=("turn5","fresh5"),E8=("own_label","other_label"))
    secondary = {}
    for k,(a,b) in comparisons.items():
        x=describe(effects[a]-effects[b])
        x.pop("decision")
        x.update(arms=[a,b],mean_performance_difference=float(np.mean(cubes[a]-cubes[b])))
        secondary[k] = x
    for k,p in adjusted({k:v["p"] for k,v in secondary.items()}).items():
        secondary[k]["holm"]=p
    check = style_check(cases,writers)
    if cases[0]["uid"].startswith((PILOT+"-",TEST+"-")):
        check["ballots"] = {m:dict(tie_rate=float(np.mean([r["style"]["tie"] for r in writers[m]])),
                                    positions=dict(Counter(x for r in writers[m] for x in r["style"]["raw"])))
                            for m in d.MODELS}
    power = planning(effects["explicit"]) if cases[0]["uid"].startswith(("pilot-",PILOT+"-")) else None
    gates = dict(no_note=float(refs["none"].mean())<=.4,
                 table_range=.40<=float(refs["table"].mean())<=.95,
                 explicit_range=.40<=arms["explicit"]["acc"]<=.95,
                 diversity=check["four_fraction"]>=.7, identified=check["accuracy"]>=.3,
                 parsed=min(v["explicit"] for v in parse.values())>=.98)
    if power is not None:
        gates["power"]=power["passed"]
    note_summary, similarity_by_step = note_diagnostics(cases,writers)
    return dict(n=n,read_count=len(jobs)*6, parse=parse, arms=arms,secondary=secondary,
                no_family=describe((cubes["explicit"]*weights(cross_only=True)).sum((1,2))),
                leave_out=leave_out(cubes["explicit"].mean(0)), controls={k:float(x.mean()) for k,x in refs.items()},
                writer_check=check, budgets=note_summary, similarity=similarity_by_step,
                gates=gates,power=power,proceed=bool(power is not None and all(gates.values())))


def score(folder):
    lock=load(folder/"analysis_lock.json")
    require(lock["sha256"]==analysis_version(), "Scoring code changed")
    cases=load(folder/"cases.json")
    spec=protocol(folder.name,cases)
    require(load(folder/"protocol.json")==spec,"Invalid protocol")
    h=spec["protocol"]
    require(load(folder/"lock.json")["protocol"]==h==lock["protocol"],"Lock mismatch")
    require(load(folder/"verified.json")["protocol"]==h,"Missing verified reads")
    checks = {}
    for m in d.MODELS:
        item=load(folder/f"check_{m}.json")
        agree=sum(x==y for x,y in zip(item["a"],item["b"]))
        require(item["protocol"]==h and len(item["a"])==len(item["b"])==50 and agree>=49,"Repeat check")
        checks[m]=agree
    writers=get_writers(folder,cases,h)
    readers={r:verified(folder,"read",r,h) for r in d.MODELS}
    summary=aggregate(cases,writers,readers)
    summary.update(protocol=h,cohort=folder.name,repeats=checks,analysis=lock["sha256"])
    save(folder/"score.json",summary,exclusive=True)
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=(PILOT,TEST))
    s=score(OUT/ap.parse_args().split)
    print(s["n"],s["gates"],s["proceed"])
