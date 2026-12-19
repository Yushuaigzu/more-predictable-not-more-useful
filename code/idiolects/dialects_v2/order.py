"""Exact edge-string order controls, with an out-of-sample notation policy."""
import re
import numpy as np

from . import design as d, worker as w, phase_b as b, phase_c as c, phase_d as q, notation as n
from . import verify_results as independent
from .audit import require

SPLIT="order"
N=160
d.SEEDS[SPLIT]=331662
LINKS=(" "," -> ","-","->",":","→")
MODES=("shuffled","aligned","adjacent","compact")
PAIRS=(("adjacent","shuffled"),("aligned","shuffled"),("adjacent","aligned"),("compact","adjacent"))
UNIT=26


def overlap(cases):
    def key(case):
        return d.digest([sorted(row) for row in case["stages"][0]])
    keys={key(x) for x in cases}
    require(len(keys)==len(cases),"Repeated materials")
    checked={}
    for split,count in [("pilot",24),(b.PILOT,24),(c.PILOT,24),(n.SPLIT,n.N),(q.PILOT,24)]+[
            (q.TEST,s) for s in range(160,801,8)]:
        seen=[key(x) for x in d.worlds(split,count)]
        require(len(set(seen))==count and not keys.intersection(seen),"Overlap "+split)
        checked[f"{split}_{count}"]=d.digest(seen)
    return checked


def policy():
    root=w.OUT/n.SPLIT
    score=w.load(root/"score.json")
    prev=w.load(root/"independent.json")
    require(prev["verified"] and prev["score_sha256"]==w.file_hash(root/"score.json") and
            score["records"]==32640,"Verify calibration data first")
    valid={x["template"][0]:x for x in score["by_template"] if x["template"][1:]==["; ","chain"]}
    require(set(valid)==set(LINKS),"Incomplete connector list")
    hits=np.array([valid[s]["native"]["by_reader"] for s in LINKS])
    return dict(training_sha256=prev["score_sha256"],individual=hits.argmax(0).tolist(),
                common=int(hits.mean(1).argmax()),training_accuracy=hits.tolist(),connectors=list(LINKS))


def displays(case,link):
    edges=case["stages"][0]
    rows=[d.trace(edges,a) for a,b in edges[0]]
    original=[(a,b) for layer in edges for a,b in layer]
    aligned=[(row[i],row[i+1]) for i in range(3) for row in rows]
    adjacent=[(row[i],row[i+1]) for row in rows for i in range(3)]
    require(link in LINKS and sorted(original)==sorted(aligned)==sorted(adjacent),"Missing unordered edges")
    out={}
    for mode,units in zip(MODES,(original,aligned,adjacent,rows)):
        text=" ".join(link.join(v)+";" for v in units)
        ids=re.findall(r"[A-Z][0-9]{2}",text)
        require(ids==[item for unit in units for item in unit],"Incorrect ID sequence")
        if mode=="compact":
            decoded=[(ids[i],ids[i+1]) for i in range(16) if i%4!=3]
            require(len(ids)==16 and sorted(decoded)==sorted(original),"Wrong path semantics")
        else:
            require(len(ids)==24,"Wrong endpoint count")
            require(sorted(text[:-1].split("; "))==sorted(link.join(v) for v in original),"String mismatch")
        out[mode]=text
    require(len({(len(out[a]),len(out[a].split())) for a in MODES[:3]})==1,"Text length mismatch")
    return out


def jobs(case):
    for arm in d.BASE:
        note="(none)" if arm=="none" else d.table(case["stages"][0])
        yield case["uid"],arm,"-",d.reader(case,arm,note)
    for j,link in enumerate(LINKS):
        for mode,text in displays(case,link).items():
            yield case["uid"],mode,str(j),d.reader(case,"explicit",text)


def group(cases,i,j):
    return [job for case in cases[i:j] for job in jobs(case)]


def interval(y):
    a=independent.interval(y)
    return {k:a[k] for k in ("n","estimate","ci95")}


def matrix(cases,readers):
    n=len(cases)
    rows=group(cases,0,n)
    require(len(rows)==UNIT*n,"Layout changed")
    truth=[independent.gold(x)[0] for x in cases]
    y=np.full((n,UNIT,6),np.nan)
    counts={}
    for j,m in enumerate(d.MODELS):
        w.verify_rows(readers[m],rows)
        seen={}
        for i,t in enumerate(readers[m]):
            require(t["raw"] in list("ABCD") and seen.setdefault(t["prompt_sha256"],t["raw"])==t["raw"],
                    "Missing or inconsistent answer")
            world,cell=divmod(i,UNIT)
            y[world,cell,j]=int(t["raw"]==truth[world])
        counts[m]=len(seen)
    require(np.all(np.isfinite(y)),"Incomplete observations")
    mat=y[:,2:].reshape(n,6,4,6)
    return {key:mat[:,:,i,:] for i,key in enumerate(MODES)},y[:,:2],counts


def summarize(cases,readers,plan):
    arms,control,counts=matrix(cases,readers)
    result=dict(n=len(cases),records=len(cases)*UNIT*6,unique_prompts=counts,
                controls={key:interval(control[:,i].mean(1)) for i,key in enumerate(d.BASE)},
                arms={},comparisons={},exploratory=True)
    def describe(x):
        return dict(worlds=interval(x.mean((1,2))),
                    by_reader=[interval(v) for v in x.mean(1).T],
                    by_connector=[interval(v) for v in x.mean(2).T],
                    by_domain={domain:interval(x[[c["domain"]==domain for c in cases]].mean((1,2)))
                               for domain,names in d.DOMAINS},matrix=x.mean(0).tolist())
    for k,x in arms.items():result["arms"][k]=describe(x)
    for a,z in PAIRS:result["comparisons"][a+"_minus_"+z]=describe(arms[a]-arms[z])
    chosen=arms["compact"][:,plan["individual"],np.arange(6)]
    fixed=arms["compact"][:,plan["common"],:]
    result["adaptation"]=dict(individual=interval(chosen.mean(1)),common=interval(fixed.mean(1)),
                              paired=interval((chosen-fixed).mean(1)),
                              by_reader=[interval(v) for v in (chosen-fixed).T])
    return result
