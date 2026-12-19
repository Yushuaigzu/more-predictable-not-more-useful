"""Rebuild order contrasts from the prompts actually sent, including token usage."""
from collections import Counter
import json
import re
import sqlite3

import numpy as np

from . import design as d, worker as w, deployments,verify_results as check,route_check
from .audit import require

MODES=("shuffled","aligned","adjacent","compact")


def snapshot():
    # The study has only readers. Retain all attempts for the six submitted reading jobs.
    root=w.OUT/"order"
    current=deployments.collect(root)
    current["attempts"]={k:v for k,v in current["attempts"].items() if k.startswith("read_")}
    current["stage"]="read"
    current["pending"]=[[f"mi2_order_{current['protocol'][:10]}_"+k,x["state"]]
                        for k,x in current["attempts"].items() if x["state"]!="done"]
    w.save(root/"deployments.json",current)
    print("order deployments",len(current["attempts"]),"pending",len(current["pending"]),flush=True)
    return current


def records(job):
    files=list((d.ROOT.parent/"cache/dialects_v2").glob(job+"*.sqlite"))
    require(len(files)==1,"Unrecognized order cache")
    data={}
    with sqlite3.connect(files[0].resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        for (v,) in db.execute("SELECT v FROM cache"):
            rec=json.loads(v)
            req=rec["request"]
            if req["sample"]!=0:continue
            prompt=req["messages"][0]["content"]
            text=prompt.split("Notes:\n",1)[1].split("\nWhich ",1)[0]
            key=d.digest(prompt)
            require(key not in data,"Changed parameters for same prompt")
            data[key]=(text,rec["response"]["usage"]["prompt_tokens"],rec["letter"])
    return data


def verify_notes(c,link,notes):
    g=c["stages"][0]
    paths=[]
    for src,y in g[0]:
        z=dict(g[1])[y]
        paths.append([src,y,z,dict(g[2])[z]])
    pair_lists=[[list(e) for layer in g for e in layer],
                [[path[i],path[i+1]] for i in range(3) for path in paths],
                [[path[i],path[i+1]] for path in paths for i in range(3)],paths]
    units=[]
    for name,target in zip(MODES,pair_lists):
        raw=notes[name]
        require(raw.endswith(";"),"Missing delimiter")
        pieces=raw[:-1].split("; ")
        require(pieces==[link.join(ids) for ids in target],"Prompt ordering or character mismatch")
        require(len(re.findall("[A-Z][0-9]{2}",raw))==(16 if name=="compact" else 24),"Incorrect IDs")
        units.append(Counter(pieces))
    require(units[0]==units[1]==units[2],"Changed clauses")
    require(len({(len(notes[k]),len(notes[k].split())) for k in MODES[:3]})==1,"Changed length")


def summary(values):
    result=check.interval(values)
    return {k:result[k] for k in ("n","estimate","ci95")}


def compare(values,rec):
    obs=summary(values)
    for k,x in obs.items():check.close(x,rec[k],"Order contrast "+k)


def verify():
    folder=w.OUT/"order"
    receipt,result=route_check.receipt(folder)
    cases=w.load(folder/"cases.json")
    n=len(cases)
    selection=w.load(folder/"protocol.json")["policy"]
    delimiters=selection["connectors"]
    require(len(delimiters)==6 and n==result["n"] and result["records"]==26*n*6,"Bad order panel size")
    lookup={c["uid"]:i for i,c in enumerate(cases)}
    gold=[check.gold(c)[0] for c in cases]
    outputs={k:np.full((n,6,6),-1,dtype=np.int8) for k in MODES}
    tokens=np.full((n,6,6,4),-1,dtype=np.int32)
    base=np.full((n,6,2),-1,dtype=np.int8)
    for j,m in enumerate(d.MODELS):
        rows=w.verified(folder,"read",m,receipt["protocol"])
        source=records(w.load(folder/f"read_{m}.json")["job"])
        require(len(rows)==n*26 and len(source)==result["unique_prompts"][m],"Different number of unique prompts")
        texts={}
        for t in rows:
            i=lookup[t["uid"]]
            k=t["condition"]
            text,count,letter=source[t["prompt_sha256"]]
            require(t["answer"]==t["raw"]==letter in list("ABCD"),"Cached answer differs")
            if k in ("none","table"):
                require(text==("(none)" if k=="none" else d.table(cases[i]["stages"][0])),"Control changed")
                base[i,j,int(k=="table")]=int(letter==gold[i])
            else:
                l=int(t["writer"])
                require(outputs[k][i,j,l]==-1,"Repeated outcome")
                outputs[k][i,j,l]=int(letter==gold[i])
                tokens[i,j,l,MODES.index(k)]=count
                texts.setdefault((i,l),{})[k]=text
        for (i,l),notes in texts.items():
            verify_notes(cases[i],delimiters[l],notes)
    require(np.all(tokens>0) and np.all(base>=0),"Missing data")
    for j,k in enumerate(("none","table")):
        compare(base[:,:,j].mean(1),result["controls"][k])
    matched=np.ptp(tokens[:,:,:,:3],axis=-1)==0
    den=matched.sum(axis=(1,2))
    sensitivity={}
    for k,x in outputs.items():
        compare(x.mean(axis=(1,2)),result["arms"][k]["worlds"])
        check.close(x.mean(axis=0).T,result["arms"][k]["matrix"],"Reader matrix")
    for a,b in [("adjacent","shuffled"),("aligned","shuffled"),("adjacent","aligned"),("compact","adjacent")]:
        key=a+"_minus_"+b
        diff=outputs[a]-outputs[b]
        compare(diff.mean(axis=(1,2)),result["comparisons"][key]["worlds"])
        if a!="compact":
            val=(diff*matched).sum((1,2))
            sensitivity[key]=summary(val[den>0]/den[den>0])
    train=np.asarray(selection["training_accuracy"])
    require(selection["individual"]==train.argmax(0).tolist() and selection["common"]==train.mean(1).argmax(),
            "Selection changed")
    y=outputs["compact"]
    personalized=np.stack([y[:,j,k] for j,k in enumerate(selection["individual"])],axis=1)
    uniform=y[:,:,selection["common"]]
    compare((personalized-uniform).mean(1),result["adaptation"]["paired"])
    out=dict(verified=True,score_sha256=receipt["score"],n=n,records=result["records"],
             token_matched=int(matched.sum()),comparisons=matched.size,matched_by_reader=matched.sum((0,2)).tolist(),
             token_gap_max=int(np.ptp(tokens[:,:,:,:3],axis=-1).max()),token_sensitivity=sensitivity,
             prompt_token_mean={k:tokens[:,:,:,j].mean((0,2)).tolist() for j,k in enumerate(MODES)})
    w.save(folder/"independent.json",out)
    print("Order verification",out["records"],"matched",out["token_matched"],"/",matched.size,flush=True)
    return out


if __name__=="__main__":
    verify()
