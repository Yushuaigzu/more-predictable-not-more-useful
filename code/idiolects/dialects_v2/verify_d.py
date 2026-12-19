"""Independent D reconstruction, including a reader's own mistakes and every hidden path."""
import argparse
from collections import Counter,defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from . import route_check,diagnostics,worker as w,notation
from .audit import require
from .verify_results import (MODELS,ARMS,BASE,DIFFS,fit,interval,compare,close,check_power,gold)
from .worker import load,save,file_hash


def reconstruction(folder,cases,summary):
    mode=summary["method"]
    layers={"two_one":["02","23"],"one_one_one":["01","12","23"]}[mode]
    width=92*4*len(layers)
    n=len(cases)
    idx={c["uid"]:i for i,c in enumerate(cases)}
    require(n==len(idx)==summary["n"] and summary["read_count"]==n*6*width and
            summary["endpoint_count"]==n*1776,"Unexpected sample or path count")
    for world in cases:gold(world)
    keys=(*BASE,*ARMS)
    path_hits={k:np.full((n,1 if k in BASE else 6,6,4),-1,dtype=np.int8) for k in keys}
    declarations={k:np.full((n,6,6,4),-1,dtype=np.int8) for k in ("explicit","own_label","other_label")}
    groups=defaultdict(Counter)
    repeated={}
    shared={}
    for j,m in enumerate(MODELS):
        rows=w.verified(folder,"read",m,summary["protocol"])
        require(len(rows)==n*width,"Incomplete response file")
        seen=Counter()
        letters={k:Counter() for k in keys}
        for rise in range(0,len(rows),width):
            part=rows[rise:rise+width]
            uid=part[0]["uid"]
            i=idx[uid]
            c=cases[i]
            signature=w.d.digest([(x["condition"],x["writer"],x["prompt_sha256"]) for x in part])
            require(shared.setdefault(uid,signature)==signature,"Materials inconsistent between readers")
            answers={}
            for x in part:
                p=x["prompt_sha256"]
                require(answers.setdefault(p,x["raw"])==x["raw"],"Reader disagreed with cached answer")
                seen[p]+=1
                letters[x["condition"]][x["raw"]]+=1
            tables=route_check.decode(c,part,layers)
            require(len(tables)==92,"Unexpected presentations")
            for (k,writer,missing),choice in tables.items():
                if k in BASE:
                    require(writer=="-","Bad control")
                    a=0
                else:a=MODELS.index(writer)
                g=c["stages"][{"turn3":2,"turn5":4,"fresh5":4}.get(k,0)]
                starts=sorted(dict(g[0]))
                require((k=="implicit" and missing in starts) or (k!="implicit" and missing=="-"),
                        "Inconsistent hidden-edge key")
                for z,src in enumerate(starts):
                    if missing!="-" and missing!=src:continue
                    out=route_check.evaluate(g,choice,src,mode)
                    require(path_hits[k][i,a,j,z]==-1,"Duplicate endpoint")
                    path_hits[k][i,a,j,z]=out["endpoint"]
                    groups[k].update(out)
                    groups[k]["n"]+=1
                    if k in declarations:
                        via=choice["02",src] if mode=="two_one" else choice["12",choice["01",src]]
                        end=choice["23",via]
                        declarations[k][i,a,j,z]=c["options"][0].index(end)
        require(len(seen)==summary["requests"][m]["unique"] and len(rows)==summary["requests"][m]["total"],
                "Inconsistent prompts")
        repeated[m]=dict(unique_prompts=len(seen),duplicated_groups=sum(t>1 for t in seen.values()),
                         text_disagreement=0,answer_disagreement=0,explicit_answer_disagreement=0)
        for k,vals in letters.items():
            require(dict(vals)==summary["positions"][m][k] and summary["parse"][m][k]==1.,"Bad answer counts")
    for k,t in groups.items():
        require(t["n"]==summary["paths"][k]["n"] and np.all(path_hits[k]>=0),"Unscored path")
        for stat,total in t.items():
            if stat!="n":close(total/t["n"],summary["paths"][k][stat],stat)
    changes={}
    for a,b in [("own_label","other_label"),("own_label","explicit"),("other_label","explicit")]:
        changed=declarations[a]!=declarations[b]
        changes[a+"__"+b]=dict(n=changed.size,invalid=0,changed=int(changed.sum()),
                               changed_given_valid=float(changed.mean()))
    return {k:x.mean(axis=3) for k,x in path_hits.items()},changes,repeated


def check_gates(cases,writers,cubes,summary):
    features=[]
    n=len(cases)
    counts=Counter()
    for i in range(n):
        panel=[]
        for m in MODELS:
            r=writers[m][i]
            require(r["uid"]==cases[i]["uid"],"Wrong material")
            code=tuple(r["style"]["code"])
            panel.append(code)
            features.append([float(q==value) for q in code for value in range(6)])
        counts[str(len(set(panel)))]+=1
    ids=np.tile(np.arange(6),n)
    groups=np.arange(n*6)//6
    X=np.array(features)
    hits=0
    for train,test in GroupKFold(4).split(X,ids,groups):
        fit_model=LogisticRegression(max_iter=1000,C=1.).fit(X[train],ids[train])
        hits+=int((fit_model.predict(X[test])==ids[test]).sum())
    acc=hits/(n*6)
    four=sum(v for k,v in counts.items() if int(k)>=4)/n
    check=summary["writer_check"]
    close(check["accuracy"],acc,"Attribution")
    close(check["four_fraction"],four,"Diversity")
    require(counts==check["distinct_histogram"],"Variant counts")
    flags=dict(no_note=cubes["none"].mean()<=.4,table_range=.40<=cubes["table"].mean()<=.95,
               explicit_range=.40<=cubes["explicit"].mean()<=.95,identified=acc>=.3,
               diversity=four>=.7,parsed=True)
    if summary["power"] is not None:
        flags["power"]=summary["power"]["passed"]
    require(flags==summary["gates"] and summary["proceed"]==("power" in flags and all(flags.values())),
            "Decision disagrees with observed quality gates")


def run(folder,extra=True):
    receipt,summary=route_check.receipt(folder)
    cases=load(folder/"cases.json")
    n=len(cases)
    reserved=load(folder/"lock.json")
    require(reserved["n"]==n and reserved["bridge"]["selected"]==summary["method"] and
            load(folder/"analysis_lock.json")["sha256"]==summary["analysis"],"Lock violation")
    writers={m:w.verified(folder,"write",m,summary["protocol"]) for m in MODELS}
    cubes,changes,repeated=reconstruction(folder,cases,summary)
    check_gates(cases,writers,cubes,summary)
    dx={}
    for k,y in cubes.items():
        for mid in MODELS:
            close(1.,summary["parse"][mid][k],"Parsing "+mid+k)
        if k in BASE:
            close(y.mean(),summary["controls"][k],"Calibration "+k)
            continue
        dx[k]=fit(y)
        arm=summary["arms"][k]
        close(y.mean(0),arm["matrix"],k+" matrix")
        close(y.mean(),arm["acc"],k+" average")
        compare(interval(dx[k]),arm["effect"],k)
        for domain,rec in arm["domain"].items():
            ix=[j for j,v in enumerate(cases) if v["domain"]==domain]
            require(len(ix)*2==n,"Unequal domains")
            compare(interval(dx[k][ix]),rec,k+domain)
        diag=y.diagonal(axis1=1,axis2=2)
        off=(y.sum()-diag.sum())/(30*n)
        close(diag.mean()-off,arm["raw_diagonal_minus_others"],k+" raw diagonal")
    adjusted={}
    overall={}
    for k,(a,b) in DIFFS.items():
        item=interval(dx[a]-dx[b])
        candidate=summary["secondary"][k]
        compare(item,candidate,k)
        overall[k]=interval((cubes[a]-cubes[b]).mean((1,2)))
        close(overall[k]["estimate"],candidate["mean_performance_difference"],k+" mean difference")
        adjusted[k]=item["p"] if item["p"] is not None else 1.
    ordered=sorted(adjusted,key=adjusted.get)
    for j,k in enumerate(ordered):
        q=min(1.,max((4-i)*adjusted[ordered[i]] for i in range(j+1)))
        close(q,summary["secondary"][k]["holm"],k+" Holm")
    primary=cubes["explicit"]
    compare(interval(fit(primary,cross_only=True)),summary["no_family"],"Remove same family")
    leave={}
    for j,m in enumerate(MODELS):
        part=np.delete(np.delete(primary,j,axis=1),j,axis=2)
        x=fit(part,[v for v in MODELS if v!=m])
        close(x.mean(),summary["leave_out"][m]["delta"],"Leave out "+m)
        leave[m]=interval(x)
    if summary["power"] is not None:
        check_power(dx["explicit"],summary["power"])
        require(summary["proceed"]==all(summary["gates"].values()),"Release mismatch")
    panel={m:{k:float(cubes[k][:,:,j].mean()) for k in cubes} for j,m in enumerate(MODELS)}
    result=dict(cohort=folder.name,n=n,records=summary["read_count"],endpoints=summary["endpoint_count"],
                verified=True,score_sha256=receipt["score"],primary=interval(dx["explicit"]),reader_accuracy=panel,
                leave_out=leave,mean_contrasts=overall,gates=summary["gates"])
    save(folder/"independent.json",result)
    print(folder.name,"independently verified",n,"worlds",summary["read_count"],"answers",flush=True)
    if extra:
        curves=diagnostics.writing(cases,writers,cubes)
        steps=diagnostics.continuity(writers)
        for k,values in summary["similarity"].items():
            for field in ("same","other"):
                close(values[field],steps[k][field],k+field)
        out=dict(cohort=folder.name,score_sha256=receipt["score"],status="exploratory",
                 writing=curves,stability=steps,duplicate_check=dict(by_reader=repeated),labels=changes)
        save(folder/"diagnostics.json",out)
        held=notation.stability(notation.calibrate(),folder.name)
        save(folder/"notation_holdout.json",held)
        print("Held-out notation identification",held["total"],flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("pilot-d","test-d"))
    run(w.OUT/p.parse_args().split)
