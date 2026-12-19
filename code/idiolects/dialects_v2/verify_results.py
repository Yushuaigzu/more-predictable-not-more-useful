"""Independent checks using graph traversal, indexed raw answers and a least-squares fit.

Only open individual answers after a complete, scored batch exists. Do not
import the production estimators, prompt parser or release code.
"""
import argparse
from collections import Counter
import math
import re
import numpy as np
from scipy import stats

from .worker import OUT, load, save, file_hash
from .audit import require
from idiolects import config

MODELS=tuple("M"+str(i) for i in range(1,7))
ARMS=("explicit","implicit","own_label","other_label","b50","b30","b20","b10","b5","turn3","turn5","fresh5")
BASE=("none","table")
DIFFS={"E5":("implicit","explicit"),"E6":("b5","b50"),"E7":("turn5","fresh5"),"E8":("own_label","other_label")}


def close(a,b,what):
    if a is None or b is None:
        require(a is b,what)
    else:
        require(np.allclose(a,b,atol=2e-10,rtol=2e-10),what)


def gold(c):
    out=[]
    for t,edges in enumerate(c["stages"]):
        require(len(edges)==3 and len(c["options"][t])==4,"Bad world")
        trail=[c["start"]]
        for layer in edges:
            nxt=[dst for src,dst in layer if src==trail[-1]]
            require(len(nxt)==1,"Bad path")
            trail.append(nxt[0])
        if t==0:
            visible={v for u,v in edges[1] if u!=trail[1]}
            require({u for u,v in edges[2]}-visible=={trail[2]},"No unique implied link")
        require(set(c["options"][t])=={v for u,v in edges[2]},"Bad options")
        out.append("ABCD"[c["options"][t].index(trail[-1])])
    require(len(out)==5 and set(out)=={c["answer"]},"Incorrect key")
    return out


def parse(text):
    s=text.strip().upper()
    if len(s)==2 and s[-1] in ".!,;:。":
        s=s[:-1]
    return s if len(s)==1 and s in "ABCD" else None


def observed(folder,cases):
    ids={v["uid"]:i for i,v in enumerate(cases)}
    require(len(cases)==len(ids),"Duplicate IDs")
    labels=[gold(c) for c in cases]
    N=len(cases)
    cubes={k:np.full((N,6 if k in ARMS else 1,6),-1,dtype=np.int8) for k in ARMS+BASE}
    fail=Counter()
    invalid={}
    common={}
    for rid,m in enumerate(MODELS):
        path=folder/f"read_{m}.json"
        require(file_hash(path)==load(folder/f"read_{m}.done.json")["sha256"],"Read digest")
        data=load(path)
        require(data["model"]==m and len(data["rows"])==74*N,"Incomplete response set")
        unparsed=Counter()
        for row in data["rows"]:
            k=row["condition"]
            i=ids[row["uid"]]
            if k in ARMS:
                j=MODELS.index(row["writer"])
            else:
                require(k in BASE and row["writer"]=="-","Baseline key")
                j=0
            digest=row["prompt_sha256"]
            key=i,k,j
            require(common.setdefault(key,digest)==digest,"Unmatched prompts across readers")
            require(cubes[k][i,j,rid]==-1,"Repeated cell")
            letter=parse(row["raw"])
            require(letter==row["answer"],"Parsing mismatch")
            if letter is None:
                fail[m,k]+=1
                if k=="explicit":
                    category=("letter_plus_text" if re.match(r"^[A-D](?:\W|$)",row["raw"].strip()) else "other")
                    unparsed[category]+=1
            t=2 if k=="turn3" else 4 if k in ("turn5","fresh5") else 0
            cubes[k][i,j,rid]=int(letter==labels[i][t])
        invalid[m]=dict(unparsed)
    require(all((v>=0).all() for v in cubes.values()),"Missing cells")
    return cubes,fail,invalid


def fit(cubes,models=MODELS,cross_only=False):
    # Read family membership from the roster, using the final model as the reference.
    family={m:config.models()[m]["family"] for m in models}
    X=[]
    for i,u in enumerate(models):
        for j,v in enumerate(models):
            same=u!=v and family[u]==family[v]
            X.append([1,*[u==t for t in models[:-1]],*[v==t for t in models[:-1]],same,u==v])
    design=np.asarray(X,float)
    mask=~design[:,-2].astype(bool) if cross_only else np.ones(len(X),bool)
    if cross_only:
        design=np.delete(design,-2,axis=1)
    y=cubes.reshape(len(cubes),-1).T.astype(float)
    coef,_,rank,_=np.linalg.lstsq(design[mask],y[mask],rcond=None)
    require(rank==design.shape[1],"Rank-deficient fit")
    return coef[-1]


def interval(y):
    y=np.asarray(y,float)
    n=len(y)
    if n<2 or np.std(y)<1e-12:
        return dict(n=n,estimate=float(y.mean()) if n else None,ci95=None,p=None,tost=None)
    t=stats.ttest_1samp(y,0.)
    eq=max(stats.ttest_1samp(y,-.02,alternative="greater").pvalue,
           stats.ttest_1samp(y,.02,alternative="less").pvalue)
    return dict(n=n,estimate=float(y.mean()),ci95=list(map(float,t.confidence_interval())),
                p=float(t.pvalue),tost=float(eq))


def compare(rebuilt,original,label):
    for k in ("n","estimate","ci95","p","tost"):
        close(rebuilt[k],original[k],f"{label} {k}")


def check_power(x,plan):
    sd=float(np.std(x,ddof=1))
    if sd<1e-12:
        require(plan["n"] is None and not plan["passed"],"Degenerate power")
        return
    bound=sd/math.sqrt(stats.chi2.ppf(.10,len(x)-1)/(len(x)-1))
    close(bound,plan["upper_sd"],"Variance bound")
    candidate=max(160,8*math.ceil(((stats.norm.isf(.025)+stats.norm.isf(.10))*bound/.02)**2/8))
    for trial in plan["trials"]:
        require(trial["n"]==candidate and candidate<=800,"Power sequence")
        rng=np.random.default_rng(13)
        picks=rng.integers(len(x),size=(2000,candidate))
        y=.02+(x[picks]-x.mean())*(bound/sd)
        statistic=np.sqrt(candidate)*y.mean(1)/y.std(1,ddof=1)
        empirical=float(np.mean(np.abs(statistic)>stats.t.isf(.025,candidate-1)))
        close(empirical,trial["power"],"Power simulation")
        if empirical>=.9:
            break
        candidate+=8
    require(plan["n"]==candidate and plan["passed"]==(candidate<=800),"Sample size")
    if plan["passed"]:
        require(plan["trials"][-1]["n"]==candidate and plan["trials"][-1]["power"]>=.90,"Insufficient power")


def run(folder):
    require((folder/"score.json").exists() and (folder/"verified.json").is_file(),"No completed score")
    summary=load(folder/"score.json")
    if (folder/"receipt.json").exists():
        receipt=load(folder/"receipt.json")
        require(receipt["score"]==file_hash(folder/"score.json") and
                receipt["verified"]==file_hash(folder/"verified.json"),"Invalid receipt")
    cases=load(folder/"cases.json")
    n=len(cases)
    require(load(folder/"lock.json")["n"]==summary["n"]==n and summary["read_count"]==444*n,"Bad n")
    cubes,fail,invalid=observed(folder,cases)
    dx={}
    for k,y in cubes.items():
        for mid in MODELS:
            close(1-fail[mid,k]/(n*y.shape[1]),summary["parse"][mid][k],"Parsing "+mid+k)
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
    invalid_n={m:{k:fail[m,k] for k in cubes} for m in MODELS}
    out=dict(cohort=folder.name,n=n,records=444*n,score_sha256=file_hash(folder/"score.json"),verified=True,
             primary=interval(dx["explicit"]),reader_accuracy=panel,invalid=invalid_n,
             invalid_explicit_type=invalid,leave_out=leave,mean_contrasts=overall)
    save(folder/"independent.json",out)
    print(folder.name,"reproduced",out["records"],"answers",len(dx),"arms",len(DIFFS),"contrasts",flush=True)
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("split")
    run(OUT/ap.parse_args().split)
