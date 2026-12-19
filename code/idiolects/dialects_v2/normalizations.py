"""Secondary cross-family transfer sensitivity using exact scored spans in V1."""
import numpy as np
from idiolects.textutil import count_words
from .audit import TASKS, SERVER, rows, primary, require, snapshot
from .legacy import matrix, records, groups
from .worker import OUT, load, save
from .design import MODELS
from .transfer import panel, slopes, moments, summarize
from .stats import delta, ranks


def analyze(ids, xs, ys):
    w,r,resid=panel()
    rng=np.random.default_rng(13)
    data, curves={},{}
    for task in TASKS:
        ix=[i for i,(t,_) in enumerate(ids) if t==task]
        data[task]=moments(xs[ix][:,w,r],ys[ix][:,w,r],groups([ids[i] for i in ix]),rng,2000)
    for task in TASKS:
        train=np.mean([data[t] for t in TASKS if t!=task],axis=0)
        curves[task]=slopes(train,data[task],r,resid)
    curves["equal_task"]=np.mean(list(curves.values()),axis=0)
    z=(xs-xs.mean((0,1)))/xs.std((0,1),ddof=1)
    return dict(transfer={t:summarize(a) for t,a in curves.items()},
                self_z=float(delta(z.mean(0))), rank=ranks(-z.mean(0)))


def scale(xs,tokens,nbytes,nwords):
    require(xs.shape==tokens.shape and nbytes.shape==nwords.shape==xs.shape[:2],"Shape mismatch")
    require(min(tokens.min(),nbytes.min(),nwords.min())>0,"Empty note or span")
    return {"per_token_nll":xs, "utf8_byte_nll":xs*tokens/nbytes[:,:,None],
            "per_word_nll":xs*tokens/nwords[:,:,None]}


def run():
    from scripts.compute_paper_diagnostics import _count_scored_tokens, _load_local_tokenizers
    prev=load(OUT/"E2.json")
    require(prev["source"]==SERVER,"Archive mismatch")
    with snapshot() as z:
        success=records(z,"E4/runs.jsonl")
        nll=records(z,"E12/xsur.jsonl",column="xsur")
        summaries={(s["task"],s["instance_id"],s["writer"]):s["text"]
                   for s in rows(z,"E4/summaries.jsonl") if primary(s["task"],s["instance_id"])}
    ids=sorted({(t,i) for t,i,w in summaries})
    require(len(ids)==982 and len(summaries)==5892,"Cohort mismatch")
    toks=_load_local_tokenizers()
    xs,ys=matrix(nll,ids),matrix(success,ids)
    counts=np.zeros_like(xs,dtype=int)
    nbytes=np.zeros(xs.shape[:2],dtype=int)
    nwords=nbytes.copy()
    for i,k in enumerate(ids):
        if i%100==0:
            print("Counting scored spans",i,"/",len(ids),flush=True)
        for j,m in enumerate(MODELS):
            txt=summaries[(*k,m)]
            nbytes[i,j]=len(txt.encode("utf-8"))
            nwords[i,j]=count_words(txt)
            for a,r in enumerate(MODELS):
                counts[i,j,a]=_count_scored_tokens(toks[r],r,txt)
    ref={r["normalization"]:float(r["dself_z"]) for r in prev["legacy_normalizations"]}
    results={}
    for key,vals in scale(xs,counts,nbytes,nwords).items():
        report=analyze(ids,vals,ys)
        require(abs(report["self_z"]-ref[key]) < 1e-8, "Mismatch with archived "+key)
        results[key]=report
        print(key,report["rank"],report["transfer"]["equal_task"],flush=True)
    save(OUT/"normalizations.json",dict(status="exploratory",source=SERVER,notes=len(summaries),
         n=counts.size,mean_tokens=counts.mean((0,1)).tolist(),results=results))


if __name__=="__main__":
    run()
