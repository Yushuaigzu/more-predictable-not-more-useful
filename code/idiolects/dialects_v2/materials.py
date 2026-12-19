"""Writer-only quality checks. Does not read answers, score the pilot or release jobs."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from . import design as d
from .audit import require
from .phase_b import PILOT, TOKENS, protocol, tally
from .worker import OUT, load, save, file_hash
from .score import style_check


def summarize(cases, writers):
    check=style_check(cases,writers)
    ballots=np.array([[row["style"]["counts"] for row in writers[m]] for m in d.MODELS]).transpose(1,0,2,3)
    codes=np.array([[row["style"]["code"] for row in writers[m]] for m in d.MODELS]).transpose(1,0,2)
    onehot=np.eye(6)[codes]
    n=len(cases)
    require(ballots.shape==(n,6,4,6) and (ballots.sum(axis=-1)==6).all(),"Missing votes")
    def fit(X,domain=False):
        labels=np.tile(np.arange(6),n)
        groups=np.repeat([c["domain"] for c in cases] if domain else np.arange(n),6)
        cv=LeaveOneGroupOut() if domain else GroupKFold(n_splits=4)
        pred=cross_val_predict(LogisticRegression(C=1., max_iter=1000),X.reshape(n*6,-1),
                               labels,cv=cv,groups=groups)
        return dict(correct=int((pred==labels).sum()),n=len(labels),
                    accuracy=float(np.mean(pred==labels)))
    extra=dict(links=fit(onehot[:,:,:3]),separator=fit(onehot[:,:,3:]),
               shares=fit(ballots/6.),held_out_domain=fit(onehot,True))
    by_model={}
    for j,m in enumerate(d.MODELS):
        b=ballots[:,j]
        y=onehot[:,j].astype(int)
        by_model[m]=dict(links=y[:,:3].sum((0,1)).tolist(),separator=y[:,3].sum(0).tolist(),
                         ties=int(((b==b.max(axis=-1,keepdims=True)).sum(-1)>1).sum()),
                         majority=int((b.max(axis=-1)>=4).sum()),total=n*4)
    return dict(planned=check,additional_exploratory=extra,by_model=by_model,
                domains=[k for k,_ in d.DOMAINS],links=list(d.LINKS),separators=list(d.JOIN))


def run():
    folder=OUT/PILOT
    cases=load(folder/"cases.json")
    spec=protocol(PILOT,cases)
    require(spec==load(folder/"protocol.json") and cases==d.worlds(PILOT),"Cohort mismatch")
    writers,hashes={},{}
    for m in d.MODELS:
        path=folder/f"choices_{m}.json"
        hashes[m]=file_hash(path)
        record=load(path)
        require(record["protocol"]==spec["protocol"] and record["tokens"]==TOKENS[m],"Wrong token mapping")
        items=record["rows"]
        require(len(items)==len(cases) and all(tally(c,r["raw"])==r for c,r in zip(cases,items)),"Vote mismatch")
        writers[m]=[dict(style=r) for r in items]
    result=summarize(cases,writers)
    result.update(protocol=spec["protocol"], source_hashes=hashes, status="pilot_materials_only")
    save(folder/"materials.json",result)
    print(result["additional_exploratory"])
    print("World CV",result["planned"]["accuracy"],"histogram",result["planned"]["distinct_histogram"])


if __name__=="__main__":
    run()
