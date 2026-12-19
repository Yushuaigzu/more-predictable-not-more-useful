"""Post-score sensitivity analyses. Nothing here participates in release or primary testing."""
import argparse
from collections import defaultdict
import re
import numpy as np
from sklearn.metrics import f1_score

from idiolects.attribution import fit_char_ngram
from . import design as d, worker as w, verify_results as verify
from .audit import require
from .score import similarity


def masked(note):
    no_id=re.sub("[A-Za-z][0-9]{2}", "#", note)
    return re.sub("[0-9]+", "0", no_id)


def attribution(x,y,groups):
    x,y,groups=np.array(x),np.array(y),np.array(groups)
    pred=np.empty(len(y),dtype=y.dtype)
    correct={}
    for g in np.unique(groups):
        hold=(groups==g)
        fit=fit_char_ngram(x[~hold].tolist(),y[~hold].tolist())
        pred[hold]=fit.predict(x[hold].tolist())
        correct[str(g)]=dict(n=int(hold.sum()),hits=int((pred[hold]==y[hold]).sum()))
    return dict(n=len(y),hits=int((pred==y).sum()),accuracy=float(np.mean(pred==y)),
                macro_f1=float(f1_score(y,pred,average="macro")),held_out=correct)


def writing(cases,writers,cubes):
    curves={}
    patterns=[re.compile(r"\b"+r"\s+".join(x.split())+r"\b",re.I) for x in d.LINKS]
    clean={}
    for arm in ["b50","b30","b20","b10","b5"]:
        texts,labels,domains,matched,any_menu=[],[],[],[],[]
        clean[arm]=np.ones(len(cases),dtype=bool)
        for i,case in enumerate(cases):
            for m in d.MODELS:
                r=writers[m][i]
                note=r["notes"][arm]["note"]
                clean[arm][i] &= not r["notes"][arm]["truncated"]
                texts.append(note)
                labels.append(m)
                domains.append(case["domain"])
                hits={k for k,p in enumerate(patterns) if p.search(note)}
                matched.append(bool(hits&set(r["style"]["code"][:3])))
                any_menu.append(bool(hits))
        curves[arm]=dict(raw=attribution(texts,labels,domains),
                         masked=attribution([masked(t) for t in texts],labels,domains),
                         n=len(texts),menu_hits=sum(any_menu),selected_hits=sum(matched),
                         selected_per_note=float(np.mean(matched)),
                         selected_if_menu=sum(matched)/sum(any_menu) if sum(any_menu)>0 else None,
                         full_unclipped=verify.interval(verify.fit(cubes[arm])[clean[arm]]))
    contrast=verify.fit(cubes["b5"])-verify.fit(cubes["b50"])
    curves["unclipped_contrast"]=verify.interval(contrast[clean["b50"]&clean["b5"]])
    return curves


def continuity(writers):
    pairs=[("b50","turn2"),("turn2","turn3"),("turn3","turn4"),("turn4","turn5"),("turn5","fresh5")]
    curves={}
    gaps=[]
    for a,b in pairs:
        same=[]
        different=[]
        for i in range(len(writers["M1"])):
            notes=[writers[m][i]["notes"] for m in d.MODELS]
            mat=np.array([[similarity(x[a]["note"],y[b]["note"]) for y in notes] for x in notes])
            same.append(mat.diagonal().mean())
            different.append(mat[~np.eye(6,dtype=bool)].mean())
        gap=np.array(same)-different
        gaps.append(gap)
        curves[a+"_"+b]=dict(same=float(np.mean(same)),other=float(np.mean(different)),gap=verify.interval(gap))
    curves["late_minus_early"]=verify.interval(gaps[3]-gaps[0])
    return curves


def duplicates(cases,readers,cubes):
    ids={x["uid"]:i for i,x in enumerate(cases)}
    smoothed={k:v.astype(float) for k,v in cubes.items()}
    overview={}
    for j,m in enumerate(d.MODELS):
        groups=defaultdict(list)
        for r in readers[m]:
            groups[r["prompt_sha256"]].append(r)
        text_diff=letter_diff=primary_diff=0
        for group in groups.values():
            if len(group)==1:continue
            if len({r["raw"] for r in group})>1:
                text_diff+=1
            if len({r["answer"] for r in group})>1:
                letter_diff+=1
                primary_diff+=int(any(r["condition"]=="explicit" for r in group))
            cells=[(r["condition"],ids[r["uid"]],0 if r["writer"]=="-" else d.MODELS.index(r["writer"]))
                   for r in group]
            require(len({cases[i]["answer"] for k,i,h in cells})==1,"Same input but inconsistent answer")
            mean=np.mean([cubes[k][i,h,j] for k,i,h in cells])
            for k,i,h in cells:
                smoothed[k][i,h,j]=mean
        overview[m]=dict(unique_prompts=len(groups),duplicated_groups=sum(len(g)>1 for g in groups.values()),
                         text_disagreement=text_diff,answer_disagreement=letter_diff,
                         explicit_answer_disagreement=primary_diff)
    return dict(by_reader=overview,mean_over_identical_prompts={
        k:verify.interval(verify.fit(smoothed[k])) for k in verify.ARMS})


def declarations(cases,readers):
    n=len(cases)
    items={}
    relevant=("own_label","other_label","explicit")
    for mid,rows in readers.items():
        for r in rows:
            if r["condition"] in relevant:
                items[r["uid"],r["writer"],mid,r["condition"]]=r["answer"]
    result={}
    for a,b in [("own_label","other_label"),("own_label","explicit"),("other_label","explicit")]:
        changed=0
        invalid=0
        for c in cases:
            for w in d.MODELS:
                for m in d.MODELS:
                    x,y=[items[c["uid"],w,m,k] for k in [a,b]]
                    if x is None or y is None:
                        invalid+=1
                    else:
                        changed+=int(x!=y)
        total=36*n
        result[a+"__"+b]=dict(n=total,invalid=invalid,changed=changed,
                               changed_given_valid=changed/(total-invalid) if total>invalid else None)
    return result


def run(split):
    folder=w.OUT/split
    result=w.load(folder/"score.json")
    verified=w.load(folder/"independent.json")
    require(verified["verified"] and verified["score_sha256"]==w.file_hash(folder/"score.json"),"Verify scores first")
    cases=w.load(folder/"cases.json")
    writers={m:w.load(folder/f"write_{m}.json")["rows"] for m in d.MODELS}
    readers={m:w.load(folder/f"read_{m}.json")["rows"] for m in d.MODELS}
    cubes,_,_=verify.observed(folder,cases)
    curves=writing(cases,writers,cubes)
    steps=continuity(writers)
    for k,values in result["similarity"].items():
        for field in ("same","other"):
            verify.close(values[field],steps[k][field],k+field)
    dup=duplicates(cases,readers,cubes)
    out=dict(cohort=split,score_sha256=verified["score_sha256"],status="exploratory",
             writing=curves,stability=steps,duplicate_check=dup,labels=declarations(cases,readers))
    w.save(folder/"diagnostics.json",out)
    print(split,"budget / ID masked / menu hits / clean n")
    for k,rec in curves.items():
        if k.startswith("b"):
            print(k,round(rec["masked"]["accuracy"],3),rec["menu_hits"],rec["full_unclipped"]["n"])
    print("Duplicate prompt groups with differing raw text:",
          sum(v["text_disagreement"] for v in dup["by_reader"].values()))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split")
    run(p.parse_args().split)
