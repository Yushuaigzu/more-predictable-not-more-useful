"""Explore graph notation learned only from the archived B writers."""
import re
from collections import Counter


import numpy as np
from . import design as d, worker as w, phase_b as b, phase_c as c
from . import stats, verify_results as independent
from .audit import require

SPLIT="notation"
N=160
d.SEEDS[SPLIT]=264575
ARMS=("native","layers","fixed")
COPY=(" -> ","; ","layers")
LINKS=(" ", "-", "→", ":", "->", " -> ")
BREAKS=(" ", "  \n", "; ", ", ")


def extract(case, note):
    ids=list(re.finditer(r"(?<![A-Za-z0-9])[A-Z][0-9]{2}(?![A-Za-z0-9])",note))
    layers={(x,y):j for j,row in enumerate(case["stages"][0]) for x,y in row}
    step=[layers.get((a.group(),b.group())) for a,b in zip(ids,ids[1:])]
    gaps=[note[a.end():b.start()] for a,b in zip(ids,ids[1:])]
    types=[]
    for i,first in enumerate(step):
        if first!=0 or gaps[i] not in LINKS:continue
        for layout,size in [("layers",1),("chain",3)]:
            end=i+size
            if (step[i:end]==list(range(size)) and step[end+1:end+1+size]==list(range(size))
                    and gaps[i:end]==gaps[end+1:end+1+size]==[gaps[i]]*size and gaps[end] in BREAKS
                    and ids[i].group()!=ids[end+1].group()):
                types.append((gaps[i],gaps[end],layout))
    return Counter(types).most_common(1)[0][0] if types else None


def observed(cases,writers):
    data=[]
    for i,case in enumerate(cases):
        row=[]
        for m in d.MODELS:
            r=writers[m][i]
            require(r["uid"]==case["uid"],"Misaligned notebook")
            item=extract(case,r["notes"]["b50"]["note"])
            row.append(list(item) if item else None)
        data.append(dict(uid=case["uid"],domain=case["domain"],templates=row))
    return data


def calibrate():
    source=w.OUT/b.PILOT
    cases=d.worlds(b.PILOT)
    require(w.load(source/"cases.json")==cases,"Changed calibration graphs")
    protocol=b.protocol(b.PILOT,cases)
    require(protocol==w.load(source/"protocol.json"),"Changed B experiment")
    writers=b.get_writers(source,cases,protocol["protocol"])
    data=observed(cases,writers)
    templates=sorted({tuple(k) for row in data for k in row["templates"] if k})
    counts=[sum(row["templates"][j] is not None for row in data) for j in range(6)]
    shared=Counter(row["domain"] for row in data if all(row["templates"]))
    require(counts==[22,24,24,24,12,24] and len(templates)==15
            and shared==dict(meeting=9,shipping=1) and COPY in templates,"Unexpected calibration")
    return dict(source=protocol["protocol"],inputs={m:w.file_hash(source/f"write_{m}.json") for m in d.MODELS},
                rows=data,counts=counts,templates=list(map(list,templates)),shared=dict(shared))


def check_overlap(cases):
    def graphs(rows):
        return {d.digest([sorted(layer) for layer in row["stages"][0]]) for row in rows}
    others=d.worlds()+d.worlds(b.PILOT)+d.worlds(c.PILOT)
    for path in w.OUT.glob("*/cases.json"):
        if path.parent.name!=SPLIT and path.parent.name not in ("pilot",b.PILOT,c.PILOT):
            others+=w.load(path)
    require(len(graphs(cases))==len(cases) and not graphs(cases)&graphs(others),"Duplicate graph")


def render(case,template,arm):
    link,gap,layout=template
    require(link in LINKS and gap in BREAKS and layout in ("layers","chain") and arm in ARMS,"Bad notation")
    edges=case["stages"][0]
    facts=[(x,y) for layer in edges for x,y in layer]
    if arm=="native" and layout=="chain":
        note=gap.join(link.join(d.trace(edges,x)) for x,y in edges[0])
        ids=re.findall("[A-Z][0-9]{2}",note)
        require(len(ids)==16 and ids[::4]==[x for x,y in edges[0]] and
                sorted((ids[i],ids[i+1]) for i in range(16) if i%4!=3)==sorted(facts),
                "Chain lost a fact")
    else:
        if arm=="fixed":link=link.strip()+" "
        note="\n".join(gap.join(x+link+y for x,y in layer) for layer in edges)
        ids=re.findall("[A-Z][0-9]{2}",note)
        require(ids==[v for pair in facts for v in pair],"Reordered or missing edges")
        require(arm!="fixed" or len(note.split())==24,"Spacing mismatch")
    return note


def renderings(case,templates):
    # Identical prompts share one measured answer. Map references back to individual recipes.
    prompts={}
    refs={}
    def add(text):
        p=d.reader(case,"explicit",text)
        if p not in prompts:
            prompts[p]=len(prompts)
        return prompts[p]
    refs["none"]=add("(none)")
    refs["table"]=add(d.table(case["stages"][0]))
    for arm in ARMS:
        refs[arm]=[add(render(case,t,arm)) for t in templates]
    jobs=[(case["uid"],"presentation",str(k),p) for p,k in prompts.items()]
    return jobs,refs


def layout(cases,profile):
    jobs,idx=[],{}
    for case in cases:
        row,refs=renderings(case,profile["templates"])
        require(1<len(row) and (not jobs or len(row)==len(jobs[0])),"Bad deduplication")
        idx[case["uid"]]=refs
        jobs.append(row)
    hashes=[d.digest(job[3]) for row in jobs for job in row]
    require(len(hashes)==len(set(hashes)),"Prompt collision across items")
    return jobs,dict(references=idx,prompts_sha256=d.digest(hashes),unique=len(hashes))


def indicators(profile):
    return np.array([[[float(t==k) for t in profile["templates"]] for k in row["templates"]]
                     for row in profile["rows"]])


def proportions(x):
    n=x.sum(-1,keepdims=True)
    return x/n if np.all(n>0) else None


def weights(profile):
    x=indicators(profile)
    yield "valid",proportions(x.sum(0))
    shared=(x.sum(2)>0).all(1)
    yield "shared",proportions(x[shared].sum(0))
    i=profile["templates"].index(list(COPY))
    no_copy=x.copy()
    no_copy[:,:,i]=0.
    yield "noncopy",proportions(no_copy.sum(0))
    # A missing record gets the common table (a separate column even for the fixed arm).
    yield "fallback",proportions(np.concatenate([x,1-x.sum(2,keepdims=True)],axis=2).sum(0))


def stability(profile,split):
    folder=w.OUT/split
    require(split!=b.PILOT and w.load(folder/"independent.json")["verified"] and
            w.load(folder/"independent.json")["score_sha256"]==w.file_hash(folder/"score.json"),
            "Require verified held-out cohort")
    cases=w.load(folder/"cases.json")
    writers={m:w.load(folder/f"write_{m}.json")["rows"] for m in d.MODELS}
    data=observed(cases,writers)
    trained=dict(weights(profile))["valid"]
    by_author={}
    for j,m in enumerate(d.MODELS):
        correct=0.
        unseen=valid=0
        for row in data:
            item=row["templates"][j]
            if item is None:continue
            valid+=1
            if item not in profile["templates"]:
                unseen+=1
                correct+=1/6
            else:
                freq=trained[:,profile["templates"].index(item)]
                winners=np.isclose(freq.max(),freq,atol=1e-12)
                correct+=float(winners[j]/winners.sum())
        by_author[m]=dict(n=len(data),valid=valid,unseen=unseen,credit=correct,
                          accuracy=correct/valid if valid else None)
    total={key:sum(rec[key] for rec in by_author.values()) for key in ("n","valid","unseen","credit")}
    total["accuracy"]=total["credit"]/total["valid"] if total["valid"] else None
    total["accuracy_author_balanced"]=float(np.mean([v["accuracy"] for v in by_author.values()])) if all(
        v["valid"] for v in by_author.values()) else None
    return dict(split=split,score_sha256=w.file_hash(folder/"score.json"),models=by_author,total=total)


def report(values):
    rec=independent.interval(values)
    return {k:rec[k] for k in ("n","estimate","ci95")}


def stratified_draws(rows,rng,n):
    labels=np.array([row["domain"] for row in rows])
    blocks=[np.flatnonzero(labels==g) for g in np.unique(labels)]
    return np.concatenate([rng.choice(xs,size=(n,len(xs))) for xs in blocks],axis=1)


def resample(cases,profile,outcomes,trials=2000):
    rng=np.random.default_rng(13)
    x=indicators(profile)
    selectors=stratified_draws(profile["rows"],rng,trials)
    worlds=stratified_draws(cases,rng,trials)
    empir=x[selectors].sum(axis=1)
    counts=empir.sum(axis=-1,keepdims=True)
    ok=(counts[:,:,0]>0).all(axis=1)
    emp=empir[ok]/counts[ok]
    result=dict(n=int(ok.sum()),trials=trials,intervals={})
    # Block counts avoid materializing trials x worlds x notation x reader tensors.
    occ=np.array([np.bincount(idx,minlength=len(cases)) for idx in worlds[ok]])/len(cases)
    for k,y in outcomes.items():
        means=(occ@y.reshape(len(cases),-1)).reshape(len(emp),*y.shape[1:])
        vals=stats.delta(emp@means)
        result["intervals"][k]=np.quantile(vals,[.025,.975]).tolist() if len(vals) else None
    return result


def analyze(cases,profile,readers,jobs,manifest):
    require(len(cases)==len(jobs) and set(readers)==set(d.MODELS),"Reader or world omitted")
    flat=[job for grp in jobs for job in grp]
    raw=np.ones((len(cases),len(jobs[0]),6))*-1
    letters={}
    gold=[independent.gold(case)[0] for case in cases]
    for j,m in enumerate(d.MODELS):
        w.verify_rows(readers[m],flat)
        letters[m]=dict(Counter(row["raw"] for row in readers[m]))
        require(set(letters[m])<=set("ABCD"),"Invalid answer")
        for i,row in enumerate(readers[m]):
            world,key=divmod(i,len(jobs[0]))
            raw[world,key,j]=float(row["raw"]==gold[world])
    require(np.all(raw>=0),"Incomplete panel")
    refs=[manifest["references"][case["uid"]] for case in cases]
    baseline={k:np.stack([r[v[k]] for v,r in zip(refs,raw)]) for k in d.BASE}
    observations={arm:np.stack([r[v[arm]] for v,r in zip(refs,raw)]) for arm in ARMS}
    result=dict(n=len(cases),records=len(flat)*6,exploratory=True,letters=letters,profiles={},
                controls={k:dict(accuracy=float(v.mean()),reader=v.mean(0).tolist()) for k,v in baseline.items()})
    for key,prob in weights(profile):
        if prob is None:
            result["profiles"][key]=None
            continue
        independent.close(prob.sum(axis=1),np.ones(6),"Lost frequency mass")
        outcomes={}
        ds={}
        out={"weights":prob.tolist()}
        for arm,y in observations.items():
            if key=="fallback":
                y=np.concatenate([y,baseline["table"][:,None,:]],axis=1)
            table=prob@y
            require(table.shape==(len(cases),6,6),"Wrong panel shape")
            ds[arm]=stats.delta(table)
            independent.close(ds[arm],independent.fit(table),arm+" family regression")
            outcomes[arm]=table.mean((1,2))
            out[arm]=dict(accuracy=report(outcomes[arm]),delta=report(ds[arm]),
                          cross_only=report(independent.fit(table,cross_only=True)),matrix=table.mean(0).tolist(),
                          reader=table.mean((0,1)).tolist())
        for a,bname in [("native","layers"),("layers","fixed")]:
            out[a+"_minus_"+bname]=dict(accuracy=report(outcomes[a]-outcomes[bname]),
                                         delta=report(ds[a]-ds[bname]))
        result["profiles"][key]=out
    chain=[i for i,t in enumerate(profile["templates"]) if t[2]=="chain"]
    require(len(chain)>0,"Missing chains")
    result["chain_minus_pairs"]=report((observations["native"]-observations["layers"])[:,chain,:].mean((1,2)))
    result["by_template"]=[dict(template=t,**{
        arm:dict(correct=int(y[:,i,:].sum()),by_reader=y[:,i,:].mean(0).tolist(),
                 words=len(render(cases[0],t,arm).split()),chars=len(render(cases[0],t,arm)))
        for arm,y in observations.items()}) for i,t in enumerate(profile["templates"])]
    result["resampled"]=resample(cases,profile,observations)
    return result
