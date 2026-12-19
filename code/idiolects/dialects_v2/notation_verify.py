"""Rebuild the notation panel directly from raw inputs, without the rendering/scoring functions."""
from collections import Counter
import numpy as np

from . import design as d, worker as w, verify_results as verify
from .audit import require


def entries(case):
    graph=case["stages"][0]
    layers,paths=[],[]
    for layer in graph:
        layers.append([[a,b] for a,b in layer])
    for x,y in graph[0]:
        z=next(v for k,v in graph[1] if k==y)
        last=next(v for k,v in graph[2] if k==z)
        paths.append([x,y,z,last])
    return layers,paths


def rebuild(case,recipe,arm):
    layers,paths=entries(case)
    link,sep,mode=recipe
    if mode=="chain" and arm=="native":
        return sep.join(link.join(p) for p in paths)
    if arm=="fixed":
        link=link.replace(" ","")+" "
    text=""
    for j,items in enumerate(layers):
        if j:text+="\n"
        for i,(a,b) in enumerate(items):
            if i:text+=sep
            text+=a+link+b
    return text


def record_indices(cases,profile,manifest):
    labels=["none","table","native","layers","fixed"]
    indices={k:[] for k in labels}
    keys=[]
    for c in cases:
        uid=c["uid"]
        index=manifest["references"][uid]
        sources={"none":["(none)"],"table":[d.table(c["stages"][0])]}
        for k in labels[2:]:
            sources[k]=[rebuild(c,t,k) for t in profile["templates"]]
        unique={}
        offset=len(keys)
        for arm in labels:
            loc=[]
            for i,note in enumerate(sources[arm]):
                digest=d.digest(d.reader(c,"explicit",note))
                j=unique.setdefault(digest,len(unique))
                check=index[arm][i] if arm in labels[2:] else index[arm]
                require(j==check,"Wrong prompt reference")
                loc.append(offset+j)
            indices[arm].append(loc)
        keys.extend((uid,str(j),h) for h,j in unique.items())
    require(len(keys)==manifest["unique"] and len({r[2] for r in keys})==len(keys) and
            d.digest([r[2] for r in keys])==manifest["prompts_sha256"],"Unique inputs or order differ")
    return indices,keys


def profiles(profile):
    recipes=profile["templates"]
    rows=[row["templates"] for row in profile["rows"]]
    for version in ["valid","shared","noncopy","fallback"]:
        mat=np.zeros((6,len(recipes)+1))
        for j in range(6):
            for row in rows:
                if version=="shared" and None in row:continue
                if row[j] is None:
                    if version=="fallback":mat[j,-1]+=1
                    continue
                # Exclude exact input-table notation only.
                if version=="noncopy" and row[j]==[" -> ","; ","layers"]:continue
                mat[j,recipes.index(row[j])]+=1
        total=mat.sum(1)
        if np.any(total==0):
            yield version,None
        else:
            yield version,mat/total[:,None]


def check_estimate(y,output,name):
    result=verify.interval(y)
    for k in ("n","estimate","ci95"):
        verify.close(result[k],output[k],name+" "+k)


def verify_all(folder):
    receipt=w.load(folder/"receipt.json")
    obj=w.load(folder/"score.json")
    require(w.file_hash(folder/"score.json")==receipt["score"] and
            w.file_hash(folder/"verified.json")==receipt["verified"] and
            obj["protocol"]==receipt["protocol"]==w.load(folder/"lock.json")["protocol"],"Broken receipt")
    cases=w.load(folder/"cases.json")
    profile=w.load(folder/"profile.json")
    manifest=w.load(folder/"manifest.json")
    spec=w.load(folder/"protocol.json")
    require(spec["profile"]==d.digest(profile) and spec["manifest"]==d.digest(manifest)
            and spec["design"]["sha256"]==d.digest(cases),"Changed inputs")
    indices,keys=record_indices(cases,profile,manifest)
    truth={case["uid"]:verify.gold(case)[0] for case in cases}
    matrix=np.empty((len(keys),6))
    require(len(keys)*6==obj["records"] and len(cases)==obj["n"],"Incomplete sample")
    for j,m in enumerate(d.MODELS):
        data=w.verified(folder,"read",m,receipt["protocol"])
        require(len(data)==len(keys),"Missing inputs")
        for i,(r,key) in enumerate(zip(data,keys)):
            require((r["uid"],r["writer"],r["prompt_sha256"])==key and r["condition"]=="presentation"
                    and r["answer"]==r["raw"] in list("ABCD"),"Observed input mismatch")
            matrix[i,j]=int(truth[r["uid"]]==r["raw"])
        require(dict(Counter(r["raw"] for r in data))==obj["letters"][m],"Letter frequencies")
    cases_by_arm={k:matrix[idx] for k,idx in indices.items()}
    for k in ("none","table"):
        verify.close(cases_by_arm[k].mean(),obj["controls"][k]["accuracy"],k)
        verify.close(cases_by_arm[k].mean((0,1)),obj["controls"][k]["reader"],k)
    for name,weights in profiles(profile):
        scores=obj["profiles"][name]
        if weights is None:
            require(scores is None,"Can't estimate empty profile")
            continue
        verify.close(weights if name=="fallback" else weights[:,:-1],scores["weights"],name)
        deltas,averages={},{}
        for k in ("native","layers","fixed"):
            results=np.concatenate([cases_by_arm[k],cases_by_arm["table"]],axis=1)
            table=np.einsum("it,ntj->nij",weights,results)
            verify.close(table.mean(0),scores[k]["matrix"],k)
            deltas[k]=verify.fit(table)
            averages[k]=table.mean((1,2))
            check_estimate(deltas[k],scores[k]["delta"],k)
            check_estimate(averages[k],scores[k]["accuracy"],k)
            check_estimate(verify.fit(table,cross_only=True),scores[k]["cross_only"],k)
        for a,b in [("native","layers"),("layers","fixed")]:
            k=a+"_minus_"+b
            check_estimate(deltas[a]-deltas[b],scores[k]["delta"],k)
            check_estimate(averages[a]-averages[b],scores[k]["accuracy"],k)
    selected=[j for j,items in enumerate(profile["templates"]) if items[-1]=="chain"]
    diffs=cases_by_arm["native"][:,selected]-cases_by_arm["layers"][:,selected]
    check_estimate(diffs.mean((1,2)),obj["chain_minus_pairs"],"chain contrast")
    result=dict(verified=True,score_sha256=receipt["score"],n=len(cases),records=obj["records"],
                reconstructed=len(keys),confirmed=["controls","weights","contrasts","matrices","cross_only","chains"])
    w.save(folder/"independent.json",result)
    print("Verified",result["records"],"answers on",result["reconstructed"],"unique readings per model")
    return result


if __name__=="__main__":
    verify_all(w.OUT/"notation")
