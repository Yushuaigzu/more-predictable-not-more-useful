"""Paired world-level estimates after composing the reader's reported D mappings."""
from collections import Counter,defaultdict
import numpy as np

from . import design as d, worker as w, routing as r, score as base, stats
from .audit import require


def score(cases,writers,readers,method,pilot):
    n=len(cases)
    unit=r.per_case(method)
    keys=(*d.BASE,*d.COND)
    positions={m:{k:Counter() for k in keys} for m in d.MODELS}
    usage={m:Counter() for m in d.MODELS}
    traces=defaultdict(Counter)
    result={k:np.full((n,1 if k in d.BASE else 6,6,4),np.nan) for k in keys}
    require(all(len(readers[m])==unit*n for m in d.MODELS),"Unbalanced readers")
    for i,case in enumerate(cases):
        starts=r.inventory(case)[0]
        jobs=r.group(cases,writers,method,i,i+1)
        require(len(jobs)==unit,"Wrong item count")
        for j,m in enumerate(d.MODELS):
            rows=readers[m][unit*i:unit*(i+1)]
            w.verify_rows(rows,jobs)
            for v in rows:positions[m][v["condition"]][v["raw"]]+=1
            usage[m]["unique"]+=len({v["prompt_sha256"] for v in rows})
            usage[m]["total"]+=len(rows)
            allocation=r.reconstruct(case,rows,method)
            for (k,author,hidden),mapping in allocation.items():
                a=0 if k in d.BASE else d.MODELS.index(author)
                for z,source in enumerate(starts):
                    if hidden!="-" and hidden!=source:continue
                    cell=result[k][i,a,j,z]
                    require(np.isnan(cell),"Duplicate path")
                    token=r.diagnostics(case,k,mapping,source,method)
                    result[k][i,a,j,z]=token["endpoint"]
                    traces[k].update(token)
                    traces[k]["n"]+=1
    require(all(np.isfinite(v).all() for v in result.values()),"Missing terminal cells")
    require(sum(v["n"] for v in traces.values())==n*444*4,"Wrong count of endpoints")
    require(all(set(ctr)<=set("ABCD") and sum(ctr.values())>0 for arms in positions.values()
                for ctr in arms.values()),"Invalid categorical response")
    parse={m:{k:1. for k in keys} for m in d.MODELS}
    # Every cube retains n independent worlds, regardless of the number of lookups per item.
    cubes={k:result[k].mean(-1) for k in keys}
    effects={k:stats.delta(cubes[k]) for k in d.COND}
    arms={}
    for k in d.COND:
        mat=cubes[k].mean(0)
        split={g:stats.describe(effects[k][[x["domain"]==g for x in cases]]) for g,_ in d.DOMAINS}
        arms[k]=dict(matrix=mat.tolist(),acc=float(mat.mean()),effect=stats.describe(effects[k]),
                     raw_diagonal_minus_others=float(mat.diagonal().mean()-mat[~np.eye(6,dtype=bool)].mean()),
                     domain=split)
    secondary={}
    for name,a,b in [("E5","implicit","explicit"),("E6","b5","b50"),
                     ("E7","turn5","fresh5"),("E8","own_label","other_label")]:
        x=stats.describe(effects[a]-effects[b])
        x.pop("decision")
        x.update(arms=[a,b],mean_performance_difference=float(np.mean(cubes[a]-cubes[b])))
        secondary[name]=x
    for k,v in stats.adjusted({k:u["p"] for k,u in secondary.items()}).items():
        secondary[k]["holm"]=v
    check=base.style_check(cases,writers)
    check["ballots"]={m:dict(tie_rate=sum(sum(row["style"]["tie"]) for row in writers[m])/(4*n),
                              positions=dict(Counter(x for row in writers[m] for x in row["style"]["raw"])))
                      for m in d.MODELS}
    power=stats.planning(effects["explicit"]) if pilot else None
    controls={k:float(cubes[k].mean()) for k in d.BASE}
    gates=dict(no_note=controls["none"]<=.4,table_range=.40<=controls["table"]<=.95,
               explicit_range=.40<=arms["explicit"]["acc"]<=.95,diversity=check["four_fraction"]>=.7,
               identified=check["accuracy"]>=.3,parsed=min(v["explicit"] for v in parse.values())>=.98)
    if pilot:gates["power"]=power["passed"]
    budgets,sim=base.note_diagnostics(cases,writers)
    paths={k:dict(n=x["n"],**{key:t/x["n"] for key,t in x.items() if key!="n"}) for k,x in traces.items()}
    return dict(n=n,read_count=unit*n*6,endpoint_count=n*444*4,method=method,parse=parse,
                positions=positions,requests=usage,paths=paths,arms=arms,secondary=secondary,
                no_family=stats.describe((cubes["explicit"]*stats.weights(cross_only=True)).sum((1,2))),
                leave_out=stats.leave_out(cubes["explicit"].mean(0)),controls=controls,
                writer_check=check,budgets=budgets,similarity=sim,gates=gates,power=power,
                proceed=bool(power is not None and all(gates.values())))
