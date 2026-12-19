"""Independently decode graph answers without importing the production routing definitions."""
from collections import Counter,defaultdict

from . import design as d,worker as w,verify_results as independent
from .audit import require


def decode(case,rows,links):
    # All answers are loaded by named key, independently of execution order or chunk boundaries.
    layers=case["stages"][0]
    candidates={k:sorted({dst for src,dst in layer},
                         key=lambda x:d.digest([case["uid"],"options",k,x]))
                for k,layer in enumerate(layers,1) if k<3}
    tables=defaultdict(dict)
    for row in rows:
        arm=row["condition"]
        author,target,relation,source=row["writer"].split(".")
        unparsed=row["raw"]
        require(row["uid"]==case["uid"] and unparsed in list("ABCD") and row["answer"]==unparsed,
                "Unusable answer")
        require(relation in links and source in dict(layers[int(relation[0])]),"Unknown relation or source")
        k=int(relation[1])
        turn={"turn3":2,"turn5":4,"fresh5":4}.get(arm,0)
        opts=case["options"][turn] if k==3 else candidates[k]
        group=tables[arm,author,target]
        require((relation,source) not in group,"Duplicate answer")
        group[relation,source]=opts["ABCD".index(unparsed)]
    require(all(len(group)==4*len(links) for group in tables.values()),"Incomplete lookup table")
    return tables


def evaluate(g,lookup,start,method):
    first,middle,last=map(dict,g)
    x=first[start]
    y=middle[x]
    z=last[y]
    out={k:float(lookup[k,src]==dst) for k,src,dst in
         [("01",start,x),("12",x,y),("02",start,y),("23",y,z)] if (k,src) in lookup}
    if method=="two_one":
        via=lookup["02",start]
        intact=via==y
    else:
        require(method=="one_one_one","Unknown route")
        a=lookup["01",start]
        via=lookup["12",a]
        intact=a==x and via==y
    hit=lookup["23",via]==z
    return dict(endpoint=float(hit),recovered=float(hit and not intact),path=float(hit and intact),
                **{"lookup_"+k:v for k,v in out.items()})


def receipt(folder):
    rec=w.load(folder/"receipt.json")
    score=w.load(folder/"score.json")
    require(w.file_hash(folder/"score.json")==rec["score"] and
            w.file_hash(folder/"verified.json")==rec["verified"] and
            score["protocol"]==w.load(folder/"lock.json")["protocol"]==rec["protocol"],
            "Different score than verified")
    return rec,score


def bridge(folder):
    rec,score=receipt(folder)
    cases=w.load(folder/"cases.json")
    n=len(cases)
    require(n==score["n"] and score["records"]==6*n*224,"Wrong cohort size")
    totals=defaultdict(Counter)
    for m in d.MODELS:
        answers=w.verified(folder,"read",m,rec["protocol"])
        require(len(answers)==224*n,"Missing rows")
        grouped=defaultdict(list)
        for a in answers:grouped[a["uid"]].append(a)
        require(len(grouped)==n,"Unexpected ID")
        for c in cases:
            independent.gold(c)
            rows=grouped[c["uid"]]
            tables=decode(c,rows,("01","12","23","02"))
            require(len(tables)==14 and len(rows)==224,"Wrong number of notes")
            for (k,author,hidden),lookup in tables.items():
                require((k in ("none","table") and author=="-") or
                        (k in ("explicit","implicit") and author in d.MODELS),"Bad material")
                require(hidden==(c["start"] if k=="implicit" else "-"),"Bad missing edge")
                starts=[c["start"]] if k=="implicit" else list(dict(c["stages"][0][0]))
                for src in starts:
                    for mode in ("one_one_one","two_one"):
                        trial=evaluate(c["stages"][0],lookup,src,mode)
                        trial["n"]=1
                        for mid in (m,"pooled"):
                            totals[mid,mode,k,"all"].update(trial)
                            if src==c["start"]:
                                totals[mid,mode,k,"original"].update(trial)
    for (mid,mode,arm,sample),count in totals.items():
        summary=score["pooled"] if mid=="pooled" else score["readers"][mid]
        out=summary[mode][sample][arm]
        require(count["n"]==out["n"],"Wrong denominator")
        for name,total in count.items():
            if name!="n":independent.close(total/count["n"],out[name],name)
    require(len(totals)==7*2*4*2,"Missing diagnostics")
    choice=None
    for mode in ("one_one_one","two_one"):
        def value(arm):
            row=totals["pooled",mode,arm,"all"]
            return row["endpoint"]/row["n"]
        if value("none")<=.40 and all(.4<=value(k)<=.95 for k in ("explicit","table")):
            choice=mode
    require(score["selected"]==choice,"Inconsistent decision")
    result=dict(n=n,verified=True,records=score["records"],selected=choice,
                score_sha256=rec["score"],groups=len(totals))
    w.save(folder/"independent.json",result)
    print("Bridge rechecked",result["records"],"answers",choice,flush=True)
    return result


if __name__=="__main__":
    bridge(w.OUT/"bridge")
