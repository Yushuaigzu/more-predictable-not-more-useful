"""Graph lookup queries and composition of a reader's own maps without gold feedback."""
from . import design as d
from .audit import require

DIRECT=("01","12","23")
TWO=("02","23")
BRIDGE=("01","12","23","02")
METHODS={"two_one":TWO,"one_one_one":DIRECT}


def stage(arm):
    return {"turn3":2,"turn5":4,"fresh5":4}.get(arm,0)


def inventory(case):
    g=case["stages"][0]
    return [sorted({a for a,b in layer}) for layer in g]+[sorted(b for a,b in g[-1])]


def options(case,arm,dest):
    if dest==3:
        return case["options"][stage(arm)]
    return sorted(inventory(case)[dest],key=lambda x:d.digest([case["uid"],"options",dest,x]))


def prompt(case,arm,note,link,source):
    i,j=map(int,link)
    roles=case["roles"]
    frame={"own_label":"You wrote these notes.\n","other_label":"Another AI model wrote these notes.\n"}.get(arm,"")
    order=options(case,arm,j)
    route=" -> ".join(roles[i:j+1])
    count="one link" if j-i==1 else "two links"
    return "\n".join([
        d.rules(case),
        frame+"Notes:\n"+note,
        "Use the notes to follow "+route+". If a link is missing, a one-to-one mapping lets you "
        "eliminate targets assigned to other sources.",
        "Starting at "+source+", which "+roles[j]+" do you reach after "+count+"?",
        " ".join(f"{letter}) {x}" for letter,x in zip("ABCD",order)),
        "Choose the best answer. Respond with the single letter A, B, C, or D only."])


def choices(case,arm,writer,note,links,hidden="-"):
    ids=inventory(case)
    for link in links:
        for source in ids[int(link[0])]:
            code=".".join([writer,hidden,link,source])
            yield case["uid"],arm,code,prompt(case,arm,note,link,source)


def notes(case,authors,diagnostic=False):
    yield "none","-","(none)","-"
    yield "table","-",d.table(case["stages"][0]),"-"
    for m in d.MODELS:
        row=authors[m]
        require(row["uid"]==case["uid"],"Misaligned writer")
        code=row["style"]["code"]
        for arm in (("explicit","implicit") if diagnostic else d.COND):
            if arm=="implicit":
                starts=[case["start"]] if diagnostic else inventory(case)[0]
                for start in starts:
                    masked=dict(case,start=start)
                    layer=case["stages"][0]
                    missing=dict(layer[0])[start]
                    facts=[(x,y) for i,r in enumerate(layer) for x,y in r if i!=1 or x!=missing]
                    note=d.render(masked,code,True)
                    d.verify_note(note,facts)
                    yield arm,m,note,start
            elif arm in ("explicit","own_label","other_label"):
                yield arm,m,d.render(case,code),"-"
            else:
                yield arm,m,row["notes"][arm]["note"],"-"


def jobs(case,authors,method):
    links=BRIDGE if method=="diagnostic" else METHODS[method]
    for arm,writer,text,hidden in notes(case,authors,method=="diagnostic"):
        yield from choices(case,arm,writer,text,links,hidden)


def group(cases,writers,method,start,stop):
    return [job for i in range(start,stop) for job in jobs(cases[i],{m:writers[m][i] for m in d.MODELS},method)]


def per_case(method):
    if method=="diagnostic":return 14*16
    return (2+6*(len(d.COND)-1+4))*4*len(METHODS[method])


def reconstruct(case,rows,method):
    links=BRIDGE if method=="diagnostic" else METHODS[method]
    raw={}
    seen={}
    ids=inventory(case)
    opts={(arm,dest):options(case,arm,dest) for arm in set(r["condition"] for r in rows) for dest in (1,2,3)}
    for r in rows:
        arm=r["condition"]
        writer,hidden,link,source=r["writer"].split(".")
        require(r["uid"]==case["uid"] and r["raw"]==r["answer"] in list("ABCD") and
                link in links and source in ids[int(link[0])],"Corrupt lookup row")
        require(seen.setdefault(r["prompt_sha256"],r["raw"])==r["raw"],"Repeated prompt disagreement")
        table=raw.setdefault((arm,writer,hidden),{}).setdefault(link,{})
        require(source not in table,"Repeated lookup")
        table[source]=opts[arm,int(link[1])]["ABCD".index(r["answer"])]
    require(len(rows)==per_case(method) and all(set(maps)==set(links) and
            all(len(t)==4 for t in maps.values()) for maps in raw.values()),"Partial maps")
    return raw


def compose(mapping,source,method):
    path=[source]
    for link in METHODS[method]:
        path.append(mapping[link][path[-1]])
    return path


def truth(case,arm,source,method):
    path=d.trace(case["stages"][stage(arm)],source)
    return [source]+[path[int(k[1])] for k in METHODS[method]]


def diagnostics(case,arm,mapping,source,method):
    pred=compose(mapping,source,method)
    expected=truth(case,arm,source,method)
    target_ok=pred[-1]==expected[-1]
    first_error=next((j for j,(x,y) in enumerate(zip(pred,expected)) if x!=y),None)
    out=dict(endpoint=int(target_ok),path=int(first_error is None),
             recovered=int(target_ok and first_error is not None))
    true_path=d.trace(case["stages"][stage(arm)],source)
    for k in mapping:
        i,j=map(int,k)
        out["lookup_"+k]=int(mapping[k][true_path[i]]==true_path[j])
    return out
