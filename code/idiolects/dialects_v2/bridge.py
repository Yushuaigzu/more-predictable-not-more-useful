"""Diagnostic re-reading of the stopped C sample. No author-relative effects computed."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import subprocess
import time

from . import design as d, phase_b as b, phase_c as c, worker as w, queue, panel_worker, routing as r
from .audit import require,SERVER

SPLIT="bridge"
ARMS=("none","table","explicit","implicit")
COUNT=r.per_case("diagnostic")


def source_data():
    folder=w.OUT/c.PILOT
    cases=d.worlds(c.PILOT)
    spec=c.protocol(c.PILOT,cases)
    result=w.load(folder/"score.json")
    receipt=w.load(folder/"receipt.json")
    check=w.load(folder/"independent.json")
    require(spec==w.load(folder/"protocol.json") and cases==w.load(folder/"cases.json") and
            check["verified"] and check["score_sha256"]==receipt["score"]==w.file_hash(folder/"score.json")
            and not result["proceed"] and not result["gates"]["explicit_range"]
            and not result["gates"]["table_range"],"Requires stopped and verified C pilot")
    writers=c.authors(folder,cases,spec["protocol"])
    return cases,writers,receipt


def prepare(submit=False):
    cases,writers,origin=source_data()
    folder=w.OUT/SPLIT
    spec=w.protocol(c.PILOT,cases)
    spec.pop("protocol")
    spec.update(split=SPLIT,conditions=["explicit","implicit"],source=origin,method="diagnostic",
                records_per_world=COUNT,reader_tokens=c.TOKENS,reader_max_tokens=1,repeat_pairs=50)
    for path in [Path(x.__file__) for x in [b,c,r,queue,panel_worker]]+[Path(__file__),d.PLAN.with_name("BRIDGE.md")]:
        spec["inputs"][path.name]=w.file_hash(path)
    proto=d.digest(spec)
    frozen={"cases":cases,"protocol":dict(spec,protocol=proto)}
    if submit:
        audit=w.load(w.OUT/"audit.json")
        require(audit["status"]=="verified" and audit["source_sha256"]==SERVER and
                (queue.OPS/"queue").is_dir(),"Use audited pool")
        for k,v in frozen.items():
            w.save(folder/(k+".json"),v,exclusive=True)
        if not (folder/"lock.json").exists():
            require(not list(folder.glob("read_*.json")),"Late lock")
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
            w.save(folder/"lock.json",dict(protocol=proto,n=len(cases),git=head,locked_at=time.time(),
                                           exploratory=True),exclusive=True)
    if (folder/"lock.json").exists():
        lock=w.load(folder/"lock.json")
        require(lock["n"]==len(cases) and lock["protocol"]==proto and lock["exploratory"],"Wrong lock")
        require(all(w.load(folder/(k+".json"))==v for k,v in frozen.items()),"Inputs changed")
    return folder,proto,cases,writers


def specs(proto):
    for spec in queue.specs("read",SPLIT,proto):
        spec["cmd"][3]="dialects_v2.bridge"
        spec["reuse_group"]=spec["reuse_group"].replace("mi2b_","mi2diag_")
        yield spec


def run(mid,expected):
    folder,proto,cases,writers=prepare()
    require(expected==proto,"Changed bridge protocol")
    spec=next(s for s in specs(proto) if s["model"]==mid)
    panel_worker.run(folder,proto,spec,len(cases)*COUNT,len(cases),
                     lambda start,end:r.group(cases,writers,"diagnostic",start,end))


def select(tables):
    for method in ["two_one","one_one_one"]:
        arm=tables[method]["all"]
        if (arm["none"]["endpoint"]<=.40 and .40<=arm["table"]["endpoint"]<=.95
                and .40<=arm["explicit"]["endpoint"]<=.95):
            return method
    return None


def summarize(cases,writers,readers,baseline):
    totals=defaultdict(Counter)
    letters={}
    jobs=r.group(cases,writers,"diagnostic",0,len(cases))
    for mid in d.MODELS:
        rows=readers[mid]
        w.verify_rows(rows,jobs)
        letters[mid]=dict(Counter(row["raw"] for row in rows))
        for i,case in enumerate(cases):
            mappings=r.reconstruct(case,rows[i*COUNT:(i+1)*COUNT],"diagnostic")
            for (arm,author,hidden),mapping in mappings.items():
                for start in r.inventory(case)[0]:
                    if hidden!="-" and start!=hidden:continue
                    for method in r.METHODS:
                        info=r.diagnostics(case,arm,mapping,start,method)
                        for who in ("pooled",mid):
                            for which in (["all","original"] if start==case["start"] else ["all"]):
                                group=totals[method,who,which,arm]
                                group.update(info)
                                group["n"]+=1
    def metrics(what,who):
        out={}
        for k in ["all","original"]:
            out[k]={}
            for arm in ARMS:
                group=totals[what,who,k,arm]
                den=group["n"]
                require(den==len(cases)*(6 if who=="pooled" else 1)*(6 if arm not in d.BASE else 1)*
                        (4 if k=="all" and arm!="implicit" else 1),"Wrong diagnostic denominator")
                ref=baseline[arm] if who=="pooled" else baseline["readers"][who][arm]
                out[k][arm]=dict(n=den,**{name:num/den for name,num in group.items() if name!="n"})
                if k=="original":out[k][arm].update(previous=ref,change=group["endpoint"]/den-ref)
        return out
    result={method:metrics(method,"pooled") for method in r.METHODS}
    per_reader={m:{method:metrics(method,m) for method in r.METHODS} for m in d.MODELS}
    return dict(n=len(cases),records=len(cases)*6*COUNT,selected=select(result),pooled=result,
                readers=per_reader,positions=letters,diagnostic=True)


def action(stage,submit=False):
    require(not submit or stage=="read","Submission only for reading")
    folder,proto,cases,writers=prepare(submit)
    result=dict(n=len(cases),protocol=proto,read_count=len(cases)*6*COUNT)
    if stage=="read" and not submit:return result
    require((folder/"lock.json").exists(),"Missing lock")
    pending=[]
    for spec in specs(proto):
        path=queue.OPS/"queue"/(spec["name"]+".json")
        if submit:w.save(path,spec,exclusive=True)
        require(path.exists() and w.load(path)==spec,"Job changed")
        status=queue.OPS/spec["name"]/"status.json"
        rec=w.load(status) if status.is_file() else {}
        if rec.get("state")!="done":
            pending.append([spec["model"],rec.get("state","queued")])
        else:
            require(rec["agreement"]>=.98,"Failed platform repeat")
    if stage=="score":
        require(not pending,"Reading incomplete")
        readers=panel_worker.validate(folder,proto,len(cases),specs(proto))
        origin=w.load(w.OUT/c.PILOT/"score.json")
        ref=dict(origin["controls"],explicit=origin["arms"]["explicit"]["acc"],
                 implicit=origin["arms"]["implicit"]["acc"],
                 readers=w.load(w.OUT/c.PILOT/"independent.json")["reader_accuracy"])
        out=summarize(cases,writers,readers,ref)
        out["protocol"]=proto
        w.save(folder/"verified.json",dict(protocol=proto,verified=True,shards={
            m:w.file_hash(folder/f"read_{m}.done.json") for m in d.MODELS}),exclusive=True)
        w.save(folder/"score.json",out,exclusive=True)
        w.save(folder/"receipt.json",dict(protocol=proto,verified=w.file_hash(folder/"verified.json"),
                                         score=w.file_hash(folder/"score.json")),exclusive=True)
        result.update(selected=out["selected"],endpoint={
            method:{arm:values["endpoint"] for arm,values in stats["all"].items()}
            for method,stats in out["pooled"].items()})
    return dict(result,pending=pending)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("read","status","score",SPLIT))
    p.add_argument("args",nargs="*")
    p.add_argument("--submit",action="store_true")
    a=p.parse_args()
    if a.stage==SPLIT:
        require(len(a.args)==3 and a.args[0]=="read" and a.args[1] in d.MODELS,"Bad worker")
        run(*a.args[1:])
    else:
        require(not a.args,"Unrecognized arguments")
        print(action(a.stage,a.submit),flush=True)
