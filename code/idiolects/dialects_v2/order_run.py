"""Manual submission, readback and verification of the matched edge-order study."""
import argparse
from pathlib import Path
import subprocess
import time

from . import design as d, phase_b as b, phase_c as c, worker as w, queue, panel_worker, order as o
from .audit import require,SERVER

SPLIT=o.SPLIT
COUNT=o.UNIT


def prepare(submit=False):
    cases=d.worlds(SPLIT,o.N)
    rule=o.policy()
    folder=w.OUT/SPLIT
    spec=w.protocol(SPLIT,cases)
    spec.pop("protocol")
    spec.update(split=SPLIT,conditions=list(o.MODES),policy=rule,
                records_per_world=COUNT,reader_tokens=c.TOKENS,reader_max_tokens=1,repeat_pairs=50)
    for path in [Path(x.__file__) for x in [b,c,o,queue,panel_worker,o.independent]]+[Path(__file__),d.PLAN.with_name("ORDER.md")]:
        spec["inputs"][path.name]=w.file_hash(path)
    proto=d.digest(spec)
    frozen={"cases":cases,"protocol":dict(spec,protocol=proto)}
    if submit:
        audit=w.load(w.OUT/"audit.json")
        require(audit["status"]=="verified" and audit["source_sha256"]==SERVER and
                (queue.OPS/"queue").is_dir(),"Use audited pool")
        w.save(folder/"overlap.json",o.overlap(cases),exclusive=True)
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
    return folder,proto,cases,rule


def specs(proto):
    for spec in queue.specs("read",SPLIT,proto):
        spec["cmd"][3]="dialects_v2.order_run"
        spec["reuse_group"]=spec["reuse_group"].replace("mi2b_","mi2order_")
        spec["priority"]+=25
        yield spec


def run(mid,expected):
    folder,proto,cases,rule=prepare()
    require(expected==proto,"Changed order protocol")
    spec=next(s for s in specs(proto) if s["model"]==mid)
    panel_worker.run(folder,proto,spec,len(cases)*COUNT,len(cases),
                     lambda start,end:o.group(cases,start,end))


def action(stage,submit=False):
    require(not submit or stage=="read","Submission only for reading")
    folder,proto,cases,rule=prepare(submit)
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
        require(w.load(folder/"overlap.json")==o.overlap(cases),"Changed overlap check")
        out=o.summarize(cases,readers,rule)
        out["protocol"]=proto
        w.save(folder/"verified.json",dict(protocol=proto,verified=True,shards={
            m:w.file_hash(folder/f"read_{m}.done.json") for m in d.MODELS}),exclusive=True)
        w.save(folder/"score.json",out,exclusive=True)
        w.save(folder/"receipt.json",dict(protocol=proto,verified=w.file_hash(folder/"verified.json"),
                                         score=w.file_hash(folder/"score.json")),exclusive=True)
        result.update(contrasts={k:v["worlds"] for k,v in out["comparisons"].items()},adaptation=out["adaptation"]["paired"])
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
