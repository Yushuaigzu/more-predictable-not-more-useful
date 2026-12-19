"""Run one explicitly requested stage of the locked C experiment in the ACL02 worker pool."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import time

from . import design as d, worker as w, queue, score as scoring, phase_b as b, phase_c as c
from .audit import SERVER,require


def sha():
    return {**scoring.analysis_version(), "cohort.py":w.file_hash(Path(__file__)),
            "queue.py":w.file_hash(Path(queue.__file__))}


def graph(case):
    return d.digest([sorted(layer) for layer in case["stages"][0]])


def roster(split):
    require(split in (c.PILOT,c.TEST),"Wrong cohort")
    gate=None
    previous=d.worlds()+d.worlds(b.PILOT)
    n=d.PILOT
    if split==c.TEST:
        path=w.OUT/c.PILOT
        pilot=w.load(path/"score.json")
        receipt=w.load(path/"receipt.json")
        require(receipt["score"]==w.file_hash(path/"score.json") and
                receipt["protocol"]==pilot["protocol"]==c.protocol(c.PILOT,d.worlds(c.PILOT))["protocol"] and
                pilot["analysis"]==sha(),"Pilot version changed")
        require(pilot["cohort"]==c.PILOT and pilot["n"]==d.PILOT and pilot["proceed"] and
                len(pilot["gates"])==7 and all(pilot["gates"].values()) and pilot["power"]["passed"],
                "Pilot must pass all gates")
        n=pilot["power"]["n"]
        require(160<=n<=800 and n%8==0 and pilot["power"]["trials"][-1]["power"]>=.9,
                "Power requirement")
        previous+=d.worlds(c.PILOT)
        gate=dict(receipt=receipt,power=pilot["power"],gates=pilot["gates"])
    cases=d.worlds(split,n)
    keys={graph(v) for v in cases}
    require(len(keys)==n and not keys&{graph(v) for v in previous},"Repeated graph")
    return cases,gate


def prepare(split,submit):
    cases,gate=roster(split)
    folder=w.OUT/split
    meta=c.protocol(split,cases)
    proto=meta["protocol"]
    if submit:
        audit=w.load(w.OUT/"audit.json")
        require(audit["status"]=="verified" and audit["source_sha256"]==SERVER,"Invalid audit")
        require((queue.OPS/"queue").is_dir(),"Pool is unavailable")
        w.save(folder/"cases.json",cases,exclusive=True)
        w.save(folder/"protocol.json",meta,exclusive=True)
        locked=folder/"lock.json"
        if not locked.exists():
            require(not list(folder.glob("*.done.json")),"Late lock")
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
            record=dict(protocol=proto,n=len(cases),git=head,pilot_gate=gate,locked_at=time.time())
            w.save(folder/"analysis_lock.json",dict(protocol=proto,git=head,sha256=sha()),exclusive=True)
            w.save(locked,record,exclusive=True)
    if (folder/"lock.json").exists():
        record=w.load(folder/"lock.json")
        require(record["n"]==len(cases) and record["pilot_gate"]==gate and record["protocol"]==proto and
                w.load(folder/"protocol.json")==meta and w.load(folder/"cases.json")==cases,"Invalid lock")
        require(w.load(folder/"analysis_lock.json")==dict(protocol=proto,git=record["git"],sha256=sha()),
                "Analysis changed")
    return folder,cases,proto


def specs(split,stage,proto):
    for spec in queue.specs(stage,split,proto):
        spec["cmd"][3]="dialects_v2.phase_c"
        spec["reuse_group"]=spec["reuse_group"].replace("mi2b_","mi2c_")
        yield spec


def status(split,proto,up_to,submit=False):
    folder=w.OUT/split
    attempts={}
    for stage in ("write","read"):
        pending=[]
        for spec in specs(split,stage,proto):
            name,mid=spec["name"],spec["model"]
            path=queue.OPS/"queue"/(name+".json")
            if submit and stage==up_to and not path.exists():
                w.save(path,spec,exclusive=True)
            if path.exists():
                require(w.load(path)==spec,"Job key conflict "+name)
            record=queue.OPS/name/"status.json"
            obj=w.load(record) if record.exists() else {}
            state=obj.get("state","queued" if path.exists() else "not_submitted")
            entry={k:obj.get(k) for k in ("attempt","agreement","started_at","finished_at")}
            entry["state"]=state
            attempts[stage+"_"+mid]=entry
            if state=="done":
                require(path.exists() and (folder/f"{stage}_{mid}.done.json").exists() and
                        entry["agreement"] is not None and entry["agreement"]>=.98,"Missing platform checks "+name)
            else:
                pending.append([name,state])
        if pending or stage==up_to:
            break
    record=dict(protocol=proto,stage=stage,pending=pending,attempts=attempts,checked_at=time.time())
    if (queue.OPS/"queue").exists() and (folder/"lock.json").exists():
        w.save(folder/"queue_status.json",record)
    return record


def final_score(folder,cases,proto):
    require((folder/"lock.json").is_file(),"Missing lock")
    writers,readers=c.final_rows(folder,cases,proto)
    verify=dict(protocol=proto,n=len(cases),verified=True,shards={
        p.name:w.file_hash(p) for p in sorted(folder.glob("*.done.json"))})
    require(len(verify["shards"])==12,"Incomplete shards")
    w.save(folder/"verified.json",verify,exclusive=True)
    if (folder/"receipt.json").exists():
        require(w.load(folder/"receipt.json")["score"]==w.file_hash(folder/"score.json"),"Score changed")
        return w.load(folder/"score.json")
    outcome=scoring.aggregate(cases,writers,readers)
    require(outcome["read_count"]==len(cases)*6*c.PER_CASE,"Incomplete crossings")
    outcome["writer_check"]["ballots"]={m:dict(
        tie_rate=sum(sum(r["style"]["tie"]) for r in writers[m])/(4*len(cases)),
        positions=dict(Counter(v for r in writers[m] for v in r["style"]["raw"]))) for m in d.MODELS}
    outcome["positions"]={m:{k:dict(Counter(r["raw"] for r in readers[m] if r["condition"]==k))
                             for k in (*d.BASE,*d.COND)} for m in d.MODELS}
    outcome.update(protocol=proto,cohort=folder.name,analysis=sha(),
                   repeats={s:{m:w.load(folder/f"check_{s}_{m}.json")["matches"] for m in d.MODELS}
                            for s in ("write","read")})
    require((outcome["power"] is not None)==(folder.name==c.PILOT),"Wrong analysis mode")
    w.save(folder/"score.json",outcome,exclusive=True)
    w.save(folder/"receipt.json",dict(protocol=proto,score=w.file_hash(folder/"score.json"),
                                     verified=w.file_hash(folder/"verified.json")),exclusive=True)
    return outcome


def step(split,stage,submit=False):
    require(not submit or stage in ("write","read"),"Only writing or reading may be submitted")
    folder,cases,proto=prepare(split,submit and stage=="write")
    if not submit and stage in ("write","read"):
        return dict(protocol=proto,n=len(cases),dry_run=[s["name"] for s in specs(split,stage,proto)])
    require((folder/"lock.json").exists(),"Must start with writing")
    if stage=="read" or stage=="score":
        require(not status(split,proto,"write")["pending"],"Writing incomplete")
        if stage=="read":
            c.authors(folder,cases,proto)
    state=status(split,proto,stage if stage=="write" else "read",submit)
    if stage=="score":
        require(not state["pending"],"Reading incomplete")
        result=final_score(folder,cases,proto)
        return dict(n=result["n"],gates=result["gates"],power=result["power"],proceed=result["proceed"])
    return dict(n=len(cases),protocol=proto,stage=state["stage"],pending=state["pending"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=(c.PILOT,c.TEST))
    p.add_argument("stage",choices=("write","read","status","score"))
    p.add_argument("--submit",action="store_true")
    print(step(**vars(p.parse_args())),flush=True)
