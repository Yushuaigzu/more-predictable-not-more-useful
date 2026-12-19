"""One explicit stage of D. Refuse changed diagnostics, test sample size or programs."""
import argparse
from pathlib import Path
import subprocess
import time

from . import design as d, worker as w, phase_b as b, phase_c as c, phase_d as q
from . import queue, panel_worker, routing, score_d, score, bridge, deployments
from .audit import SERVER,require


def sha():
    hashes=score.analysis_version()
    for mod in (q,queue,panel_worker,routing,score_d,deployments):
        hashes[Path(mod.__file__).name]=w.file_hash(Path(mod.__file__))
    hashes[Path(__file__).name]=w.file_hash(Path(__file__))
    return hashes


def validate_evidence(folder):
    receipt=w.load(folder/"receipt.json")
    check=w.load(folder/"independent.json")
    platform=w.load(folder/"deployments.json")
    cache=w.load(folder/"cache_audit.json")
    require(receipt["score"]==w.file_hash(folder/"score.json")==check["score_sha256"]==cache["score_sha256"]
            and check["verified"] and w.file_hash(folder/"verified.json")==receipt["verified"]
            and platform["protocol"]==receipt["protocol"]==cache["protocol"] and not platform["pending"]
            and len(platform["attempts"])==(6 if folder.name==bridge.SPLIT else 12)
            and all(x["platform_pass"] and x["short_pairs"]>=49 for x in platform["attempts"].values()),
            "Evidence checks have not passed")
    return receipt


def origin():
    folder,proto,_,_=bridge.prepare()
    receipt=validate_evidence(folder)
    result=w.load(folder/"score.json")
    selected=bridge.select(result["pooled"])
    require(result["protocol"]==proto==receipt["protocol"] and selected==result["selected"]
            and selected==w.load(folder/"independent.json")["selected"] and selected in routing.METHODS,
            "No eligible diagnostic method")
    return dict(selected=selected,receipt=receipt)


def graph(case):
    return d.digest([sorted(layer) for layer in case["stages"][0]])


def roster(split):
    require(split in (q.PILOT,q.TEST),"D only")
    seed=origin()
    pilot_gate=None
    previous=d.worlds()+d.worlds(b.PILOT)+d.worlds(c.PILOT)+w.load(w.OUT/"notation/cases.json")
    n=d.PILOT
    if split==q.TEST:
        path=w.OUT/q.PILOT
        pilot=w.load(path/"score.json")
        receipt=validate_evidence(path)
        require(receipt["protocol"]==pilot["protocol"]==q.protocol(q.PILOT,d.worlds(q.PILOT),seed)["protocol"]
                and pilot["analysis"]==sha() and pilot["method"]==seed["selected"],"Pilot version changed")
        require(pilot["cohort"]==q.PILOT and pilot["n"]==d.PILOT and pilot["proceed"] and
                len(pilot["gates"])==7 and all(pilot["gates"].values()) and pilot["power"]["passed"],
                "Pilot must pass all gates")
        n=pilot["power"]["n"]
        require(160<=n<=800 and n%8==0 and pilot["power"]["trials"][-1]["power"]>=.9 and
                pilot["power"]["trials"][-1]["n"]==n,"Power requirement")
        previous+=d.worlds(q.PILOT)
        pilot_gate=dict(receipt=receipt,power=pilot["power"],gates=pilot["gates"])
    cases=d.worlds(split,n)
    keys={graph(v) for v in cases}
    require(len(keys)==n and not keys&{graph(v) for v in previous},"Repeated graph")
    return cases,dict(bridge=seed,pilot=pilot_gate)


def prepare(split,submit):
    cases,gate=roster(split)
    folder=w.OUT/split
    meta=q.protocol(split,cases,gate['bridge'])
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
            record=dict(protocol=proto,n=len(cases),git=head,pilot_gate=gate.get('pilot'),bridge=gate['bridge'],locked_at=time.time())
            w.save(folder/"analysis_lock.json",dict(protocol=proto,git=head,sha256=sha()),exclusive=True)
            w.save(locked,record,exclusive=True)
    if (folder/"lock.json").exists():
        record=w.load(folder/"lock.json")
        require(record["n"]==len(cases) and record["pilot_gate"]==gate.get("pilot") and record["bridge"]==gate["bridge"] and record["protocol"]==proto and
                w.load(folder/"protocol.json")==meta and w.load(folder/"cases.json")==cases,"Invalid lock")
        require(w.load(folder/"analysis_lock.json")==dict(protocol=proto,git=record["git"],sha256=sha()),
                "Analysis changed")
    return folder,cases,proto


def status(split,proto,up_to,submit=False):
    folder=w.OUT/split
    attempts={}
    for stage in ("write","read"):
        pending=[]
        for spec in q.specs(split,stage,proto):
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
    lock=w.load(folder/"lock.json")
    method=lock["bridge"]["selected"]
    require(lock["protocol"]==proto and w.load(folder/"analysis_lock.json")["sha256"]==sha(),"Changed cohort")
    platform=deployments.snapshot(folder.name)
    require(len(platform["attempts"])==12 and not platform["pending"] and
            all(x["platform_pass"] and x["short_pairs"]>=49 for x in platform["attempts"].values()),
            "Bad deployment checks")
    writers=q.check_writers(folder,cases,proto)
    readers=panel_worker.validate(folder,proto,len(cases),q.specs(folder.name,"read",proto))
    verify=dict(protocol=proto,n=len(cases),verified=True,shards={
        p.name:w.file_hash(p) for p in sorted(folder.glob("*.done.json"))})
    require(len(verify["shards"])==12,"Missing shards")
    w.save(folder/"verified.json",verify,exclusive=True)
    if (folder/"receipt.json").is_file():
        receipt=w.load(folder/"receipt.json")
        require(receipt["score"]==w.file_hash(folder/"score.json") and
                receipt["verified"]==w.file_hash(folder/"verified.json") and
                receipt["protocol"]==proto,"Changed final score")
        return w.load(folder/"score.json")
    outcome=score_d.score(cases,writers,readers,method,folder.name==q.PILOT)
    outcome.update(protocol=proto,cohort=folder.name,analysis=sha(),
                   repeats={s:{m:w.load(folder/f"check_{s}_{m}.json")["matches"] for m in d.MODELS}
                            for s in ("write","read")})
    w.save(folder/"score.json",outcome,exclusive=True)
    w.save(folder/"receipt.json",dict(protocol=proto,score=w.file_hash(folder/"score.json"),
                                     verified=w.file_hash(folder/"verified.json")),exclusive=True)
    return outcome


def step(split,stage,submit=False):
    require(not submit or stage in ("write","read"),"Only writing or reading may be submitted")
    folder,cases,proto=prepare(split,submit and stage=="write")
    if not submit and stage in ("write","read"):
        return dict(protocol=proto,n=len(cases),dry_run=[s["name"] for s in q.specs(split,stage,proto)])
    require((folder/"lock.json").exists(),"Must start with writing")
    if stage in ("read","score"):
        require(not status(split,proto,"write")["pending"],"Writing incomplete")
        if stage=="read":q.check_writers(folder,cases,proto)
    state=status(split,proto,stage if stage=="write" else "read",submit)
    if stage=="score":
        require(not state["pending"],"Reading incomplete")
        result=final_score(folder,cases,proto)
        return dict(n=result["n"],gates=result["gates"],power=result["power"],proceed=result["proceed"])
    return dict(n=len(cases),protocol=proto,stage=state["stage"],pending=state["pending"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=(q.PILOT,q.TEST))
    p.add_argument("stage",choices=("write","read","status","score"))
    p.add_argument("--submit",action="store_true")
    print(step(**vars(p.parse_args())),flush=True)
