"""Explicit submission, isolated read worker and post-score checks for the notation panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import time

from idiolects import config
from . import design as d, worker as w, notation as n, phase_b as b, phase_c as c, queue
from .audit import require,SERVER


def prepare(submit=False):
    folder=w.OUT/n.SPLIT
    cases=d.worlds(n.SPLIT,n.N)
    n.check_overlap(cases)
    profile=n.calibrate()
    jobs,refs=n.layout(cases,profile)
    spec=w.protocol(n.SPLIT,cases)
    spec.pop("protocol")
    spec.update(conditions=list(n.ARMS),reader_tokens=c.TOKENS,reader_max_tokens=1,
                profile=d.digest(profile),manifest=d.digest(refs),repeat_pairs=50)
    for mod in (n,c,b,n.stats,n.independent,queue):
        path=Path(mod.__file__)
        spec["inputs"][path.name]=w.file_hash(path)
    for path in (Path(__file__),d.PLAN.with_name("NOTATION.md")):
        spec["inputs"][path.name]=w.file_hash(path)
    proto=d.digest(spec)
    frozen={"cases":cases,"profile":profile,"manifest":refs,"protocol":dict(spec,protocol=proto)}
    if submit:
        audit=w.load(w.OUT/"audit.json")
        require(audit["status"]=="verified" and audit["source_sha256"]==SERVER and
                (queue.OPS/"queue").is_dir(),"Must use existing audited pool")
        for k,x in frozen.items():
            w.save(folder/(k+".json"),x,exclusive=True)
        if not (folder/"lock.json").exists():
            require(not list(folder.glob("read_*.json")),"Too late to lock")
            head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
            w.save(folder/"lock.json",dict(protocol=proto,n=n.N,git=head,locked_at=time.time(),
                                           exploratory=True),exclusive=True)
    if (folder/"lock.json").exists():
        lock=w.load(folder/"lock.json")
        require(lock["n"]==n.N and lock["protocol"]==proto and lock["exploratory"],"Wrong lock")
        for k,x in frozen.items():
            require(w.load(folder/(k+".json"))==x,"Changed "+k)
    return folder,proto,cases,profile,jobs,refs


def specs(proto):
    for spec in queue.specs("read",n.SPLIT,proto):
        spec["cmd"][3]="dialects_v2.notation_run"
        spec["reuse_group"]=spec["reuse_group"].replace("mi2b_","mi2n_")
        spec["priority"]+=25
        yield spec


def run(mid,expected):
    from idiolects.llm import LLM
    folder,proto,cases,profile,jobs,refs=prepare()
    require(proto==expected and (folder/"lock.json").is_file(),"Unfrozen panel")
    spec=next(s for s in specs(proto) if s["model"]==mid)
    model=config.models()[mid]
    require(model.get("base_url","").startswith("http://127.0.0.1:") and
            os.environ.get("IDIOLECTS_CACHE") and os.environ.get("DIALECT_JOB")==spec["name"],
            "Unrecognized endpoint or cache")
    threads=spec["max_num_seqs"]
    api=LLM()
    api._client(mid)
    name="read_"+mid
    stamp=time.time_ns()
    common=dict(model=mid,stage="read",revision=model["revision"],execution_id=model.get("execution_id"),
                host=socket.gethostname(),workers=threads,job=spec["name"],protocol=proto)
    path=folder/f"check_{name}.json"
    rows=[]
    hashes={}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        prompts=b.repeat()
        a,z=[list(pool.map(lambda p:c.single(api,mid,p,s),prompts)) for s in (stamp*2,stamp*2+1)]
        check=dict(common,prompts=prompts,a=a,b=z,matches=sum(v==u for v,u in zip(a,z)),started_ns=stamp)
        w.save(folder/"checks"/f"{name}_{stamp}.json",check,exclusive=True)
        if not path.exists():w.save(path,check,exclusive=True)
        c.check_repeats(w.load(path),mid,"read",proto)
        c.check_repeats(check,mid,"read",proto)
        def respond(job):
            return w.read_one(job,lambda p,unused:c.single(api,mid,p))
        for start in range(0,len(cases),8):
            block=folder/"blocks"/name/f"{start:04d}.json"
            items=[job for group in jobs[start:start+8] for job in group]
            if not block.exists():
                piece=list(pool.map(respond,items))
                w.save(block,dict(common,started_ns=stamp,rows=piece,start=start),exclusive=True)
            obj=w.load(block)
            require(all(obj[k]==common[k] for k in ("model","stage","revision","protocol","job")) and
                    obj["start"]==start,"Foreign block")
            w.verify_rows(obj["rows"],items)
            rows.extend(obj["rows"])
            hashes[block.name]=w.file_hash(block)
            w.save(folder/f"{name}.progress.json",dict(common,n=len(rows),expected=refs["unique"]))
            print(name,len(rows),"/",refs["unique"],flush=True)
    output=folder/f"{name}.json"
    w.save(output,dict(common,rows=rows,blocks=hashes))
    w.save(folder/f"{name}.done.json",dict(protocol=proto,complete=True,n=len(rows),
                                           sha256=w.file_hash(output),check=w.file_hash(path)))


def validate(folder,proto,jobs):
    readers={}
    for spec in specs(proto):
        mid=spec["model"]
        name="read_"+mid
        rows=c.validation(folder,"read",mid,proto)
        payload=w.load(folder/f"{name}.json")
        files=sorted((folder/"blocks"/name).glob("*.json"))
        require(len(files)==(len(jobs)+7)//8 and payload["blocks"]=={p.name:w.file_hash(p) for p in files},
                "Block verification")
        merged=[]
        for idx,path in enumerate(files):
            chunk=w.load(path)
            check=w.load(folder/"checks"/f'{name}_{chunk["started_ns"]}.json')
            c.check_repeats(check,mid,"read",proto)
            require(all(chunk[k]==check[k] for k in ("model","stage","revision","execution_id","host","job"))
                    and chunk["job"]==spec["name"] and chunk["revision"]==config.models()[mid]["revision"]
                    and chunk["start"]==idx*8,"Bad execution")
            merged.extend(chunk["rows"])
        require(merged==rows,"Unmatched outputs")
        readers[mid]=rows
    return readers


def action(stage,submit=False):
    require(not submit or stage=="read","Submission only for explicit reading command")
    folder,proto,cases,profile,jobs,refs=prepare(submit)
    result=dict(protocol=proto,worlds=len(cases),records=refs["unique"]*6)
    if stage=="read" and not submit:return result
    require((folder/"lock.json").exists(),"Unfrozen experiment")
    pending=[]
    for spec in specs(proto):
        path=queue.OPS/"queue"/(spec["name"]+".json")
        if submit:w.save(path,spec,exclusive=True)
        require(w.load(path)==spec,"Changed job")
        status=queue.OPS/spec["name"]/"status.json"
        rec=w.load(status) if status.is_file() else {}
        if rec.get("state")!="done":
            pending.append([spec["model"],rec.get("state","queued")])
        else:
            require(rec["agreement"]>=.98,"Failed platform repeat")
    if stage=="score":
        require(not pending,"Reading incomplete")
        readers=validate(folder,proto,jobs)
        output=n.analyze(cases,profile,readers,jobs,refs)
        output["protocol"]=proto
        w.save(folder/"verified.json",dict(protocol=proto,verified=True,shards={
            m:w.file_hash(folder/f"read_{m}.done.json") for m in d.MODELS}),exclusive=True)
        w.save(folder/"score.json",output,exclusive=True)
        w.save(folder/"receipt.json",dict(protocol=proto,verified=w.file_hash(folder/"verified.json"),
                                         score=w.file_hash(folder/"score.json")),exclusive=True)
        result["estimates"]={a:output["profiles"]["valid"][a]["delta"] for a in n.ARMS}
    return dict(result,pending=pending)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("read","status","score",n.SPLIT))
    p.add_argument("args",nargs="*")
    p.add_argument("--submit",action="store_true")
    a=p.parse_args()
    if a.stage==n.SPLIT:
        require(len(a.args)==3 and a.args[0]=="read" and a.args[1] in d.MODELS,"Bad worker")
        run(*a.args[1:])
    else:
        require(not a.args,"Unrecognized arguments")
        print(action(a.stage,a.submit),flush=True)
