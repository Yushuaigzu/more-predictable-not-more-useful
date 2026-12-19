"""D protocol and GPU workers. As in C, every writing block is independently recoverable."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import time

from idiolects import config
from . import design as d, phase_b as b, phase_c as c, worker as w, routing as r, panel_worker as panel, queue
from .audit import require

PILOT,TEST="pilot-d","test-d"
d.SEEDS.update({PILOT:282842,TEST:316227})


def protocol(split,cases,origin):
    require(split in (PILOT,TEST),"D samples only")
    method=origin["selected"]
    require(method in r.METHODS,"Unresolved bridge calibration")
    spec=w.protocol(split,cases)
    spec.pop("protocol")
    paths=[Path(m.__file__) for m in [b,c,r,panel,queue]]+[Path(__file__)]
    for base in ("PLAN_B.md","PLAN_C.md","BRIDGE.md","CHECKS.md","PLAN_D.md"):
        paths.append(d.PLAN.with_name(base))
    for path in paths:
        spec["inputs"][path.name]=w.file_hash(path)
    spec.update(reader_tokens=c.TOKENS,reader_max_tokens=1,repeat_pairs_per_stage=50,method=method,
                starts=4,bridge=origin,lookups_per_reader_world=r.per_case(method))
    return dict(spec,protocol=d.digest(spec))


def specs(split,stage,proto):
    for spec in queue.specs(stage,split,proto):
        spec["cmd"][3]="dialects_v2.phase_d"
        spec["reuse_group"]=spec["reuse_group"].replace("mi2b_","mi2d_")
        yield spec


def run(split,stage,mid,expected):
    from idiolects.llm import LLM
    folder=w.OUT/split
    cases=w.load(folder/"cases.json")
    lock=w.load(folder/"lock.json")
    meta=protocol(split,cases,lock["bridge"])
    require(meta==w.load(folder/"protocol.json") and meta["protocol"]==expected==lock["protocol"]
            and lock["n"]==len(cases) and lock["bridge"]["receipt"]==w.load(w.OUT/"bridge/receipt.json"),
            "Changed protocol")
    spec=next(x for x in specs(split,stage,expected) if x["model"]==mid)
    require(os.environ.get("DIALECT_JOB")==spec["name"],"Wrong worker")
    if stage=="read":
        authors=c.authors(folder,cases,expected)
        method=meta["method"]
        return panel.run(folder,expected,spec,len(cases)*r.per_case(method),len(cases),
                         lambda start,end:r.group(cases,authors,method,start,end))
    require(stage=="write","Unexpected stage")
    m=config.models()[mid]
    require(m.get("base_url","").startswith("http://127.0.0.1:") and os.environ.get("IDIOLECTS_CACHE"),
            "Require private worker endpoint and cache")
    api=LLM()
    api._client(mid)
    threads=spec["max_num_seqs"]
    name=f"write_{mid}"
    common=dict(model=mid,stage=stage,revision=m["revision"],execution_id=m.get("execution_id"),
                host=socket.gethostname(),workers=threads,job=spec["name"],protocol=expected)
    check_path=folder/f"check_{name}.json"
    chunks=folder/"blocks"/name
    stamp=time.time_ns()
    def chat(p,n,s=0):
        return api.chat(mid,[dict(role="user",content=p)],max_tokens=n,sample=s)
    def write(case):
        pref=b.tally(case,[b.constrained(api,mid,p) for _,_,p in b.menus(case)])
        return b.write_case(case,pref,chat)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        prompts=b.repeat()
        a,z=[list(pool.map(lambda p:chat(p,8,s),prompts)) for s in (2*stamp,2*stamp+1)]
        record=dict(common,prompts=prompts,a=a,b=z,matches=sum(i==j for i,j in zip(a,z)),started_ns=stamp)
        w.save(folder/"checks"/f"{name}_{stamp}.json",record,exclusive=True)
        if not check_path.exists():
            w.save(check_path,record,exclusive=True)
        c.check_repeats(w.load(check_path),mid,stage,expected)
        c.check_repeats(record,mid,stage,expected)
        rows=[]
        hashes={}
        for start in range(0,len(cases),4):
            group=cases[start:start+4]
            path=chunks/f"{start:04d}.json"
            if path.exists():
                previous=w.load(path)
                require(all(previous[x]==common[x] for x in ("model","revision","stage","protocol","job"))
                        and previous["start"]==start,"Foreign checkpoint")
                piece=previous["rows"]
            else:
                piece=list(pool.map(write,group))
                w.save(path,dict(common,start=start,started_ns=stamp,rows=piece),exclusive=True)
            b.check_writer(group,piece)
            hashes[path.name]=w.file_hash(path)
            rows.extend(piece)
            w.save(folder/f"{name}.progress.json",dict(common,n=len(rows),expected=len(cases)))
            print(name,len(rows),"/",len(cases),flush=True)
    require(len(rows)==len(cases),"Wrong number of notebooks")
    w.save(folder/f"choices_{mid}.json",dict(protocol=expected,tokens=b.TOKENS[mid],
                                           rows=[r["style"] for r in rows]),exclusive=True)
    path=folder/f"{name}.json"
    w.save(path,dict(common,rows=rows,blocks=hashes))
    w.save(folder/f"{name}.done.json",dict(protocol=expected,sha256=w.file_hash(path),n=len(rows),
                                          check=w.file_hash(check_path),complete=True))


def check_writers(folder,cases,proto):
    authors=c.authors(folder,cases,proto)
    for spec in specs(folder.name,"write",proto):
        mid=spec["model"]
        name="write_"+mid
        obj=w.load(folder/f"{name}.json")
        files=sorted((folder/"blocks"/name).glob("*.json"))
        require(obj["blocks"]=={p.name:w.file_hash(p) for p in files} and len(files)==len(cases)//4,
                "Bad writing checkpoint hashes")
        for i,path in enumerate(files):
            block=w.load(path)
            check=w.load(folder/"checks"/f'{name}_{block["started_ns"]}.json')
            c.check_repeats(check,mid,"write",proto)
            require(all(block[k]==check[k] for k in ("model","stage","revision","host","execution_id","job"))
                    and block["revision"]==config.models()[mid]["revision"] and block["job"]==spec["name"] and
                    block["start"]==i*4 and block["rows"]==authors[mid][i*4:i*4+4],"Writing verification failed")
    return authors


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=(PILOT,TEST))
    parser.add_argument("stage",choices=("write","read"))
    parser.add_argument("mid",choices=d.MODELS)
    parser.add_argument("expected")
    run(**vars(parser.parse_args()))
