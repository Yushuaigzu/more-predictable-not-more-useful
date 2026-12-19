"""Serial or batched categorical reading in recoverable GPU-pool shards."""
from concurrent.futures import ThreadPoolExecutor
import os
import socket
import time

from idiolects import config
from . import worker as w, phase_b as b, phase_c as c
from .audit import require


def run(folder,proto,spec,total,n,build,block_size=4):
    from idiolects.llm import LLM
    require((folder/"lock.json").is_file(),"Unfrozen panel")
    mid=spec["model"]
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
        def respond(prompt):
            return c.single(api,mid,prompt)
        for start in range(0,n,block_size):
            block=folder/"blocks"/name/f"{start:04d}.json"
            items=build(start,min(start+block_size,n))
            if not block.exists():
                unique=list(dict.fromkeys(job[3] for job in items))
                answers=dict(zip(unique,pool.map(respond,unique)))
                piece=[w.read_one(job,lambda p,unused:answers[p]) for job in items]
                w.save(block,dict(common,started_ns=stamp,rows=piece,start=start),exclusive=True)
            obj=w.load(block)
            require(all(obj[k]==common[k] for k in ("model","stage","revision","protocol","job")) and
                    obj["start"]==start,"Foreign block")
            w.verify_rows(obj["rows"],items)
            rows.extend(obj["rows"])
            hashes[block.name]=w.file_hash(block)
            w.save(folder/f"{name}.progress.json",dict(common,n=len(rows),expected=total))
            print(name,len(rows),"/",total,flush=True)
    require(len(rows)==total,"Wrong membership count")
    output=folder/f"{name}.json"
    w.save(output,dict(common,rows=rows,blocks=hashes))
    w.save(folder/f"{name}.done.json",dict(protocol=proto,complete=True,n=len(rows),
                                           sha256=w.file_hash(output),check=w.file_hash(path)))


def validate(folder,proto,n,specs,block_size=4):
    readers={}
    for spec in specs:
        mid=spec["model"]
        name="read_"+mid
        rows=c.validation(folder,"read",mid,proto)
        payload=w.load(folder/f"{name}.json")
        files=sorted((folder/"blocks"/name).glob("*.json"))
        require(len(files)==(n+block_size-1)//block_size and payload["blocks"]=={p.name:w.file_hash(p) for p in files},
                "Block verification")
        merged=[]
        for idx,path in enumerate(files):
            chunk=w.load(path)
            check=w.load(folder/"checks"/f'{name}_{chunk["started_ns"]}.json')
            c.check_repeats(check,mid,"read",proto)
            require(all(chunk[k]==check[k] for k in ("model","stage","revision","execution_id","host","job"))
                    and chunk["job"]==spec["name"] and chunk["revision"]==config.models()[mid]["revision"]
                    and chunk["start"]==idx*block_size,"Bad execution")
            merged.extend(chunk["rows"])
        require(merged==rows,"Unmatched outputs")
        readers[mid]=rows
    return readers
