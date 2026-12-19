"""Cohort C: unchanged handoffs, one-token forced-choice reading, resumable blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import time

from idiolects import config
from . import design as d, phase_b as b, worker as w
from .audit import require

PILOT, TEST = "pilot-c", "test-c"
d.SEEDS.update({PILOT:223606, TEST:244948})
PER_CASE = len(d.BASE)+len(d.COND)*len(d.MODELS)
TOKENS = {m: b.TOKENS[m][:4] for m in d.MODELS}


def protocol(split,cases):
    require(split in (PILOT,TEST), "Only new C cohorts")
    spec=w.protocol(split,cases)
    spec.pop("protocol")
    for path in [Path(__file__),Path(b.__file__),d.PLAN.with_name("PLAN_B.md"),d.PLAN.with_name("PLAN_C.md")]:
        spec["inputs"][path.name]=w.file_hash(path)
    spec.update(reader_tokens=TOKENS,reader_max_tokens=1,repeat_pairs_per_stage=50)
    return dict(spec,protocol=d.digest(spec))


def single(api,mid,prompt,sample=0):
    model=config.models()[mid]
    extra=dict(allowed_token_ids=TOKENS[mid])
    if model.get("chat_kwargs"):
        extra["chat_template_kwargs"]=model["chat_kwargs"]
    messages=[dict(role="user",content=prompt)]
    payload=dict(kind="v2c_read_one",messages=messages,temperature=0,max_tokens=1,
                 extra=extra,sample=sample)
    key=api._key(mid,payload)
    hit=api.cache.get(key)
    if hit is not None:
        require(hit["letter"] in list("ABCD"),"Invalid cached response")
        return hit["letter"]
    response=api._retry(lambda:api._client(mid).chat.completions.create(
        model=api._served_name(mid),messages=messages,max_tokens=1,temperature=0,extra_body=extra))
    letter=response.choices[0].message.content
    require(letter in list("ABCD"),"Reader endpoint violated allowed_token_ids")
    api.cache.put(key,dict(letter=letter,request=payload,response=response.model_dump(),t=time.time()))
    return letter


def check_repeats(check,mid,stage,proto):
    require(check["model"]==mid and check["stage"]==stage and check["protocol"]==proto,
            "Incompatible short check")
    require(check["prompts"]==b.repeat() and len(check["a"])==len(check["b"])==50,
            "Invalid repeat inputs")
    if stage=="read":
        require(all(x in list("ABCD") for x in check["a"]+check["b"]),"Invalid reader checks")
    require(sum(x==y for x,y in zip(check["a"],check["b"]))==check["matches"]>=49,
            "Repeat check below 98%")


def validation(folder,stage,mid,proto):
    record=w.load(folder/f"check_{stage}_{mid}.json")
    check_repeats(record,mid,stage,proto)
    name=f"{stage}_{mid}"
    data=w.verified(folder,stage,mid,proto)
    marker=w.load(folder/f"{name}.done.json")
    require(marker["n"]==len(data) and marker["check"]==w.file_hash(folder/f"check_{name}.json"),
            "Invalid row count or check hash")
    return data


def authors(folder,cases,proto):
    authors={}
    for mid in d.MODELS:
        rows=validation(folder,"write",mid,proto)
        b.check_writer(cases,rows)
        ballots=w.load(folder/f"choices_{mid}.json")
        require(ballots==dict(protocol=proto,tokens=b.TOKENS[mid],rows=[x["style"] for x in rows]),
                "Inconsistent choices")
        authors[mid]=rows
    return authors


def run(split,stage,mid,expected):
    from idiolects.llm import LLM
    folder=w.OUT/split
    cases=w.load(folder/"cases.json")
    meta=protocol(split,cases)
    require(meta==w.load(folder/"protocol.json") and expected==meta["protocol"] and
            w.load(folder/"lock.json")["protocol"]==expected,"Cohort has changed")
    m=config.models()[mid]
    require(m.get("base_url","").startswith("http://127.0.0.1:") and os.environ.get("IDIOLECTS_CACHE"),
            "Require private worker endpoint and cache")
    api=LLM()
    api._client(mid)
    threads=1 if mid=="M3" else m.get("max_num_seqs",8)
    name=f"{stage}_{mid}"
    common=dict(model=mid,stage=stage,revision=m["revision"],execution_id=m.get("execution_id"),
                host=socket.gethostname(),workers=threads,job=os.environ.get("DIALECT_JOB"),protocol=expected)
    check_path=folder/f"check_{name}.json"
    chunks=folder/"blocks"/name
    stamp=time.time_ns()
    def chat(p,n,s=0):
        return api.chat(mid,[dict(role="user",content=p)],max_tokens=n,sample=s)
    def write(case):
        pref=b.tally(case,[b.constrained(api,mid,p) for _,_,p in b.menus(case)])
        return b.write_case(case,pref,chat)
    def read(job):
        return w.read_one(job,lambda p,n:single(api,mid,p))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        prompts=b.repeat()
        def short(pair):
            p,s=pair
            return chat(p,8,s) if stage=="write" else single(api,mid,p,s)
        a,z=[list(pool.map(short,[(p,s) for p in prompts])) for s in (2*stamp,2*stamp+1)]
        record=dict(common,prompts=prompts,a=a,b=z,matches=sum(i==j for i,j in zip(a,z)),
                    started_ns=stamp)
        w.save(folder/"checks"/f"{name}_{stamp}.json",record,exclusive=True)
        if check_path.exists():
            check_repeats(w.load(check_path),mid,stage,expected)
        else:
            w.save(check_path,record,exclusive=True)
        check_repeats(record,mid,stage,expected)
        other=authors(folder,cases,expected) if stage=="read" else None
        unit=1 if stage=="write" else PER_CASE
        stride=4
        rows=[]
        block_hashes={}
        for start in range(0,len(cases),stride):
            group=cases[start:start+stride]
            path=chunks/f"{start:04d}.json"
            if stage=="read":
                subset={m2:other[m2][start:start+stride] for m2 in d.MODELS}
                jobs=list(w.read_jobs(group,subset))
            else:
                jobs=group
            if path.exists():
                previous=w.load(path)
                require(all(previous[x]==common[x] for x in ("model","revision","stage","protocol","job")),
                        "Foreign checkpoint")
                piece=previous["rows"]
            else:
                piece=list(pool.map(write if stage=="write" else read,jobs))
                w.save(path,dict(common,start=start,started_ns=stamp,rows=piece),exclusive=True)
            if stage=="write":
                b.check_writer(group,piece)
            else:
                w.verify_rows(piece,jobs)
            block_hashes[path.name]=w.file_hash(path)
            rows.extend(piece)
            w.save(folder/f"{name}.progress.json",dict(common,n=len(rows),expected=unit*len(cases)))
            print(name,len(rows),"/",unit*len(cases),flush=True)
    require(len(rows)==unit*len(cases),"Wrong number of outputs")
    if stage=="write":
        w.save(folder/f"choices_{mid}.json",dict(protocol=expected,tokens=b.TOKENS[mid],
                                                rows=[r["style"] for r in rows]),exclusive=True)
    path=folder/f"{name}.json"
    w.save(path,dict(common,rows=rows,blocks=block_hashes))
    w.save(folder/f"{name}.done.json",dict(protocol=expected,sha256=w.file_hash(path),n=len(rows),
                                          check=w.file_hash(check_path),complete=True))


def final_rows(folder,cases,proto):
    writers=authors(folder,cases,proto)
    readers={}
    jobs=list(w.read_jobs(cases,writers))
    for mid in d.MODELS:
        responses=validation(folder,"read",mid,proto)
        w.verify_rows(responses,jobs)
        require(all(x["raw"] in list("ABCD") for x in responses),"Wrong answer channel")
        readers[mid]=responses
        for stage in ("write","read"):
            name=f"{stage}_{mid}"
            obj=w.load(folder/f"{name}.json")
            chunks=folder/"blocks"/name
            files=sorted(chunks.glob("*.json"))
            require(len(files)==(len(cases)+3)//4 and
                    obj["blocks"]=={p.name:w.file_hash(p) for p in files},"Bad checkpoint hashes")
            merged=[]
            for path in files:
                block=w.load(path)
                check=w.load(folder/"checks"/f'{name}_{block["started_ns"]}.json')
                check_repeats(check,mid,stage,proto)
                require(all(block[k]==check[k] for k in ("revision","host","execution_id","job")) and
                        block["revision"]==config.models()[mid]["revision"],"Block execution mismatch")
                merged.extend(block["rows"])
            require(merged==obj["rows"],"Checkpoint output mismatch")
    return writers,readers


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=(PILOT,TEST))
    parser.add_argument("stage",choices=("write","read"))
    parser.add_argument("mid",choices=d.MODELS)
    parser.add_argument("expected")
    run(**vars(parser.parse_args()))
