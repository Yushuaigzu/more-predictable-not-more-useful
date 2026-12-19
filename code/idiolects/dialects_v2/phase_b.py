"""Pilot B. Keep the original generator and worker byte-identical for cohort A."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import time

from idiolects import config
from . import design as d, worker as w
from .audit import require

PILOT, TEST = "pilot_b", "test_b"
d.SEEDS.update({PILOT:161803, TEST:141421})
# Verified against the six pinned serving tokenizers. Order is A through F.
TOKENS = {m:list(range(32,38)) for m in ("M1","M2","M5")}
TOKENS.update({m:list(range(1065,1071)) for m in ("M3","M4")})
TOKENS["M6"] = [236776,236799,236780,236796,236788,236811]


def protocol(split,cases):
    if split not in (PILOT,TEST):
        return w.protocol(split,cases)
    meta = w.protocol(split,cases)
    meta.pop("protocol")
    for path in [Path(__file__), d.PLAN.with_name("PLAN_B.md")]:
        meta["inputs"][path.name] = w.file_hash(path)
    return dict(meta, protocol=d.digest(meta))


def menus(case):
    for j, initial in enumerate(case["menu"]):
        title = ("Separator between mappings" if j==3 else
                 "Wording for "+case["roles"][j]+" to "+case["roles"][j+1])
        options = d.LAYOUTS if j==3 else [f"X {link} Y" for link in d.LINKS]
        for k in range(6):
            order = initial[k:]+initial[:k]
            prompt = (d.rules(case)+"\nChoose the single expression you would naturally use in your own "
                      "compact handoff notes. X and Y stand for IDs.\n"+title+"\n"+
                      "\n".join(f"{l}) {options[x]}" for l,x in zip(d.LETTERS,order))+
                      "\nPick exactly one. Answer only A, B, C, D, E, or F.")
            yield j,order,prompt


def tally(case, raw):
    require(len(raw)==24, "Incomplete ballot")
    votes = [Counter() for _ in range(4)]
    hashes = []
    for answer,(j,order,prompt) in zip(raw,menus(case)):
        require(answer in list(d.LETTERS), "Invalid ballot")
        votes[j][order[d.LETTERS.index(answer)]] += 1
        hashes.append(d.digest(prompt))
    code = [max(order,key=v.__getitem__) for order,v in zip(case["menu"],votes)]
    return dict(raw=raw,code=code,prompt_sha256=hashes,
                counts=[[v[i] for i in range(6)] for v in votes],
                tie=[sum(z==max(v.values()) for z in v.values())>1 for v in votes])


def constrained(api, mid, prompt):
    m=config.models()[mid]
    extra=dict(allowed_token_ids=TOKENS[mid])
    if m.get("chat_kwargs"):
        extra["chat_template_kwargs"]=m["chat_kwargs"]
    messages=[dict(role="user",content=prompt)]
    payload=dict(kind="v2b_single",messages=messages,temperature=0,max_tokens=1,extra=extra)
    key=api._key(mid,payload)
    hit=api.cache.get(key)
    if hit is not None:
        return hit["letter"]
    response=api._retry(lambda:api._client(mid).chat.completions.create(
        model=api._served_name(mid), messages=messages, max_tokens=1, temperature=0, extra_body=extra))
    letter=response.choices[0].message.content
    require(letter in list(d.LETTERS), "Endpoint did not return one of six allowed tokens")
    api.cache.put(key,dict(letter=letter,request=payload,response=response.model_dump(),t=time.time()))
    return letter


def write_case(case, style, call):
    notes = {f"b{b}":w.summarize(case,call,1,b) for b in d.BUDGETS}
    previous=notes["b50"]["note"]
    for turn in range(2,6):
        item=w.summarize(case,call,turn,50,previous)
        notes[f"turn{turn}"]=item
        previous=item["note"]
    notes["fresh5"]=w.summarize(case,call,5,50)
    return dict(uid=case["uid"],style=style,notes=notes)


def check_writer(cases,rows):
    require(len(cases)==len(rows),"Incomplete writing")
    # Reconstruct the equivalent original menu positions only for the shared fact/length checker.
    translated=[]
    for c,row in zip(cases,rows):
        style=tally(c,row["style"]["raw"])
        require(style==row["style"],"Inconsistent ballot or tie")
        letters="".join(d.LETTERS[order.index(x)] for order,x in zip(c["menu"],style["code"]))
        translated.append(dict(row,style=dict(code=style["code"],raw=[letters])))
        notes=row["notes"]
        for k,item in notes.items():
            prev=None
            if k.startswith("turn"):
                t=int(k[4:])
                prev=notes["b50" if t==2 else "turn"+str(t-1)]["note"]
            else:
                t=5 if k=="fresh5" else 1
            b=int(k[1:]) if k.startswith("b") else 50
            it=iter(item["raw"])
            require(item==w.summarize(c,lambda *_:next(it),t,b,prev),"Note mismatch")
    w.check_writer(cases,translated)


def get_writers(folder,cases,proto):
    writers={m:w.verified(folder,"write",m,proto) for m in d.MODELS}
    for m,rows in writers.items():
        check_writer(cases,rows)
        item=w.load(folder/f"check_{m}.json")
        require(item["protocol"]==proto and item["model"]==m and len(item["a"])==len(item["b"])==50
                and sum(x==y for x,y in zip(item["a"],item["b"]))==item["matches"]>=49,"Bad repeat")
    return writers


def repeat():
    questions=[]
    for i in range(101,151):
        values=[i+3,i-1,i+7]
        values.insert(i%4,i+1)
        opts=" ".join(f"{l}) {v}" for l,v in zip("ABCD",values))
        questions.append(f"Which number comes just after {i}? {opts} Reply with the option letter only.")
    return questions


def run(split,stage,mid,expected):
    from idiolects.llm import LLM
    folder=w.OUT/split
    cases=w.load(folder/"cases.json")
    meta=protocol(split,cases)
    require(meta==w.load(folder/"protocol.json") and meta["protocol"]==expected,"Input lock")
    m=config.models()[mid]
    require(m.get("base_url","").startswith("http://127.0.0.1:") and os.environ.get("IDIOLECTS_CACHE"),
            "Requires local worker endpoint and private job cache")
    api=LLM()
    api._client(mid)
    def call(prompt,limit,sample=0):
        return api.chat(mid,[dict(role="user",content=prompt)],max_tokens=limit,sample=sample)
    name=stage+"_"+mid
    threads=1 if mid=="M3" else m.get("max_num_seqs",8)
    common=dict(model=mid,revision=m["revision"],execution_id=m.get("execution_id"),host=socket.gethostname(),
                workers=threads,stage=stage,protocol=expected,job=os.environ.get("DIALECT_JOB"))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        if stage=="write":
            prompts=repeat()
            a,b=[list(pool.map(lambda p:call(p,8,s),prompts)) for s in (101,102)]
            matches=sum(x==y for x,y in zip(a,b))
            w.save(folder/f"check_{mid}.json",dict(common,prompts=prompts,a=a,b=b,matches=matches),exclusive=True)
            require(matches>=49,"Repeat check below 98%")
            def ballot(case):
                return tally(case,[constrained(api,mid,p) for _,_,p in menus(case)])
            choices=list(pool.map(ballot,cases))
            w.save(folder/f"choices_{mid}.json",dict(protocol=expected,tokens=TOKENS[mid],rows=choices),exclusive=True)
            print(name,"valid choices",len(choices)*24,flush=True)
            jobs=list(zip(cases,choices))
            fn=lambda j:write_case(*j,call)
        else:
            jobs=list(w.read_jobs(cases,get_writers(folder,cases,expected)))
            fn=lambda j:w.read_one(j,call)
        rows=[]
        for row in pool.map(fn,jobs):
            rows.append(row)
            if len(rows)%(4 if stage=="write" else 100)==0 or len(rows)==len(jobs):
                w.save(folder/f"{name}.progress.json",dict(common,n=len(rows),expected=len(jobs)))
                print(name,len(rows),"/",len(jobs),flush=True)
    path=folder/f"{name}.json"
    w.save(path,dict(common,rows=rows))
    if stage=="write":
        check_writer(cases,rows)
    else:
        w.verify_rows(rows,jobs)
    w.save(folder/f"{name}.done.json",dict(complete=True,protocol=expected,sha256=w.file_hash(path),n=len(rows)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=(PILOT,TEST))
    parser.add_argument("stage",choices=("write","read"))
    parser.add_argument("mid",choices=d.MODELS)
    parser.add_argument("expected")
    run(**vars(parser.parse_args()))
