"""Check actual input spans and generation limits from completed jobs' caches."""
import argparse
from collections import Counter
import json
import sqlite3
from idiolects import config
from . import design as d, worker as w, phase_b as b
from .audit import require


def requests(path,mid):
    entries={}
    served=config.models()[mid]["hf_id"]
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        for (s,) in db.execute("SELECT v FROM cache"):
            obj=json.loads(s)
            req=obj["request"]
            if req.get("sample",0)!=0:
                continue
            key=d.digest(req["messages"][0]["content"])
            resp=obj["response"]
            use=resp["usage"]
            require(len(req["messages"])==1 and req["temperature"]==0,"Unexpected request")
            require(resp["model"]==served,"Wrong serving model")
            require(key not in entries,"Multiple parameter sets for one prompt")
            if "letter" in obj:
                k=6 if req["kind"]=="v2b_single" else 4
                require(req["extra"]["allowed_token_ids"]==b.TOKENS[mid][:k] and req["max_tokens"]==1
                        and use["completion_tokens"]==1 and obj["letter"] in list("ABCDEF"[:k]),
                        "Unexpected forced-choice encoding")
            entries[key]=(obj.get("text",obj.get("letter")),use["prompt_tokens"],
                          use["completion_tokens"],req["max_tokens"],resp["choices"][0]["finish_reason"])
    return entries


def record(counter,prompt,output,entries,seen):
    require(prompt in entries,"Missing cached prompt")
    raw,n,t,lim,why=entries[prompt]
    seen.add(prompt)
    counter["n"]+=1
    counter["max_prompt"]=max(counter["max_prompt"],n)
    counter["max_requested"]=max(counter["max_requested"],n+lim)
    counter["max_generated"]=max(counter["max_generated"],t)
    counter["prompt_tokens"]+=n
    counter["completion_tokens"]+=t
    counter["finish_"+why]+=1
    counter["different_cached_text"]+=int(raw!=output)
    return why


def audit_stage(folder,stage,mid,root):
    spec=w.load(folder/f"{stage}_{mid}.json")
    name=spec["job"]
    match=list(root.glob(name+"*.sqlite"))
    require(len(match)==1,"Cache path missing or ambiguous "+str(name))
    entries=requests(match[0],mid)
    all_requests=Counter()
    final=Counter()
    controls=Counter()
    by_arm={}
    seen=set()
    if stage=="write":
        for row in spec["rows"]:
            style=row["style"]
            for sha,letter in zip(style["prompt_sha256"],style["raw"]):
                record(controls,sha,letter,entries,seen)
            for arm,info in row["notes"].items():
                group=by_arm.setdefault(arm,Counter())
                for i,raw in enumerate(info["raw"]):
                    p=info["prompt"]
                    if i:
                        budget=info["budget"]
                        p+=f"\nThe first attempt exceeded {budget} words. Shorten it to {budget} words at most."
                    sha=d.digest(p)
                    record(all_requests,sha,raw,entries,seen)
                why=record(final,sha,raw,entries,seen)
                record(group,sha,raw,entries,seen)
                group["word_cut"]+=int(info["truncated"])
                group["either_cut"]+=int(info["truncated"] or why=="length")
    else:
        for row in spec["rows"]:
            arm=row["condition"]
            group=by_arm.setdefault(arm,Counter())
            sha=row["prompt_sha256"]
            record(all_requests,sha,row["raw"],entries,seen)
            record(group,sha,row["raw"],entries,seen)
    context=config.models()[mid]["max_context"]
    require(all_requests["max_requested"]<=context and controls["max_requested"]<=context,
            "Input context exceeded")
    require(set(entries)==seen,"Unmatched cache records")
    return dict(main=dict(all_requests),final=dict(final),ballots=dict(controls),
                per_arm={k:dict(v) for k,v in by_arm.items()},context=context,
                unique_cache_keys=len(entries))


def audit(split):
    folder=w.OUT/split
    require((folder/"verified.json").exists() and (folder/"score.json").exists(),"Score first")
    root=d.ROOT.parent/"cache/dialects_v2"
    results={}
    stages=("read",) if split in ("notation","bridge","order") else ("write","read")
    for stage in stages:
        results[stage]={}
        for m in d.MODELS:
            record=audit_stage(folder,stage,m,root)
            results[stage][m]=record
            print(stage,m,record["main"]["n"],"max requested",record["main"]["max_requested"],
                  "differences",record["main"]["different_cached_text"],
                  "final length stops",record["final"].get("finish_length",0),flush=True)
    results.update(protocol=w.load(folder/"lock.json")["protocol"],cohort=split,
                   score_sha256=w.file_hash(folder/"score.json"))
    w.save(folder/"cache_audit.json",results)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split")
    audit(p.parse_args().split)
