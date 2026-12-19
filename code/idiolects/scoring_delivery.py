"""Build an auditable checkpoint. No prediction effects or per-writer statistics."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
import re
import subprocess

from idiolects import config, judge
from graph_notes.scorer import MODELS, WORKERS, jobs as graph_jobs
from scoring_common import (ROOT, CODE, OUT, REPORTS, INPUTS, PLAN_HASH, atom, dump, file_sha, line,
                         passed_smoke, require, rows, server_only, smoke_records, utc)


def read_doc(path):
    return json.loads(path.read_bytes())


def timing():
    result = {}
    for mid,r in passed_smoke().items():
        result[mid] = {k:r[k] for k in ("folder","e12_mae","matching_ids","identical","question_mae",
                                     "largest_token_difference","timed","seconds","full_reader_seconds")}
        result[mid]["estimated_gpu_hours"] = r["full_reader_seconds"]/3600
    return dict(readers=result, projected_rows=17280*len(result), excludes_startup=True,
                estimated_sequential_hours=sum(v["estimated_gpu_hours"] for v in result.values()) if result else None)


def key_for(stage, row):
    keys = {"A1": ("uid","writer","arm","context","reader"),
            "A2": ("task","instance_id","writer","context","reader"),
            "A3": ("source","instance_id","writer","reader","condition")}
    return tuple(row[k] for k in keys[stage])


def read_scores(stage, path, fields):
    """Verify source identity, exact note or answer digests, and key uniqueness."""
    expected = {key_for(stage,x):x for x in fields}
    require(len(expected)==len(fields), "Duplicate expected keys")
    got=0
    if path.exists():
        for r in rows(path):
            key=key_for(stage,r)
            require(key in expected, f"Duplicate or unexpected record in {path.name}")
            source=expected.pop(key)
            require(all(r[k]==v for k,v in source.items()), "Source mismatch "+path.name)
            if stage=="A3":
                require(type(r["label"]) is int and int(judge._yes(r["raw_output"]))==r["label"],
                        "Invalid label "+path.name)
            else:
                require(len(r["token_ids"])==len(r["logprobs"])>0 and
                        all(type(x) is int and x>=0 for x in r["token_ids"]) and
                        all(type(x) in (int,float) and -float("inf")<x<=.001 for x in r["logprobs"]),
                        "Invalid scores "+path.name)
            got+=1
    return got,list(expected.values())


def ledger():
    all_jobs=[]
    for target in sorted((REPORTS/"jobs").glob("*/start")):
        job,stage,model,gpu,start,kind,_=target.read_text().strip().split("\t")
        entry=dict(job=job,stage=stage,model=model,gpu_indices=gpu,start=start,kind=kind)
        if target.with_name("end").is_file():
            end,rc=target.with_name("end").read_text().strip().split("\t")
            entry.update(end=end,exit_code=int(rc))
        elif target.with_name("interrupted.json").is_file():
            record=read_doc(target.with_name("interrupted.json"))
            require(record["job"]==job and record["reader"]==model and record["observed_utc"]
                    and record["output_lock_free"] and record["run_lock_free"]
                    and record["prefix_verified"], "Incomplete interruption record")
            entry.update(end=None,exit_code=None,interruption=record)
        dep=target.parent/"deployment/deployment.json"
        if dep.exists():
            entry["deployment"]=read_doc(dep)
        all_jobs.append(entry)
    return all_jobs


def gate_summary():
    tests = (ROOT/"logs/001.log").read_text()
    result=dict(stage0=dict(tests=int(re.search(r"Ran (\d+) tests",tests)[1]),
                skipped=tests.count("... skipped"), pinned=len(re.findall(r"^test_pinned_library_M[1-6] ",tests,re.M)),
                passed=True), stage1=smoke_records())
    if (OUT/"A3_gate.json").exists():
        result["A3"] = {k:v for k,v in read_doc(OUT/"A3_gate.json").items() if k not in ("records","swapped_donors")}
    for name in ["A2_boundaries","a2_preflight","H2_gate","A3_prompt_lengths"]:
        path=REPORTS/(name+".json")
        if path.exists():
            result[name]=read_doc(path)
    path=REPORTS/"A2_cache_checks.json"
    if path.exists():
        result["A2_cache"]={key: {k:v for k,v in entry.items() if k!="records"}
                            for key, entry in read_doc(path)["checks"].items()}
    return result


def missing_reasons():
    errors={}
    for stage,f in [("A2","A2_overlength.jsonl"),("A3","A3_missing.jsonl")]:
        if (REPORTS/f).exists():
            for r in rows(REPORTS/f):
                errors[stage,key_for(stage,r)] = r
    return errors


def products(stage):
    if stage=="A1":
        work=graph_jobs(config.RESULTS)
        for m in MODELS:
            yield OUT/f"A1_scores_{m}.jsonl",[j.fields(m) for j in work]
    elif stage=="A3":
        from second_judge.materials import questions,targets
        yield OUT/"A3_labels.jsonl",[t.fields() for t in targets(questions())]
    elif stage=="A2":
        from handoff_scores.materials import jobs as handoffs
        for m in MODELS:
            yield OUT/f"A2_scores_{m}.jsonl",[j.fields(m) for c in handoffs().values() for j in c]
    else:
        raise ValueError("Unexpected stage")


def audit(stages):
    errors=missing_reasons()
    documented=REPORTS/"not_run.json"
    reasons=read_doc(documented) if documented.exists() else {}
    counts,missing={},[]
    for stage in stages:
        counts[stage]=dict(expected=0,observed=0,missing=0,files={})
        for path, expected in products(stage):
            got,absent=read_scores(stage,path,expected)
            counts[stage]["expected"]+=len(expected)
            counts[stage]["observed"]+=got
            counts[stage]["missing"]+=len(absent)
            counts[stage]["files"][path.name]=got
            for item in absent:
                key=stage,key_for(stage,item)
                if key in errors:
                    missing.append(errors[key])
                    continue
                ctx=item.get("context","")
                reason=next((reasons[t] for t in (f"{stage}.{item['reader']}.{ctx}",
                            f"{stage}.{item['reader']}", f"{stage}.{ctx}",stage)
                            if reasons.get(t)),None)
                require(reason,f"Missing {stage} rows require a run log reason or resumption: {key}")
                missing.append(dict(stage=stage,**item,error=reason))
    if "A3" in stages and (OUT/"A3_gate.json").exists():
        gate=read_doc(OUT/"A3_gate.json")
        for group, entries in gate["records"].items():
            for r in entries:
                if r["label"] is None:
                    missing.append(dict(stage="A3_gate",group=group,**r))
    atom(OUT/"missing.jsonl","".join(line(x).decode() for x in missing))
    return counts


def checksums():
    names = sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*")
                   if p.is_file() and p!=OUT/"SHA256SUMS")
    require(names and not any((OUT/n).is_symlink() for n in names),"Unsafe delivery path")
    checks=subprocess.check_output(["sha256sum","--",*names],cwd=OUT,text=True)
    atom(OUT/"SHA256SUMS",checks)
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=OUT,check=True)


def checkpoint(name):
    server_only()
    stages={"A1":["A1"],"A3":["A1","A3"],"final":["A1","A3","A2"]}[name]
    all_jobs=ledger()
    if name=="final":
        require(all(j.get("end") or j.get("interruption") for j in all_jobs),
                "Unfinished jobs in the final process ledger")
        for job in all_jobs:
            if "interruption" in job:
                # A node lost without a terminal record requires an independent
                # check of the server state and a finished successor deployment.
                require(any(other["model"]==job["model"] and other["stage"]==job["stage"]
                            and other.get("exit_code")==0 and other["start"]>job["start"]
                            for other in all_jobs), "Interrupted job needs a completed recovery")
                from scoring_common import locked
                with locked(ROOT / "runtime" / ("run-"+job["model"]+".lock")):
                    pass
    count=audit(stages)
    gates=gate_summary()
    models={m:dict(hf_id=cfg["hf_id"],revision=cfg["revision"]) for m,cfg in config.models().items()
            if m in MODELS or m=="J2"}
    devices=sorted({d["deployment"]["gpu"] for d in all_jobs+gates["stage1"] if d.get("deployment")})
    since=min(j["start"] for j in all_jobs)
    end=utc()
    info=dict(checkpoint=name,start=since,end=end, times="UTC", job_times=all_jobs, models=models,
              plan_sha256=PLAN_HASH, inputs_sha256=INPUTS,
              model_roster_sha256=file_sha(CODE/"configs/models.yaml"),
              source_manifest_sha256=file_sha(REPORTS/"source_sha256.txt"),
              gpu_types=devices, vllm="0.10.2", dtype="bfloat16", seed=13, temperature=0.0,
              qwen_thinking=False,m3_tokenizer="native Tekken", max_sequences=WORKERS,
              a1_estimate=timing(),gates=gates,rows=count,
              missing_entries=sum(1 for _ in rows(OUT/"missing.jsonl")))
    dump(OUT/"run_info.json",info)
    dump(REPORTS/f"run_info_{name}.json",info)
    checksums()
    atom(REPORTS/f"SHA256SUMS_{name}",(OUT/"SHA256SUMS").read_text())
    print(json.dumps(count))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["estimate","A1","A3","final"])
    args=parser.parse_args()
    if args.step=="estimate":
        result=timing()
        require(result["readers"],"No passing timed smoke measurements")
        dump(REPORTS/"A1_estimate.json",result)
        print(json.dumps(result))
    else:
        checkpoint(args.step)
