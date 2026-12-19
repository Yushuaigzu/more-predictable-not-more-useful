"""Summarize existing deployment metadata without opening any unanswered trial."""
import argparse
import time
from . import design as d
from .worker import OUT, load, save
from .audit import require
from idiolects import config

OPS=d.ROOT.parent/"operations"/"idle_pool"


def collect(folder):
    lock=load(folder/"lock.json")
    proto=lock["protocol"]
    meta=dict(protocol=proto,checked_at=time.time(),attempts={},pending=[],stage="write")
    require((OPS/"queue").is_dir(),"This check runs in the project GPU pool")
    stages=("read",) if folder.name in ("notation","bridge") else ("write","read")
    for stage in stages:
        pending=[]
        for mid in d.MODELS:
            name=f"mi2_{folder.name}_{proto[:10]}_{stage}_{mid}"
            area=OPS/name
            current=load(area/"status.json") if (area/"status.json").is_file() else {}
            state=current.get("state","queued" if (OPS/"queue"/(name+".json")).is_file() else "not_submitted")
            row={k:current.get(k) for k in ("attempt","started_at","finished_at","agreement")}
            row.update(state=state,attempts=[])
            for trial in sorted(area.glob("attempt_*")):
                dep=trial/"deployment.json"
                e0=trial/"checks"/"E0"/("model_"+mid+".json")
                desc=dict(number=int(trial.name.split("_")[-1]))
                if dep.is_file():
                    r=load(dep)
                    args=r["command"]
                    desc.update(revision=r["revision"],packages=r["packages"],shared=r["shared_gpu"],
                                hardware=r["hardware"][0]["name"],at=r["started_at"])
                    for k in ["--max-num-seqs","--max-model-len","--dtype","--seed"]:
                        if k in args:
                            desc[k[2:].replace("-","_")]=str(args[args.index(k)+1])
                if e0.is_file():
                    rec=load(e0)
                    desc["platform"]={k:rec.get(k) for k in ("execution_id","revision","resolve","smoke","determinism",
                                                            "cache_replayed","cache_gpu_calls")}
                row["attempts"].append(desc)
            if state=="done":
                last=next(t for t in row["attempts"] if t["number"]==row["attempt"])
                ep=last["platform"]
                check=folder/f"check_{stage}_{mid}.json"
                if not check.exists() and stage=="write":
                    check=folder/f"check_{mid}.json"
                if check.exists():
                    row["short_pairs"]=load(check)["matches"]
                ok=(ep["resolve"] and ep["smoke"] and ep["cache_gpu_calls"]==0 and ep["cache_replayed"]==(84 if mid in ("M1","M2") else 83)
                    and ep["determinism"]==row["agreement"]>=.98
                    and last["revision"]==ep["revision"]==config.models()[mid]["revision"]
                    and last["dtype"]=="bfloat16" and last["seed"]=="13")
                row["platform_pass"]=bool(ok)
            else:
                pending.append([name,state])
            meta["attempts"][f"{stage}_{mid}"]=row
        if stage=="write" or not meta["pending"]:
            meta.update(pending=pending,stage=stage)
    return meta


def snapshot(split):
    folder=OUT/split
    result=collect(folder)
    save(folder/"deployments.json",result)
    print(split,result["stage"],"pending",len(result["pending"]),"verified deployments",
          sum(r.get("platform_pass",False) for r in result["attempts"].values()),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split")
    snapshot(p.parse_args().split)
