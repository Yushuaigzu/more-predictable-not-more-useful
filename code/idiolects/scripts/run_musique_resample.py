"""Uniform Phi-4 rerun on every official MuSiQue dev candidate, with resumable disjoint shards."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu_monitor import write_json
from idiolects import config, run, tasks
from idiolects.experiments import cells
from idiolects.llm import LLM
from idiolects.schemas import io, load_instances
from idiolects.tables import write_cells

AREA = config.RESULTS / "E1/musique_source_v2"
PLAN = AREA / "plan.json"
SHARDS = 12


def read(path):
    return json.loads(path.read_text())


def make_plan(task):
    path = config.data_path(task.cfg["path"])
    rows = task.load_raw()
    ids = [ex["id"] for ex in rows]
    if path.name != "musique_ans_v1.0_dev.jsonl" or len(ids) != 1165 or len(set(ids)) != len(ids):
        raise ValueError("Expected the 1,165 distinct official dev candidates")
    seed = config.load("tasks")["seed"]
    random.Random(seed).shuffle(ids)
    model = config.models()["S"]
    return dict(source_split="official_dev", dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                model=model["hf_id"], revision=model["revision"], execution_id=model["execution_id"],
                protocol=task.source_protocol("S"), seed=seed, top_k=task.cfg["top_k"],
                max_actions=task.cfg["source_max_steps"], prompt=task.source_system(), shards=SHARDS,
                ordered_ids=ids)


def prepare():
    AREA.mkdir(parents=True, exist_ok=True)
    (AREA / "shards").mkdir(exist_ok=True)
    actual = make_plan(tasks.get("musique"))
    if PLAN.exists() and read(PLAN) != actual:
        raise RuntimeError("The pinned rerun manifest differs from the current inputs")
    write_json(PLAN, actual)
    print(f"Pinned {len(actual['ordered_ids'])} candidates and {SHARDS} shards, protocol {actual['protocol']}")


def shard_path(index):
    return AREA / "shards" / f"{index:02d}.json"


def source_shard(index):
    task = tasks.get("musique")
    plan = read(PLAN)
    if make_plan(task) != plan or not 0 <= index < plan["shards"]:
        raise RuntimeError("Invalid shard or changed protocol")
    ids = plan["ordered_ids"][index::plan["shards"]]
    raw = {x["id"]:x for x in task.load_raw()}
    target = shard_path(index)
    with target.with_suffix(".lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX)
        cache = task.source_cache("S")
        processed = set(ids) & cache.keys()
        won = sum(cache[i].won for i in processed)
        def checkpoint():
            write_json(target, dict(index=index, protocol=plan["protocol"], total=len(ids), completed=len(processed),
                       exact_match=won, done=len(processed)==len(ids), host=socket.gethostname(), checked_at=time.time()))
        checkpoint()
        missing = [i for i in ids if i not in processed]
        llm = LLM()
        def sample(i):
            return task.source_episode(llm, raw[i], "S")[3]
        errors = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(sample, i):i for i in missing}
            for future in as_completed(futures):
                i = futures[future]
                try:
                    ep = future.result()
                except Exception as error:
                    errors.append((i, repr(error)))
                    continue
                task.record_source("S", i, ep)
                processed.add(i)
                won += int(ep.won)
                checkpoint()
        if errors:
            raise RuntimeError(f"{len(errors)} source episodes need retry; first: {errors[0]}")
        print(f"Shard {index}: {len(processed)}/{len(ids)} complete", flush=True)


def summarize(plan):
    states = [read(shard_path(i)) for i in range(plan["shards"]) if shard_path(i).is_file()]
    if any(s["protocol"] != plan["protocol"] or s["total"] != len(plan["ordered_ids"][s["index"]::plan["shards"]]) for s in states):
        raise RuntimeError("Incompatible shard checkpoint")
    return dict(candidates=len(plan["ordered_ids"]), completed=sum(s["completed"] for s in states),
                exact_match=sum(s["exact_match"] for s in states), finished_shards=sum(s["done"] for s in states),
                total_shards=plan["shards"], protocol=plan["protocol"])


def finalize(plan):
    task = tasks.get("musique")
    if make_plan(task) != plan:
        raise RuntimeError("Source configuration changed before aggregation")
    raw_ids = [r["instance_id"] for r in io.read(config.RESULTS/"E1/source_episodes_musique_S.jsonl")
               if r.get("protocol_hash")==plan["protocol"] and r.get("model_revision")==plan["revision"]]
    if len(raw_ids) != len(plan["ordered_ids"]) or set(raw_ids) != set(plan["ordered_ids"]):
        raise ValueError("The 1,165 records have missing, duplicate or unexpected candidate IDs")
    replay = LLM(offline=True)
    eligible = task.build(replay, evaluate_all=True)
    progress = summarize(plan)
    wins = sum(won for _, won, _ in task.source_log)
    if (replay.calls or sum(task.selection.values()) != len(raw_ids)
            or len(eligible) != task.selection["eligible"] or progress["completed"] != len(raw_ids)
            or progress["finished_shards"] != plan["shards"] or progress["exact_match"] != wins):
        raise ValueError("Source transcripts, selection counts and shard checkpoints disagree")
    io.write_all(AREA/"eligible.jsonl", eligible)
    unique, seen = [], set()
    for x in eligible:
        q = " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", x.meta["raw"]["question"]).casefold()))
        if q not in seen:
            seen.add(q)
            unique.append(x)
    nd, nt = task.cfg["n_dev"], task.cfg["n_test"]
    devpath, testpath = (config.instances_path("musique", split) for split in ("dev","test"))
    # A rerun after an interrupted finalization must agree with the same plan.
    oldids = {x.instance_id for x in load_instances(devpath)}
    target_n = nd + nt
    cohort = unique[:target_n]
    if len(unique) >= nd:
        dev, _ = run.split_instances(cohort, nd, 0, plan["seed"])
        if oldids and oldids != {x.instance_id for x in dev}:
            raise RuntimeError("Another protocol has already frozen a pilot; inspect before publishing")
    if len(unique) >= target_n:
        run.save_instances("musique", "S", cohort, task.source_log)
        cells.E1(only_task="musique")
    else:
        if testpath.exists():
            raise RuntimeError("A partial collection cannot replace an existing test set")
        if len(unique) >= nd:
            for x in dev:
                x.split = "dev"
            io.write_all(devpath,dev)
        run.save_source_log("musique", "S", task.source_log)
        write_cells("T01",{(config.TASK_LABEL["musique"],"Dev instances"):len(load_instances(devpath)),
                     (config.TASK_LABEL["musique"],"Test instances"):len(load_instances(testpath)),
                     (config.TASK_LABEL["musique"],"Source episodes run"):len(raw_ids),
                     (config.TASK_LABEL["musique"],"Source success (%)"):f"{100*wins/len(raw_ids):.1f}"})
    summary=dict(**progress, eligible=len(eligible), exclusions=dict(task.selection),
                 unique_questions=len(unique), remaining_for_target=max(0,target_n-len(unique)),
                 dev_frozen=len(load_instances(devpath)), test_frozen=len(load_instances(testpath)),
                 eligible_by_hops=dict(Counter(str(x.meta["hops"]) for x in eligible)))
    p=config.RESULTS/"operations/source_phase_status.json"
    state=read(p); done=summary["test_frozen"]==nt and summary["dev_frozen"]==nd
    state["tasks"]["musique"]="done" if done else "blocked_test"
    state.update(phase="complete" if done else "blocked", completed=done and state["tasks"].get("alfworld")=="done",
                 musique=summary,errors=[] if done else [["musique",f"{len(unique)} distinct usable questions; need {target_n}"]],finished_at=time.time())
    write_json(p,state)
    write_json(AREA/"final.json", summary)
    return summary


def watch(wait_for_owner=False):
    with (AREA/"watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if wait_for_owner else fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (AREA/"final.json").is_file():
            return read(AREA/"final.json")
        plan=read(PLAN)
        started=time.time()
        ops=config.RESULTS/"operations"
        write_json(ops/"source_controller.json",dict(host=socket.gethostname(),pid=os.getpid(),started_at=started,
                   role="aggregate official dev source shards"))
        while not (AREA/"final.json").is_file():
            status=summarize(plan)
            write_json(AREA/"status.json",dict(**status, checked_at=time.time()))
            state=read(ops/"source_phase_status.json")
            state.update(host=socket.gethostname(),pid=os.getpid(),started_at=started,completed=False,
                         phase="resampling_musique",musique=status,errors=[])
            state.pop("finished_at",None)
            state["tasks"]["musique"]="running" if status["completed"] else "queued"
            write_json(ops/"source_phase_status.json",state)
            if status["finished_shards"]==plan["shards"]:
                final=finalize(plan)
                print(json.dumps(final),flush=True)
                return final
            time.sleep(15)


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    modes=args.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--shard",type=int)
    modes.add_argument("--watch",action="store_true")
    choice=args.parse_args()
    if choice.prepare:
        prepare()
    elif choice.shard is not None:
        source_shard(choice.shard)
    else:
        watch()
