"""Compare one common ALFWorld reader prompt against the original on the frozen dev episodes."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu_monitor import write_json
from idiolects import config, protocol, reader, run, tasks
from idiolects.schemas import io

EXP = "pilot_alfworld_reader_prompt"
PILOT = ROOT / "results/E2"
AREA = PILOT / "calibration" / EXP


def read(path):
    return json.loads(path.read_text())


def setup():
    config.RESULTS = AREA.parent
    cfg = run.exp_cfg(EXP)
    dev = run.instances("alfworld", "dev")
    if len(dev) != 60 or len({i.instance_id for i in dev}) != 60 or cfg["readers"] != config.model_group("matrix"):
        raise ValueError("Expected the six matrix readers and 60 distinct frozen dev instances")
    if config.task_cfg("alfworld")["reader_max_steps"] != 30 or any(c.bound != "full" for c in cfg["conditions"]):
        raise ValueError("Both arms require Full context and the original 30-step cap")
    protocol.guard(EXP, cfg, "alfworld", dev)
    manifest = read(AREA / "protocol_alfworld.json")
    task = tasks.get("alfworld")
    prompts = {c.name: reader.agent_system(task, c) for c in cfg["conditions"]}
    return manifest, dict(task="alfworld", split="dev", bound="full", cap=30, acceptance=[.20,.90],
                          models=cfg["readers"], ids=sorted(i.instance_id for i in dev),
                          instance_hash=manifest["instance_hash"], manifest_hash=protocol.digest(manifest),
                          prompts=prompts, diagnostics="Identical final action and observation repeated at least five times.",
                          decision="Report all six paired rates. The common prompt meets the pilot criterion if each revised Full rate lies in [0.20, 0.90].")


def scored(rows, mid, condition, ids):
    items = [r for r in rows if r["task"] == "alfworld" and r["condition"] == condition and r["reader"] == mid]
    result = {r["instance_id"]: r for r in items}
    if (len(items) != len(result) or not result.keys() <= ids or
            any(r["writer"] is not None or r["budget"] is not None or r["sample"] != 0
                or r["success"] not in (0, 1) or not r["transcript"] for r in items)):
        raise ValueError(f"Unexpected Full records for {mid}/{condition}")
    return result


def prepare():
    AREA.mkdir(parents=True, exist_ok=True)
    (AREA / "by_model").mkdir(exist_ok=True)
    with (AREA / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest, plan = setup()
        plan_path = AREA / "plan.json"
        if plan_path.exists():
            if read(plan_path) != plan:
                raise RuntimeError("The frozen prompt comparison has changed")
            return
        ids = set(plan["ids"])
        target = AREA / "runs.jsonl"
        present = list(io.read(target))
        if any(r["condition"] != "baseline" for r in present):
            raise RuntimeError("Unplanned calibration outputs already exist")
        for location in [PILOT, PILOT / "calibration/pilot_alfworld_m4_full"]:
            prior = read(location / "protocol_alfworld.json")
            if (any(prior[key] != manifest[key] for key in ("task", "task_config", "instance_hash", "decoding", "seed"))
                    or prior["smoke_limit"] is not None or prior["experiment"]["split"] != "dev"
                    or any(prior["prompts"][name] != manifest["prompts"][name] for name in ("agent_alfworld.txt", "reader_full.txt"))
                    or not any(c["name"] == "full" and c["bound"] == "full" and c["reader_prompt"] == "default"
                               and c["temperature"] == 0 and c["source"] == "S" for c in prior["experiment"]["conditions"])):
                raise RuntimeError(f"Prior Full conditions differ in {location}")
            old = list(io.read(location / "runs.jsonl"))
            for mid in plan["models"]:
                records = scored(old, mid, "full", ids)
                if records.keys() != ids:
                    continue
                if prior["models"][mid] != manifest["models"][mid]:
                    raise RuntimeError(f"Prior deployment differs for {mid}")
                saved = scored(present, mid, "baseline", ids)
                for iid, r in records.items():
                    origin = dict(file=str((location / "runs.jsonl").relative_to(ROOT)), hash=protocol.digest(r))
                    adopted = dict(r, exp=EXP, condition="baseline", meta=dict(r["meta"], baseline_origin=origin))
                    if iid in saved:
                        if saved[iid] != adopted:
                            raise RuntimeError(f"Conflicting baseline for {mid}/{iid}")
                        continue
                    io.append(target, adopted)
                    present.append(adopted)
        write_json(plan_path, plan)
        summarize()
        print(f"Pinned two common prompts, six readers and 60 dev instances; verified {len(present)} existing Full baselines.", flush=True)


def repeats(row):
    history = [(s["action"], s["observation"]) for s in row["transcript"][-5:]]
    return len(history) == 5 and len(set(history)) == 1


def measurement(rows, mid, plan):
    ids = set(plan["ids"])
    arms = {key: scored(rows, mid, key, ids) for key in ("baseline", "revised")}
    if any(records.keys() != ids for records in arms.values()):
        return None
    pairs = Counter(f"{int(arms['baseline'][i]['success'])}_to_{int(arms['revised'][i]['success'])}" for i in ids)
    report = {}
    for key, records in arms.items():
        wins = sum(int(r["success"]) for r in records.values())
        rate = wins / len(ids)
        report[key] = dict(successes=wins, rate=rate, within_range=plan["acceptance"][0] <= rate <= plan["acceptance"][1],
                           parse_failures=sum(r["meta"]["parse_failures"] for r in records.values()),
                           failed_with_repeated_final_action=sum(not r["success"] and repeats(r) for r in records.values()))
    return dict(reader=mid, n=len(ids), paired=dict(sorted(pairs.items())), **report)


def summarize():
    with (AREA / "measurement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(AREA / "plan.json")
        rows = list(io.read(AREA / "runs.jsonl"))
        results = {}
        for mid in plan["models"]:
            m = measurement(rows, mid, plan)
            if m is not None:
                write_json(AREA / "by_model" / (mid + ".json"), m)
                results[mid] = m
        counts = Counter((r["reader"], r["condition"]) for r in rows)
        write_json(AREA / "status.json", dict(checked_at=time.time(), completed=len(rows), expected=2*len(plan["ids"])*len(plan["models"]),
                   arms={mid: {arm: counts[mid, arm] for arm in ("baseline", "revised")} for mid in plan["models"]},
                   paired_models=list(results)))
        if len(results) == len(plan["models"]):
            total = protocol.validate_complete(EXP)
            write_json(AREA / "final.json", dict(models=results, total_runs=total, n=60, cap=30,
                       instance_hash=plan["instance_hash"], manifest_hash=plan["manifest_hash"], acceptance=plan["acceptance"],
                       all_revised_within_range=all(m["revised"]["within_range"] for m in results.values())))


def check(mid, workers):
    _, actual = setup()
    if read(AREA / "plan.json") != actual or mid not in actual["models"]:
        raise RuntimeError("Reader or plan differs from the frozen comparison")
    with (AREA / "by_model" / (mid + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for arm in ("baseline", "revised"):
            run.stage_read(EXP, None, "alfworld", workers, mid, arm)
            summarize()
        if not (AREA / "by_model" / (mid + ".json")).is_file():
            raise RuntimeError(f"Incomplete paired data for {mid}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--model", choices=config.model_group("matrix"))
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.model:
        check(args.model, args.workers)
    else:
        config.RESULTS = AREA.parent
        summarize()
