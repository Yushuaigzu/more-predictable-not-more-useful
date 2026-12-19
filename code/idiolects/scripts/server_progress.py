"""Reconcile the approved development runs and publish their results on the shared server."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from idiolects import config, protocol
from idiolects.schemas import io, RUN_KEY, SUMMARY_KEY
from scripts.gpu_monitor import write_json
from scripts.check_alfworld_prompt import AREA, EXP

OPS = config.RESULTS / "operations"
POOL = ROOT.parent / "operations/idle_pool"
STATUS = OPS / "continuous_progress.json"
STATE = OPS / "continuous_reported.json"


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def tally(path, key, fields, cache):
    stat = path.stat() if path.exists() else None
    signature = (stat.st_mtime_ns, stat.st_size) if stat else None
    if path in cache and cache[path][0] == signature:
        return cache[path][1]
    counts, seen, unscored = Counter(), set(), 0
    for row in io.read(path):
        identity = tuple(row[k] for k in key)
        if identity in seen:
            raise ValueError(f"Duplicate result in {path}: {identity}")
        seen.add(identity)
        counts["/".join(str(row[k]) for k in fields)] += 1
        unscored += key == RUN_KEY and row["success"] is None
    result = dict(total=len(seen), counts=dict(sorted(counts.items())), unscored=unscored)
    cache[path] = (signature, result)
    return result


def command(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def tracker(step, status, note, cells=False):
    args = ["scripts/update_tracker.py", "--step", step, "--status", status, "--note", note]
    if cells:
        args.append("--import-cells")
    command(*args)


def reconcile(cache):
    prior = read(STATE, {})
    source = read(config.RESULTS / "E1/musique_source_v2/final.json", {})
    plan = read(AREA / "plan.json")
    counts = tally(AREA / "runs.jsonl", RUN_KEY, ("reader", "condition"), cache)
    per_model = {mid: {arm: counts["counts"].get(mid + "/" + arm, 0) for arm in plan["prompts"]} for mid in plan["models"]}
    n = len(plan["ids"])
    paired = [mid for mid, arms in per_model.items() if all(v == n for v in arms.values())]
    published = sorted(p.stem for p in (AREA / "by_model").glob("*.json"))
    final = read(AREA / "final.json")
    if sorted(paired) != published or (len(paired) == len(plan["models"]) and final is None):
        command("scripts/check_alfworld_prompt.py", "--summarize")
        final = read(AREA / "final.json")
    comparison = dict(completed=counts["total"], expected=n*len(plan["models"])*len(plan["prompts"]),
                      paired_models=paired, arms=per_model, final=final)
    official = config.RESULTS / "E2"
    summaries = tally(official / "summaries.jsonl", SUMMARY_KEY, ("task","writer"), cache)
    runs = tally(official / "runs.jsonl", RUN_KEY, ("task","condition"), cache)
    complete_writers = sorted(k for k,v in summaries["counts"].items() if v == 180)
    queue = read(OPS / "pilot_queue.json", {})
    workers = [read(p) for p in POOL.glob("worker-*.json")]
    status_rows = {p.parent.name:read(p) for p in POOL.glob("*/status.json")}
    active = {k: dict(host=d.get("host"), model=d.get("model"), gpu=d.get("gpu"))
              for k,d in status_rows.items() if d.get("state") == "running"}
    errors = {k:dict(state=d["state"], error=d.get("error") or d.get("agreement")) for k,d in status_rows.items()
              if d.get("state") in ("gate_failed","needs_review")}
    now = time.time()
    snap = dict(checked_at=now, host=socket.gethostname(), pid=os.getpid(), polling_seconds=30,
                workers=len(workers), recent_workers=sum(now-w["checked_at"] < 90 for w in workers),
                active_jobs=active, central_active=queue.get("active", []), unresolved_jobs=errors,
                central_blocked=queue.get("blocked", {}), eligible_dev_tasks=queue.get("ready_tasks", []),
                musique=source, alfworld_reader_comparison=comparison, e2_summaries=summaries, e2_runs=runs,
                pilot_power=read(official / "calibration/power_feasibility/status.json", {}))
    write_json(STATUS, snap)
    if paired != prior.get("paired"):
        rates = []
        for mid in paired:
            outcome = read(AREA / "by_model" / (mid + ".json"))
            rates.append(f"{mid} {outcome['baseline']['successes']}/{n} -> {outcome['revised']['successes']}/{n}")
        note = (f"Six fixed ALFWorld readers, original and revised Full prompts on the same {n} dev cases at 30 steps. "
                f"{len(paired)}/{len(plan['models'])} paired comparisons complete. "+"; ".join(rates))
        if final:
            note += f". All revised rates in the 20%-90% range: {final['all_revised_within_range']}."
        tracker("E2:5", "In progress", note + " Budgets and the overall pilot gate require the complete matrix.")
        prior["paired"] = paired
    if complete_writers != prior.get("writers"):
        models = config.model_group("pilot")
        expected = {f"{task}/{m}" for task in config.TASKS for m in models}
        finished = set(complete_writers) == expected
        if finished:
            from scripts.idle_pool import Job, completed
            finished = all(completed(Job("write", m, task)) for task in config.TASKS for m in models)
        tracker("E2:1", "Done" if finished else "In progress",
                f"{summaries['total']} distinct summary records, {len(complete_writers)}/{len(expected)} complete task/writer shards. "
                + ", ".join(complete_writers))
        prior["writers"] = complete_writers
    if not prior.get("scored") and (queue.get("needs_calibration") or read(POOL / "E2_judge/status.json", {}).get("state") == "done"):
        protocol.validate_complete("E2")
        glmm = official / "glmm_input.csv"
        if not glmm.exists() or glmm.stat().st_mtime_ns < (official / "runs.jsonl").stat().st_mtime_ns:
            command("-m","idiolects.run","--exp","E2","--stage","score")
        command("-m","idiolects.make_tables")
        tracker("E2:2","Done",f"Verified {runs['total']} distinct E2 reader records under all three frozen dev protocols.")
        tracker("E2:3","Done","E2 completeness and judge identities verified. Development matrices and GLMM input have been generated.",True)
        prior["scored"] = True
    write_json(STATE, prior)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    OPS.mkdir(exist_ok=True, parents=True)
    with (OPS / "continuous_progress.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = {}
        while True:
            try:
                reconcile(cache)
            except Exception as error:
                previous = read(STATUS, {})
                write_json(STATUS, dict(previous, checked_at=time.time(), host=socket.gethostname(), pid=os.getpid(),
                                        report_error=repr(error)))
                traceback.print_exc()
                if args.once:
                    raise
            if args.once:
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
