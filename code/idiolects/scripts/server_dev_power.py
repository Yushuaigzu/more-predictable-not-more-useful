"""Estimate power at the planned sizes and the verified MuSiQue capacity after the E2 pilot."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from idiolects import config, protocol
from scripts.gpu_monitor import write_json

OPS = config.RESULTS / "operations"
AREA = config.RESULTS / "E2/calibration/power_feasibility"


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def musique_available_capacity() -> int:
    train_summary = read(config.RESULTS / "E1/musique_source_train/summary.json", {})
    if isinstance(train_summary, dict) and train_summary.get("combined_test_reserve") is not None:
        return int(train_summary["combined_test_reserve"])
    source = read(config.RESULTS / "E1/musique_source_v2/final.json")
    return int(source["unique_questions"]) - int(source["dev_frozen"])


def build_plan(csv_input: Path) -> dict:
    available = musique_available_capacity()
    sizes = dict(longmemeval=[282, 376, 414], musique=sorted({available, 300, 400, 500}), alfworld=[300, 400, 500])
    power_r = ROOT / "analysis/power.R"
    return dict(
        input_sha256=hashlib.sha256(csv_input.read_bytes()).hexdigest(),
        power_r_sha256=hashlib.sha256(power_r.read_bytes()).hexdigest() if power_r.is_file() else "",
        sizes=sizes,
        musique_capacity=available,
        simulations=500,
        effect_pp=3,
        split="dev",
        interpretation="E2 pilot prompt and budgets. Simulation scenarios do not allocate test instances or freeze n.",
    )


def plan_digest(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode("utf-8")).hexdigest()


def parse_power_rows(rows: list[dict], task: str, candidates: list[int]) -> dict:
    if [int(r["n"]) for r in rows] != candidates:
        raise ValueError(f"Unexpected power sample sizes for {task}")
    estimates: dict[str, float | None] = {}
    has_na = False
    for r in rows:
        if r["task"] != task or int(r["nsim"]) != 500:
            raise ValueError(f"Unexpected power row metadata for {task}: {r}")
        raw_val = str(r.get("power", "")).strip()
        if raw_val.upper() in ("NA", "NAN", ""):
            estimates[str(r["n"])] = None
            has_na = True
        else:
            val = float(raw_val)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"Out-of-range power estimate for {task}: {val}")
            estimates[str(r["n"])] = val
    return dict(state="needs_review" if has_na else "done", estimates=estimates)


def main():
    AREA.mkdir(parents=True, exist_ok=True)
    with (OPS / "dev_power.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while not read(OPS / "continuous_reported.json", {}).get("scored"):
            write_json(AREA / "status.json", dict(phase="waiting_for_scored_E2", host=socket.gethostname(), checked_at=time.time()))
            time.sleep(45)
        protocol.validate_complete("E2")
        csv_input = config.RESULTS / "E2/glmm_input.csv"
        plan = build_plan(csv_input)
        plan_sha = plan_digest(plan)
        existing_final = read(AREA / "final.json")
        if (existing_final
                and all(existing_final.get(k) == v for k, v in plan.items())
                and existing_final.get("phase") == "done"):
            return
        if (AREA / "plan.json").is_file() and read(AREA / "plan.json") != plan:
            raise RuntimeError("Scored pilot inputs changed; archive or separate existing power_feasibility estimates before rerunning")
        write_json(AREA / "plan.json", plan)
        sizes = plan["sizes"]
        available = plan["musique_capacity"]
        rscript = ROOT.parent / "environments/r/bin/Rscript"
        cores = min(4, len(os.sched_getaffinity(0)))
        results = {}
        for task, candidates in sizes.items():
            out = AREA / (task + ".csv")
            report = AREA / (task + ".json")
            previous = read(report)
            if (previous and previous.get("plan_sha256") == plan_sha
                    and (previous["state"] == "needs_review" or (out.is_file() and previous["state"] == "done"))):
                results[task] = previous
                continue
            write_json(AREA / "status.json", dict(phase="simulating", task=task, checked_at=time.time(), host=socket.gethostname()))
            tmp = out.with_suffix(".partial.csv")
            args = [str(rscript),"analysis/power.R","500",str(cores),"--diagnostic",task,
                    ",".join(map(str,candidates)),str(tmp)]
            with (AREA / (task + ".log")).open("a") as log:
                finished = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            if finished.returncode:
                item = dict(state="needs_review", plan_sha256=plan_sha, exit_code=finished.returncode, log=task+".log")
            else:
                with tmp.open() as stream:
                    rows = list(csv.DictReader(stream))
                item = dict(parse_power_rows(rows, task, candidates), plan_sha256=plan_sha)
                tmp.replace(out)
            results[task] = item
            write_json(report, item)
        phase = "done" if all(x["state"]=="done" for x in results.values()) else "needs_review"
        note = (f"Pilot power scenarios assessed using the scored E2 matrix. MuSiQue has {available} available test questions. "
                f"See E2/calibration/power_feasibility; review feasible sizes before selecting n. Scenario states: "
                + ", ".join(f"{k} {v['state']}" for k,v in results.items()))
        subprocess.run([sys.executable,"scripts/update_tracker.py","--step","E2:4","--status","In progress","--note",note],
                       cwd=ROOT, check=True)
        write_json(AREA / "final.json", dict(phase=phase, **plan, results=results))
        write_json(AREA / "status.json", dict(phase=phase, checked_at=time.time(), host=socket.gethostname()))


if __name__ == "__main__":
    main()
