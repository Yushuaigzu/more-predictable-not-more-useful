"""Paired ALFWorld development check for E2 decision rule 2."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpu_monitor import write_json
from idiolects import config, run
from idiolects.protocol import digest
from idiolects.schemas import io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    pilot = ROOT / "results/E2"
    calibration = pilot / "calibration/alfworld_cap50"
    plan_path = pilot / "alfworld_cap50_plan.json"
    ids = {i.instance_id for i in run.instances("alfworld", "dev")}
    def full_scores(path):
        rows = [r for r in io.read(path) if r["task"] == "alfworld" and r["reader"] == "M3"
                and r["condition"] == "full" and r["writer"] is None and r["sample"] == 0]
        if len(rows) != len(ids) or {r["instance_id"] for r in rows} != ids:
            raise ValueError("Every frozen development instance must have one Full run")
        if any(r["success"] not in (0, 1) for r in rows):
            raise ValueError("ALFWorld success is a binary environment outcome")
        return {r["instance_id"]: r for r in rows}

    before = full_scores(pilot / "runs.jsonl")
    baseline_cap = config.task_cfg("alfworld")["reader_max_steps"]
    baseline_n = sum(int(r["success"]) for r in before.values())
    failures = [r for r in before.values() if not r["success"]]
    if args.prepare:
        if baseline_cap != 30 or len(ids) != 60 or baseline_n/len(ids) >= .20:
            raise ValueError("The recorded 30-step baseline must trigger the floor rule")
        plan = dict(task="alfworld",split="dev",reader="M3",condition="full",old_cap=baseline_cap,
                    candidate_cap=50,instances=len(ids),ids_sha256=digest(sorted(ids)),baseline_successes=baseline_n,
                    failures_at_step_cap=sum(len(r["transcript"]) == baseline_cap for r in failures),
                    parser_failures=sum(r["meta"]["parse_failures"] for r in before.values()),
                    acceptance=[.20,.90],instruction="Evaluate all 60 cases. Recalibrate the other readers before adopting a new common cap.")
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise RuntimeError("An existing calibration plan differs")
        write_json(plan_path, plan)
        print(json.dumps(plan), flush=True)
        return
    plan = json.loads(plan_path.read_text())
    if config.RESULTS.resolve() != calibration.resolve():
        raise ValueError("The cap experiment requires its separate results directory")
    if plan["ids_sha256"] != digest(sorted(ids)) or baseline_n != plan["baseline_successes"]:
        raise RuntimeError("Baseline changed after calibration was specified")
    config.task_cfg("alfworld")["reader_max_steps"] = plan["candidate_cap"]
    run.stage_read("E2", None, "alfworld", 4, "M3", "full")
    after = full_scores(calibration / "E2/runs.jsonl")
    successes = sum(int(r["success"]) for r in after.values())
    paired = Counter(f"{int(before[k]['success'])}_to_{int(after[k]['success'])}" for k in ids)
    rate = successes / len(ids)
    write_json(calibration / "measurement.json", dict(**plan,successes=successes,rate=rate,
               paired=dict(paired),within_range=plan["acceptance"][0] <= rate <= plan["acceptance"][1]))
    print(f"Full success with 50 steps: {successes}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main()
