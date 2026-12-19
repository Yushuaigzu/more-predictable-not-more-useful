"""Generate idle_pool JSON queue specs for E15 (Model-Version Drift 4x4, n=150, T26).

Stages:
  det   : 2 pre-flight 200-pair E0 determinism checks for X2 and X3
  write : 6 writer jobs for X2 & X3 (M1 & M3 seeded from E4 via run_e15_prep.py)
  read  : 28 reader jobs (24 agent task x reader x writer skipping seeded M1/M3 x M1/M3 + 4 LME whole-reader)
  judge : 1 LME judge job (e15_judge_lme)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, protocol, run
from idiolects.schemas import RUN_KEY, SUMMARY_KEY, io
from scripts.run_e15_prep import E15_NEW_MODELS, E15_REUSED_MODELS, seed_e15_from_e4
from scripts.tier1_common import (
    OPS_DIR,
    QUEUE_DIR,
    assert_unique_caches,
    model_max_num_seqs,
    pending_jobs,
    verify_e4_complete,
    verify_release_gates,
    write_specs,
)

E15_MODELS = ("X2", "M1", "X3", "M3")


def build_e15_det_specs(priority: int = 59) -> list[dict]:
    roster = config.models()
    specs = []
    for model in E15_NEW_MODELS:
        max_seqs = model_max_num_seqs(model, roster)
        name = f"e15_det_{model}"
        specs.append({
            "name": name,
            "model": model,
            "task": "all",
            "priority": priority,
            "dtype": "bfloat16",
            "max_num_seqs": max_seqs,
            "max_num_batched_tokens": 1024,
            "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000,
            "reuse_group": f"e15_{model}",
            "cmd": ["$PYTHON", "-u", "scripts/run_e15_prep.py", "--stage", "det", "--model", model, "--workers", str(max_seqs)],
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E15/{name}.sqlite"},
            "done_file": f"results/E0/model_{model}_det.json",
            "done_key": "passed",
        })
    assert_unique_caches(specs)
    return specs


def build_e15_write_specs(priority: int = 60, tasks: tuple[str, ...] | list[str] | None = None) -> list[dict]:
    roster = config.models()
    selected = tuple(config.TASKS if tasks is None else tasks)
    specs = []
    for writer in E15_NEW_MODELS:
        max_seqs = model_max_num_seqs(writer, roster)
        for task in selected:
            if task not in config.TASKS:
                raise ValueError(f"Unknown task {task!r}")
            name = f"e15_write_{task}_{writer}"
            specs.append({
                "name": name,
                "model": writer,
                "task": task,
                "priority": priority + (0 if task == "longmemeval" else 1),
                "dtype": "bfloat16",
                "max_num_seqs": max_seqs,
                "max_num_batched_tokens": 1024,
                "memory_utilization": 0.85,
                "min_gpu_mem_mb": 40000,
                "reuse_group": f"e15_{writer}",
                "cmd": [
                    "$PYTHON", "-u", "-m", "idiolects.run",
                    "--exp", "E15", "--stage", "write",
                    "--model", writer, "--task", task, "--condition", "default",
                    "--workers", str(max_seqs),
                ],
                "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E15/{name}.sqlite"},
            })
    assert_unique_caches(specs)
    return specs


def build_e15_read_specs(priority: int = 62, tasks: tuple[str, ...] | list[str] | None = None) -> list[dict]:
    roster = config.models()
    selected = tuple(config.TASKS if tasks is None else tasks)
    reused = set(E15_REUSED_MODELS)
    specs = []
    for reader in E15_MODELS:
        max_seqs = model_max_num_seqs(reader, roster)
        for task in selected:
            if task not in config.TASKS:
                raise ValueError(f"Unknown task {task!r}")
            if task == "longmemeval":
                name = f"e15_read_{task}_{reader}"
                specs.append({
                    "name": name,
                    "model": reader,
                    "task": task,
                    "priority": priority + 1,
                    "dtype": "bfloat16",
                    "max_num_seqs": max_seqs,
                    "max_num_batched_tokens": 1024,
                    "memory_utilization": 0.85,
                    "min_gpu_mem_mb": 40000,
                    "reuse_group": f"e15_read_{reader}",
                    "cmd": [
                        "$PYTHON", "-u", "-m", "idiolects.run",
                        "--exp", "E15", "--stage", "read",
                        "--model", reader, "--task", task, "--condition", "default",
                        "--workers", str(max_seqs), "--defer-judge",
                    ],
                    "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E15/{name}.sqlite"},
                })
            else:
                for writer in E15_MODELS:
                    if writer in reused and reader in reused:
                        continue  # Already seeded from E4!
                    name = f"e15_read_{task}_{reader}_w{writer}"
                    specs.append({
                        "name": name,
                        "model": reader,
                        "task": task,
                        "priority": priority,
                        "dtype": "bfloat16",
                        "max_num_seqs": max_seqs,
                        "max_num_batched_tokens": 1024,
                        "memory_utilization": 0.85,
                        "min_gpu_mem_mb": 40000,
                        "reuse_group": f"e15_read_{reader}",
                        "cmd": [
                            "$PYTHON", "-u", "-m", "idiolects.run",
                            "--exp", "E15", "--stage", "read",
                            "--model", reader, "--task", task, "--condition", "default",
                            "--writer", writer, "--workers", str(max_seqs), "--defer-judge",
                        ],
                        "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E15/{name}.sqlite"},
                    })
    assert_unique_caches(specs)
    return specs


def build_e15_judge_specs(priority: int = 64) -> list[dict]:
    name = "e15_judge_lme"
    specs = [{
        "name": name,
        "model": "J",
        "task": "longmemeval",
        "priority": priority,
        "dtype": "bfloat16",
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "memory_utilization": 0.85,
        "min_gpu_mem_mb": 40000,
        "cmd": ["$PYTHON", "-u", "-m", "idiolects.run", "--exp", "E15", "--stage", "judge", "--workers", "8"],
        "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E15/{name}.sqlite"},
    }]
    assert_unique_caches(specs)
    return specs


def verify_e15_det_passed(results_dir: Path | None = None) -> None:
    res = config.RESULTS if results_dir is None else results_dir
    roster = config.models()
    for m in E15_NEW_MODELS:
        p = res / "E0" / f"model_{m}_det.json"
        if not p.is_file():
            raise RuntimeError(f"Missing E15 determinism check {p}; run --stage det first")
        d = json.loads(p.read_text())
        if d.get("model") != m or d.get("revision") != roster[m]["revision"]:
            raise RuntimeError(
                f"E15 determinism metadata mismatch for {m}: got {(d.get('model'), d.get('revision'))}, "
                f"expected {(m, roster[m]['revision'])}"
            )
        det = float(d.get("determinism", 0.0))
        if int(d.get("n_pairs", 0)) != 200 or not (math.isfinite(det) and det >= 0.98) or d.get("passed") is not True:
            raise RuntimeError(
                f"E15 determinism check failed for {m}: n_pairs={d.get('n_pairs')}, "
                f"determinism={d.get('determinism')}, passed={d.get('passed')}"
            )


def verify_e15_seeded(tasks: tuple[str, ...], results_dir: Path | None = None) -> None:
    res = config.RESULTS if results_dir is None else results_dir
    summ_path = res / "E15" / "summaries.jsonl"
    runs_path = res / "E15" / "runs.jsonl"
    if not summ_path.is_file() or not runs_path.is_file():
        raise RuntimeError("Missing E15 seeded summaries/runs; run scripts/run_e15_prep.py --stage seed first")
    cfg = run.exp_cfg("E15")
    n_per_task = int(cfg["n_per_task"])
    expected_s = set()
    expected_r = set()
    for t in tasks:
        inst_ids = [x.instance_id for x in run.instances(t, cfg["split"], "S", n_per_task)]
        for iid in inst_ids:
            for w in E15_REUSED_MODELS:
                expected_s.add(("default|-|S|words|t0.0", t, iid, w, "medium", 0))
                for r in E15_REUSED_MODELS:
                    expected_r.add(("default", t, iid, w, r, "medium", 0))
    actual_s = {tuple(r[k] for k in SUMMARY_KEY) for r in io.read(summ_path) if protocol.matches_versions(r)}
    actual_r = {
        tuple(r[k] for k in RUN_KEY)
        for r in io.read(runs_path)
        if r.get("success") is not None and protocol.matches_versions(r)
    }
    miss_s = expected_s - actual_s
    miss_r = expected_r - actual_r
    if miss_s or miss_r:
        raise RuntimeError(
            f"Refusing to enqueue E15 read without complete M1/M3 E4 seed: "
            f"missing {len(miss_s)} summaries and {len(miss_r)} runs"
        )


def verify_e15_lme_reads_done(ops_dir: Path = OPS_DIR, results_dir: Path | None = None) -> None:
    lme_names = [s["name"] for s in build_e15_read_specs(tasks=("longmemeval",))]
    pend = pending_jobs(lme_names, ops_dir)
    if pend:
        raise RuntimeError(f"Refusing to enqueue e15_judge_lme; {len(pend)} LME read jobs pending: {pend}")
    res = config.RESULTS if results_dir is None else results_dir
    runs_path = res / "E15" / "runs.jsonl"
    if not runs_path.is_file():
        raise RuntimeError(f"Missing E15 runs file {runs_path}")
    cfg = run.exp_cfg("E15")
    inst_ids = [x.instance_id for x in run.instances("longmemeval", cfg["split"], "S", int(cfg["n_per_task"]))]
    expected = {("default", "longmemeval", iid, w, r, "medium", 0) for iid in inst_ids for w in E15_MODELS for r in E15_MODELS}
    actual = {
        tuple(r[k] for k in RUN_KEY)
        for r in io.read(runs_path)
        if r.get("task") == "longmemeval" and r.get("condition") == "default" and protocol.matches_versions(r)
    }
    missing = expected - actual
    if missing:
        raise RuntimeError(f"Refusing to enqueue e15_judge_lme: {len(missing)}/{len(expected)} LME run keys missing")


def enqueue_e15(
    *,
    stage: str = "write",
    write: bool = False,
    auto_seed: bool = True,
    tasks: tuple[str, ...] | list[str] | None = None,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_gates: bool = True,
) -> list[dict]:
    selected = tuple(config.TASKS if tasks is None else tasks)
    if stage == "det":
        specs = build_e15_det_specs()
    elif stage == "write":
        specs = build_e15_write_specs(tasks=selected)
    elif stage == "read":
        specs = build_e15_read_specs(tasks=selected)
    elif stage == "judge":
        specs = build_e15_judge_specs()
    else:
        raise ValueError(f"Unsupported E15 stage {stage!r}; choose from det, write, read, judge")

    if not write:
        return specs
    if check_gates:
        verify_release_gates()
        if stage != "det":
            verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir)
            verify_e15_det_passed(results_dir=results_dir)
        if stage == "read":
            w_names = [s["name"] for s in build_e15_write_specs(tasks=selected)]
            pend = pending_jobs(w_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue E15 read before writers finish; {len(pend)} pending: {pend}")
            verify_e15_seeded(selected, results_dir=results_dir)
        elif stage == "judge":
            verify_e15_lme_reads_done(ops_dir=ops_dir, results_dir=results_dir)
    if stage == "write" and auto_seed:
        prev = config.RESULTS
        try:
            if results_dir is not None:
                config.RESULTS = results_dir
            seed_e15_from_e4()
        finally:
            config.RESULTS = prev
    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare or enqueue Tier-1 E15 drift queue specs.")
    ap.add_argument("--stage", choices=["det", "write", "read", "judge"], default="write")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--no-auto-seed", action="store_true")
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    args = ap.parse_args()
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip()) or None
    do_write = bool(args.write and not args.dry_run)
    specs = enqueue_e15(
        stage=args.stage,
        write=do_write,
        auto_seed=not args.no_auto_seed,
        tasks=tasks,
        queue_dir=args.queue_dir,
    )
    if do_write:
        print(f"Enqueued {len(specs)} E15 ({args.stage}) jobs into {args.queue_dir}")
    else:
        print(json.dumps({"dry_run": True, "stage": args.stage, "count": len(specs), "names": [s["name"] for s in specs], "sample": specs[0]}, indent=2))


if __name__ == "__main__":
    main()
