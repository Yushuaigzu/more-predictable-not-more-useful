"""Generate idle_pool JSON queue specs for E4 (main 6x6 Medium matrix on frozen test splits).

Defaults to --dry-run. Refuses to --write into operations/idle_pool/queue/ unless:
1. The `prereg-v1` git tag exists,
2. All three frozen test splits exist with >= n_test instances (ALF 300, MSQ 400, LME 300),
3. Server operations/server-runtime.json (if present) matches configs/models.yaml (C15),
4. All 37 E3 jobs (36 bounds readers + e3_judge_lme) are done and results/E3/runs.jsonl exists,
5. Stage dependencies are satisfied (read requires writers done; judge requires LME readers done).

Every generated spec gets a unique per-job IDIOLECTS_CACHE path (Rule R1), uses
configs/models.yaml max_num_seqs / --workers (C15: M5=2, M6=4, M1-M4=8), and
shards long-running reads by (task, reader, writer) with per-model reuse_group.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, protocol
from idiolects.schemas import RUN_KEY, io
from scripts.enqueue_e3 import (
    OPS_DIR,
    QUEUE_DIR,
    build_e3_specs,
    model_max_num_seqs,
    verify_release_gates,
)
from scripts.gpu_monitor import write_json


def _ordered_matrix(roster: dict) -> list[str]:
    matrix = config.model_group("matrix")
    return sorted(
        matrix,
        key=lambda m: (0 if model_max_num_seqs(m, roster) < 8 else 1, model_max_num_seqs(m, roster), matrix.index(m)),
    )


def _assert_unique_caches(specs: list[dict]) -> None:
    seen: dict[str, str] = {}
    for s in specs:
        cache = (s.get("env") or {}).get("IDIOLECTS_CACHE")
        if not cache:
            raise ValueError(f"Missing IDIOLECTS_CACHE in spec {s['name']} (Rule R1)")
        if cache in seen:
            raise ValueError(f"Duplicate IDIOLECTS_CACHE {cache!r} between {seen[cache]} and {s['name']} (Rule R1)")
        seen[cache] = s["name"]


def build_e4_write_specs(priority: int = 30, tasks: tuple[str, ...] | list[str] | None = None) -> list[dict]:
    roster = config.models()
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    specs: list[dict] = []
    # Prioritize longmemeval writes first (2-chunk rolling summaries are the longest write stage)
    # and constrained models (M5, M6) before 8-seq models.
    task_order = sorted(selected_tasks, key=lambda t: (0 if t == "longmemeval" else 1, config.TASKS.index(t)))
    for writer in _ordered_matrix(roster):
        max_seqs = model_max_num_seqs(writer, roster)
        is_constrained = max_seqs < 8
        for task in task_order:
            name = f"e4_write_{task}_{writer}"
            specs.append({
                "name": name,
                "model": writer,
                "task": task,
                "priority": priority + (0 if is_constrained else 2) + (0 if task == "longmemeval" else 1),
                "dtype": "bfloat16",
                "max_num_seqs": max_seqs,
                "max_num_batched_tokens": 1024,
                "memory_utilization": 0.85,
                "min_gpu_mem_mb": 40000,
                "reuse_group": f"e4_write_{writer}",
                "cmd": [
                    "$PYTHON", "-u", "-m", "idiolects.run",
                    "--exp", "E4", "--stage", "write",
                    "--model", writer, "--task", task, "--condition", "default",
                    "--workers", str(max_seqs),
                ],
                "env": {
                    "IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E4/{name}.sqlite",
                },
            })
    _assert_unique_caches(specs)
    return specs


def build_e4_read_specs(priority: int = 35, tasks: tuple[str, ...] | list[str] | None = None) -> list[dict]:
    roster = config.models()
    writers = config.model_group("matrix")
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    task_order = sorted(selected_tasks, key=lambda t: (0 if t == "alfworld" else (1 if t == "musique" else 2)))
    specs: list[dict] = []
    for reader in _ordered_matrix(roster):
        max_seqs = model_max_num_seqs(reader, roster)
        is_constrained = max_seqs < 8
        workers = str(max_seqs)
        for task in task_order:
            # Shard all ALFWorld & MuSiQue reads by writer (short preempt-safe shards with warm reuse),
            # plus M5/M6 on LongMemEval; M1-M4 LME single-turn reads run whole-reader (invariant to C18c M4=4).
            shard_by_writer = (task != "longmemeval") or (reader in ("M5", "M6"))
            task_prio = priority + (0 if is_constrained else 2) + (0 if task == "alfworld" else 1)
            if shard_by_writer:
                for writer in writers:
                    name = f"e4_read_{task}_{reader}_w{writer}"
                    specs.append({
                        "name": name,
                        "model": reader,
                        "task": task,
                        "priority": task_prio,
                        "dtype": "bfloat16",
                        "max_num_seqs": max_seqs,
                        "max_num_batched_tokens": 1024,
                        "memory_utilization": 0.85,
                        "min_gpu_mem_mb": 40000,
                        "reuse_group": f"e4_read_{reader}",
                        "cmd": [
                            "$PYTHON", "-u", "-m", "idiolects.run",
                            "--exp", "E4", "--stage", "read",
                            "--model", reader, "--task", task, "--condition", "default",
                            "--writer", writer, "--workers", workers, "--defer-judge",
                        ],
                        "env": {
                            "IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E4/{name}.sqlite",
                        },
                    })
            else:
                name = f"e4_read_{task}_{reader}"
                specs.append({
                    "name": name,
                    "model": reader,
                    "task": task,
                    "priority": task_prio,
                    "dtype": "bfloat16",
                    "max_num_seqs": max_seqs,
                    "max_num_batched_tokens": 1024,
                    "memory_utilization": 0.85,
                    "min_gpu_mem_mb": 40000,
                    "reuse_group": f"e4_read_{reader}",
                    "cmd": [
                        "$PYTHON", "-u", "-m", "idiolects.run",
                        "--exp", "E4", "--stage", "read",
                        "--model", reader, "--task", task, "--condition", "default",
                        "--workers", workers, "--defer-judge",
                    ],
                    "env": {
                        "IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E4/{name}.sqlite",
                    },
                })
    _assert_unique_caches(specs)
    return specs


def build_e4_judge_specs(priority: int = 45) -> list[dict]:
    specs = [{
        "name": "e4_judge_lme",
        "model": "J",
        "task": "longmemeval",
        "priority": priority,
        "dtype": "bfloat16",
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "memory_utilization": 0.85,
        "min_gpu_mem_mb": 40000,
        "cmd": [
            "$PYTHON", "-u", "-m", "idiolects.run",
            "--exp", "E4", "--stage", "judge", "--workers", "8",
        ],
        "env": {
            "IDIOLECTS_CACHE": "{PROJECT}/cache/E4/e4_judge_lme.sqlite",
        },
    }]
    _assert_unique_caches(specs)
    return specs


def _pending_jobs(names: list[str], ops_dir: Path) -> list[str]:
    pending = []
    for name in names:
        st_path = ops_dir / name / "status.json"
        state = json.loads(st_path.read_text()).get("state") if st_path.is_file() else None
        if state != "done":
            pending.append(name)
    return pending


def verify_e3_complete(ops_dir: Path = OPS_DIR, results_dir: Path | None = None) -> None:
    e3_names = [s["name"] for s in build_e3_specs(include_judge=True)]
    pending = _pending_jobs(e3_names, ops_dir)
    if pending:
        raise RuntimeError(
            f"Refusing to enqueue E4 before all {len(e3_names)} E3 jobs finish; "
            f"{len(pending)} pending (first 5: {pending[:5]})"
        )
    res_root = config.RESULTS if results_dir is None else results_dir
    prev_results = config.RESULTS
    try:
        config.RESULTS = res_root
        protocol.validate_complete("E3")
    finally:
        config.RESULTS = prev_results
    gate_path = res_root / "E3/bounds_gate.json"
    if not gate_path.is_file():
        raise RuntimeError(f"Refusing to enqueue E4: missing E3 bounds gate file {gate_path} (run E3 scoring first)")
    gate = json.loads(gate_path.read_text())
    if gate.get("all_full_gt_none") is not True or int(gate.get("n_failures", 1)) != 0:
        raise RuntimeError(
            f"Refusing to enqueue E4: E3 Full > None gate did not pass ({gate.get('n_failures')} failures): {gate_path}"
        )


def verify_e4_writers_done(tasks: tuple[str, ...] | list[str], ops_dir: Path = OPS_DIR) -> None:
    write_names = [s["name"] for s in build_e4_write_specs(tasks=tasks)]
    pending = _pending_jobs(write_names, ops_dir)
    if pending:
        raise RuntimeError(
            f"Refusing to enqueue E4 read wave before writers finish for {list(tasks)}; "
            f"{len(pending)} pending: {pending[:6]}"
        )


def verify_e4_lme_readers_done(ops_dir: Path = OPS_DIR, results_dir: Path | None = None) -> None:
    lme_names = [s["name"] for s in build_e4_read_specs(tasks=("longmemeval",))]
    pending = _pending_jobs(lme_names, ops_dir)
    if pending:
        raise RuntimeError(
            f"Refusing to enqueue e4_judge_lme before all {len(lme_names)} LME E4 reader jobs finish; "
            f"{len(pending)} pending: {pending[:6]}"
        )
    res_root = config.RESULTS if results_dir is None else results_dir
    runs_path = res_root / "E4/runs.jsonl"
    if not runs_path.is_file():
        raise RuntimeError(f"Refusing to enqueue e4_judge_lme: missing E4 runs output at {runs_path}")
    lme_inst_path = config.instances_path("longmemeval", "test")
    if not lme_inst_path.is_file():
        raise RuntimeError(f"Refusing to enqueue e4_judge_lme: missing LME test split at {lme_inst_path}")
    inst_ids = {r["instance_id"] for r in io.read(lme_inst_path)}
    matrix = config.model_group("matrix")
    expected = {("default", "longmemeval", iid, w, r, "medium", 0) for iid in inst_ids for w in matrix for r in matrix}
    actual = {
        tuple(row[k] for k in RUN_KEY)
        for row in io.read(runs_path)
        if row.get("task") == "longmemeval"
        and row.get("condition") == "default"
        and protocol.matches_versions(row)
    }
    missing = expected - actual
    if missing:
        raise RuntimeError(
            f"Refusing to enqueue e4_judge_lme: {len(missing)}/{len(expected)} expected E4 LME run keys missing in {runs_path}"
        )


def enqueue_e4(
    stage: str = "write",
    write: bool = False,
    priority: int | None = None,
    tasks: tuple[str, ...] | list[str] | None = None,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_gates: bool = True,
) -> list[dict]:
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    for t in selected_tasks:
        if t not in config.TASKS:
            raise ValueError(f"Unknown task {t!r}; expected subset of {config.TASKS}")
    if stage == "write":
        specs = build_e4_write_specs(priority=30 if priority is None else priority, tasks=selected_tasks)
    elif stage == "read":
        specs = build_e4_read_specs(priority=35 if priority is None else priority, tasks=selected_tasks)
    elif stage == "judge":
        specs = build_e4_judge_specs(priority=45 if priority is None else priority)
    else:
        raise ValueError(f"Unsupported E4 stage {stage!r}; choose from write, read, judge")

    if not write:
        return specs
    if check_gates:
        verify_release_gates()
        verify_e3_complete(ops_dir=ops_dir, results_dir=results_dir)
        if stage == "read":
            verify_e4_writers_done(selected_tasks, ops_dir=ops_dir)
        elif stage == "judge":
            verify_e4_lme_readers_done(ops_dir=ops_dir, results_dir=results_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        write_json(queue_dir / f"{spec['name']}.json", spec)
    return specs


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare or enqueue E4 main matrix queue specs for idle_pool.")
    ap.add_argument("--stage", choices=["write", "read", "judge"], default="write")
    ap.add_argument("--tasks", default="", help="Optional comma-separated task subset (default: all 3 tasks)")
    ap.add_argument("--dry-run", action="store_true", help="Print specs without writing (default behavior)")
    ap.add_argument("--write", action="store_true", help="Write specs to operations/idle_pool/queue/ (requires prereg-v1 + E3 complete)")
    ap.add_argument("--priority", type=int, default=None)
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    args = ap.parse_args()
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip()) or None
    do_write = bool(args.write and not args.dry_run)
    specs = enqueue_e4(
        stage=args.stage,
        write=do_write,
        priority=args.priority,
        tasks=tasks,
        queue_dir=args.queue_dir,
    )
    if do_write:
        print(f"Enqueued {len(specs)} E4 ({args.stage}) jobs into {args.queue_dir}")
    else:
        print(json.dumps({
            "dry_run": True,
            "stage": args.stage,
            "count": len(specs),
            "names": [s["name"] for s in specs],
            "sample": specs[0],
        }, indent=2))


if __name__ == "__main__":
    main()
