"""Generate idle_pool JSON queue specs for E7 (Tight & Loose 6x6 Matrices, T13-T15).

Defaults to --dry-run and C10 `--n-items 150` (deterministic prefix matching E15/E17; pass
`--n-items full` to run on full frozen test splits 300/400/300).

Stages:
  write : 18 writer specs (6 writers x 3 tasks; each runs tight & loose together)
  read  : 93 reader specs (72 agent task x reader x writer + 18 LME M4/M5/M6 x writer + 3 LME M1-M3)
  judge : 1 LME judge spec (e7_judge_lme)
  all   : print/inspect all 112 specs in dry-run mode (refused with --write to enforce stage gates)

Also pairs Medium reference runs/summaries from E4 via `scripts/run_e7_seed.py` without polluting
`results/E7/runs.jsonl`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config
from scripts.tier2_common import (
    DEFAULT_TIER2_N_ITEMS,
    OPS_DIR,
    QUEUE_DIR,
    add_dry_run_flags,
    assert_unique_caches,
    build_lme_judge_spec,
    build_matrix_read_specs,
    default_server_runtime,
    model_max_num_seqs,
    ordered_matrix,
    parse_n_items,
    pending_jobs,
    verify_e4_complete,
    verify_lme_run_keys,
    verify_release_gates,
    verify_summaries_present,
    write_specs,
)

E7_BUDGETS = ("tight", "loose")
E7_SUMMARY_CONDITIONS = ("default|-|S|words|t0.0",)


def build_e7_write_specs(
    *,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    priority: int = 70,
    tasks: tuple[str, ...] | list[str] | None = None,
) -> list[dict]:
    with default_server_runtime():
        roster = config.models()
    selected = tuple(config.TASKS if tasks is None else tasks)
    for t in selected:
        if t not in config.TASKS:
            raise ValueError(f"Unknown task {t!r}")
    task_order = sorted(selected, key=lambda t: (0 if t == "longmemeval" else 1, config.TASKS.index(t)))
    limit_args = ["--limit", str(n_items)] if n_items is not None else []
    specs: list[dict] = []
    for writer in ordered_matrix(roster):
        max_seqs = model_max_num_seqs(writer, roster)
        is_constrained = max_seqs < 8
        for task in task_order:
            name = f"e7_write_{task}_{writer}"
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
                "reuse_group": f"e7_write_{writer}",
                "cmd": [
                    "$PYTHON", "-u", "-m", "idiolects.run",
                    "--exp", "E7", "--stage", "write",
                    "--model", writer, "--task", task, "--condition", "default",
                    "--workers", str(max_seqs),
                    *limit_args,
                ],
                "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E7/{name}.sqlite"},
            })
    assert_unique_caches(specs)
    return specs


def build_e7_read_specs(
    *,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    priority: int = 74,
    tasks: tuple[str, ...] | list[str] | None = None,
) -> list[dict]:
    with default_server_runtime():
        return build_matrix_read_specs(
            exp="E7",
            conditions=("default",),
            tasks=tasks,
            n_items=n_items,
            pass_limit_flag=True,
            priority=priority,
            cache_subdir="E7",
            include_cond_in_name=False,
            reuse_prefix="e7_read",
        )


def build_e7_judge_specs(priority: int = 79) -> list[dict]:
    return [build_lme_judge_spec("E7", priority=priority, cache_subdir="E7")]


def enqueue_e7(
    *,
    stage: str = "write",
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    tasks: tuple[str, ...] | list[str] | None = None,
    write: bool = False,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_ops: bool = True,
) -> list[dict]:
    selected = tuple(config.TASKS if tasks is None else tasks)
    if stage == "write":
        specs = build_e7_write_specs(n_items=n_items, tasks=selected)
    elif stage == "read":
        specs = build_e7_read_specs(n_items=n_items, tasks=selected)
    elif stage == "judge":
        specs = build_e7_judge_specs()
    elif stage == "all":
        specs = (
            build_e7_write_specs(n_items=n_items, tasks=selected)
            + build_e7_read_specs(n_items=n_items, tasks=selected)
            + build_e7_judge_specs()
        )
    else:
        raise ValueError(f"Unknown E7 stage {stage!r}")

    assert_unique_caches(specs)
    if not write:
        return specs

    if stage == "all":
        raise RuntimeError("Refusing to --write stage='all' at once; enqueue write -> read -> judge sequentially")

    verify_release_gates()
    verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir, check_ops=check_ops)

    if stage == "read":
        if check_ops:
            write_names = [s["name"] for s in build_e7_write_specs(n_items=n_items, tasks=selected)]
            pend = pending_jobs(write_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue E7 read; {len(pend)} write jobs pending: {pend[:5]}")
        verify_summaries_present(
            exp="E7",
            summary_conditions=E7_SUMMARY_CONDITIONS,
            tasks=selected,
            budgets=E7_BUDGETS,
            n_items=n_items,
            results_dir=results_dir,
        )
    elif stage == "judge":
        if check_ops:
            lme_names = [s["name"] for s in build_e7_read_specs(n_items=n_items, tasks=("longmemeval",))]
            pend = pending_jobs(lme_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue e7_judge_lme; {len(pend)} LME read jobs pending: {pend[:5]}")
        verify_lme_run_keys(
            exp="E7",
            conditions=("default",),
            budgets=E7_BUDGETS,
            n_items=n_items,
            results_dir=results_dir,
        )

    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate idle_pool specs for E7 Tight & Loose budgets.")
    ap.add_argument("--stage", choices=["write", "read", "judge", "all"], default="write")
    ap.add_argument(
        "--n-items",
        default=str(DEFAULT_TIER2_N_ITEMS),
        help=f"Instances per task (default {DEFAULT_TIER2_N_ITEMS} per C10, or 'full' for full splits).",
    )
    ap.add_argument("--tasks", nargs="+", choices=list(config.TASKS), default=None)
    add_dry_run_flags(ap)
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    ap.add_argument("--ops-dir", type=Path, default=OPS_DIR)
    args = ap.parse_args()
    n_items = parse_n_items(args.n_items)
    specs = enqueue_e7(
        stage=args.stage,
        n_items=n_items,
        tasks=args.tasks,
        write=args.write,
        queue_dir=args.queue_dir,
        ops_dir=args.ops_dir,
    )
    print(json.dumps({
        "mode": "write" if args.write else "dry-run",
        "exp": "E7",
        "stage": args.stage,
        "n_items": n_items,
        "n_specs": len(specs),
        "names": [s["name"] for s in specs],
    }, indent=2))


if __name__ == "__main__":
    main()
