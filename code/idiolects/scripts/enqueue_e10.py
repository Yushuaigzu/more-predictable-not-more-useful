"""Generate idle_pool JSON queue specs for E10 (Neutral Paraphrasing P1/P2, T19 + T20/T21 para rows).

Defaults to --dry-run and C10 `--n-items 150` (deterministic prefix matching E7/E14/E15/E17; pass
`--n-items full` for full splits). Supports `--conditions para_P1` (P1-only fast path that also
unlocks E14 T25) or `--conditions para_P1 para_P2` (full E10, default).

Stages:
  det   : up to 2 pre-flight E0 200-pair determinism specs (`e10_det_{P}_seq{N}`, no stale done_file)
  write : up to 6 standalone single-model paraphrase specs (`run_e10_paraphrase.py`, reading E4)
  kfr   : 18 post-paraphrase E9 content-judge specs (`e10_kfr_{task}_{writer}`) for prereg <= 3 pp KFR gate
  read  : 93 reader specs per condition (72 agent task x reader x writer + 21 LME)
  judge : 1 per-condition LME judge spec (`e10_judge_lme_para_P1`, `e10_judge_lme_para_P2`) so split
          P1-first / P2-later submissions never collide in idle_pool
  all   : inspect all specs in dry-run mode (refused with --write to enforce stage gates)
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
    parse_n_items,
    pending_jobs,
    verify_e4_complete,
    verify_lme_run_keys,
    verify_model_det_passed,
    verify_release_gates,
    verify_summaries_present,
    write_specs,
)

E10_CONDITIONS = ("para_P1", "para_P2")
E10_COND_TO_MODEL = {"para_P1": "P1", "para_P2": "P2"}
E10_COND_TO_SCOND = {
    "para_P1": "default|P1|S|words|t0.0",
    "para_P2": "default|P2|S|words|t0.0",
}


def _normalize_conditions(conditions: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    selected = tuple(E10_CONDITIONS if conditions is None else conditions)
    if not selected:
        raise ValueError("At least one E10 condition (para_P1, para_P2) must be selected")
    for c in selected:
        if c not in E10_COND_TO_MODEL:
            raise ValueError(f"Unknown E10 condition {c!r}; expected subset of {E10_CONDITIONS}")
    return selected


def _paraphraser_max_seqs(model: str, roster: dict, overrides: dict[str, int] | None) -> int:
    if overrides and overrides.get(model) is not None:
        v = int(overrides[model])
        if v <= 0:
            raise ValueError(f"Invalid max_num_seqs override for {model}: {v}")
        return v
    return model_max_num_seqs(model, roster)


def build_e10_det_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    priority: int = 68,
    max_num_seqs_overrides: dict[str, int] | None = None,
) -> list[dict]:
    selected = _normalize_conditions(conditions)
    with default_server_runtime():
        roster = config.models()
    specs: list[dict] = []
    for cond in selected:
        model = E10_COND_TO_MODEL[cond]
        max_seqs = _paraphraser_max_seqs(model, roster, max_num_seqs_overrides)
        # Include seq cap in job name & omit done_file so replacement det runs at a tighter
        # max_num_seqs or updated execution_id are never masked by an older passed=True JSON.
        name = f"e10_det_{model}_seq{max_seqs}"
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
            "reuse_group": f"e10_{model}_seq{max_seqs}",
            "cmd": [
                "$PYTHON", "-u", "scripts/run_e10_paraphrase.py",
                "--stage", "det", "--model", model,
                "--workers", str(max_seqs), "--max-num-seqs", str(max_seqs),
            ],
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E10/{name}.sqlite"},
        })
    assert_unique_caches(specs)
    return specs


def build_e10_write_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    tasks: tuple[str, ...] | list[str] | None = None,
    priority: int = 70,
    max_num_seqs_overrides: dict[str, int] | None = None,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    for t in selected_tasks:
        if t not in config.TASKS:
            raise ValueError(f"Unknown task {t!r}")
    with default_server_runtime():
        roster = config.models()
    n_arg = "full" if n_items is None else str(n_items)
    specs: list[dict] = []
    for cond_idx, cond in enumerate(selected_conds):
        model = E10_COND_TO_MODEL[cond]
        max_seqs = _paraphraser_max_seqs(model, roster, max_num_seqs_overrides)
        for task in selected_tasks:
            name = f"e10_write_{task}_{model}"
            specs.append({
                "name": name,
                "model": model,
                "task": task,
                "priority": priority + cond_idx + (0 if task == "longmemeval" else 1),
                "dtype": "bfloat16",
                "max_num_seqs": max_seqs,
                "max_num_batched_tokens": 1024,
                "memory_utilization": 0.85,
                "min_gpu_mem_mb": 40000,
                "reuse_group": f"e10_{model}_seq{max_seqs}",
                "cmd": [
                    "$PYTHON", "-u", "scripts/run_e10_paraphrase.py",
                    "--stage", "paraphrase", "--model", model,
                    "--task", task, "--n-items", n_arg, "--workers", str(max_seqs),
                ],
                "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E10/{name}.sqlite"},
            })
    assert_unique_caches(specs)
    return specs


def build_e10_kfr_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    tasks: tuple[str, ...] | list[str] | None = None,
    priority: int = 72,
) -> list[dict]:
    """Post-paraphrase E9 KFR/HALL judge shards for E10 summaries (enables prereg <= 3 pp KFR gate & T19 KFR)."""
    selected_conds = _normalize_conditions(conditions)
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    for t in selected_tasks:
        if t not in config.TASKS:
            raise ValueError(f"Unknown task {t!r}")
    cond_slug = "_".join(selected_conds)
    matrix = config.model_group("matrix")
    specs: list[dict] = []
    for task in selected_tasks:
        for writer in matrix:
            name = f"e10_kfr_{cond_slug}_{task}_{writer}"
            specs.append({
                "name": name,
                "model": "J",
                "task": task,
                "priority": priority,
                "dtype": "bfloat16",
                "max_num_seqs": 8,
                "max_num_batched_tokens": 1024,
                "memory_utilization": 0.85,
                "min_gpu_mem_mb": 40000,
                "reuse_group": "e10_kfr_J",
                "cmd": [
                    "$PYTHON", "-u", "scripts/run_e9_shard.py",
                    "--stage", "content", "--task", task, "--writer", writer, "--workers", "8",
                    "--exps", "E10",
                ],
                "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E10/{name}.sqlite"},
            })
    assert_unique_caches(specs)
    return specs


def build_e10_read_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    tasks: tuple[str, ...] | list[str] | None = None,
    priority: int = 74,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    with default_server_runtime():
        return build_matrix_read_specs(
            exp="E10",
            conditions=selected_conds,
            tasks=tasks,
            n_items=n_items,
            pass_limit_flag=True,
            priority=priority,
            cache_subdir="E10",
            include_cond_in_name=True,
            reuse_prefix="e10_read",
        )


def build_e10_judge_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    priority: int = 80,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    specs = [
        build_lme_judge_spec("E10", condition_slug=cond, priority=priority + idx, cache_subdir="E10")
        for idx, cond in enumerate(selected_conds)
    ]
    assert_unique_caches(specs)
    return specs


def enqueue_e10(
    *,
    stage: str = "det",
    conditions: tuple[str, ...] | list[str] | None = None,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    tasks: tuple[str, ...] | list[str] | None = None,
    write: bool = False,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_ops: bool = True,
    max_num_seqs_overrides: dict[str, int] | None = None,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    paraphrasers = tuple(E10_COND_TO_MODEL[c] for c in selected_conds)

    if stage == "det":
        specs = build_e10_det_specs(
            conditions=selected_conds,
            max_num_seqs_overrides=max_num_seqs_overrides,
        )
    elif stage == "write":
        specs = build_e10_write_specs(
            conditions=selected_conds,
            n_items=n_items,
            tasks=selected_tasks,
            max_num_seqs_overrides=max_num_seqs_overrides,
        )
    elif stage == "kfr":
        specs = build_e10_kfr_specs(conditions=selected_conds, tasks=selected_tasks)
    elif stage == "read":
        specs = build_e10_read_specs(conditions=selected_conds, n_items=n_items, tasks=selected_tasks)
    elif stage == "judge":
        specs = build_e10_judge_specs(conditions=selected_conds)
    elif stage == "all":
        specs = (
            build_e10_det_specs(conditions=selected_conds, max_num_seqs_overrides=max_num_seqs_overrides)
            + build_e10_write_specs(
                conditions=selected_conds,
                n_items=n_items,
                tasks=selected_tasks,
                max_num_seqs_overrides=max_num_seqs_overrides,
            )
            + build_e10_kfr_specs(conditions=selected_conds, tasks=selected_tasks)
            + build_e10_read_specs(conditions=selected_conds, n_items=n_items, tasks=selected_tasks)
            + build_e10_judge_specs(conditions=selected_conds)
        )
    else:
        raise ValueError(f"Unknown E10 stage {stage!r}")

    assert_unique_caches(specs)
    if not write:
        return specs

    if stage == "all":
        raise RuntimeError(
            "Refusing to --write stage='all' at once; enqueue det -> write -> kfr/read -> judge sequentially"
        )

    verify_release_gates()
    if stage != "det":
        verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir, check_ops=check_ops)
        req_seqs = {s["model"]: int(s["max_num_seqs"]) for s in specs} if stage == "write" else None
        verify_model_det_passed(paraphrasers, results_dir=results_dir, required_max_num_seqs=req_seqs)

    if stage in ("kfr", "read"):
        if check_ops:
            write_names = [
                s["name"]
                for s in build_e10_write_specs(
                    conditions=selected_conds,
                    n_items=n_items,
                    tasks=selected_tasks,
                    max_num_seqs_overrides=max_num_seqs_overrides,
                )
            ]
            pend = pending_jobs(write_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue E10 {stage}; {len(pend)} paraphrase write jobs pending: {pend[:5]}")
        verify_summaries_present(
            exp="E10",
            summary_conditions=[E10_COND_TO_SCOND[c] for c in selected_conds],
            tasks=selected_tasks,
            budgets=("medium",),
            n_items=n_items,
            results_dir=results_dir,
        )
    elif stage == "judge":
        if check_ops:
            lme_names = [
                s["name"]
                for s in build_e10_read_specs(
                    conditions=selected_conds,
                    n_items=n_items,
                    tasks=("longmemeval",),
                )
            ]
            pend = pending_jobs(lme_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue E10 LME judge; {len(pend)} LME read jobs pending: {pend[:5]}")
        verify_lme_run_keys(
            exp="E10",
            conditions=selected_conds,
            budgets=("medium",),
            n_items=n_items,
            results_dir=results_dir,
        )

    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate idle_pool specs for E10 Neutral Paraphrasing (P1/P2).")
    ap.add_argument("--stage", choices=["det", "write", "kfr", "read", "judge", "all"], default="det")
    ap.add_argument("--conditions", nargs="+", choices=list(E10_CONDITIONS), default=list(E10_CONDITIONS))
    ap.add_argument(
        "--n-items",
        default=str(DEFAULT_TIER2_N_ITEMS),
        help=f"Instances per task (default {DEFAULT_TIER2_N_ITEMS} per C10, or 'full' for full splits).",
    )
    ap.add_argument("--tasks", nargs="+", choices=list(config.TASKS), default=None)
    ap.add_argument("--p1-max-num-seqs", type=int, default=None, help="Optional max_num_seqs cap for P1.")
    ap.add_argument("--p2-max-num-seqs", type=int, default=None, help="Optional max_num_seqs cap for P2.")
    add_dry_run_flags(ap)
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    ap.add_argument("--ops-dir", type=Path, default=OPS_DIR)
    args = ap.parse_args()
    n_items = parse_n_items(args.n_items)
    overrides = {
        k: v
        for k, v in (("P1", args.p1_max_num_seqs), ("P2", args.p2_max_num_seqs))
        if v is not None
    }
    specs = enqueue_e10(
        stage=args.stage,
        conditions=args.conditions,
        n_items=n_items,
        tasks=args.tasks,
        write=args.write,
        queue_dir=args.queue_dir,
        ops_dir=args.ops_dir,
        max_num_seqs_overrides=overrides or None,
    )
    print(json.dumps({
        "mode": "write" if args.write else "dry-run",
        "exp": "E10",
        "stage": args.stage,
        "conditions": args.conditions,
        "n_items": n_items,
        "n_specs": len(specs),
        "names": [s["name"] for s in specs],
    }, indent=2))


if __name__ == "__main__":
    main()
