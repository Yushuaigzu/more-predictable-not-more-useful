"""Generate idle_pool JSON queue specs for E17 (Authorship Framing 2x2, n=150, T28).

Zero new writes: `scripts/run_e17_seed.py` copy-seeds all 2,700 verified Medium summaries
(`test[:150] x 6 writers x 3 tasks`) from `results/E4/summaries.jsonl` into `results/E17/`.
Defaults to --dry-run.

Stages:
  read  : 186 reader specs (93 per condition for frame_self & frame_other: 72 agent + 21 LME)
  judge : 1 per-condition LME judge spec (`e17_judge_lme_frame_self`, `e17_judge_lme_frame_other`)
          so split condition submissions never collide in idle_pool
  all   : inspect all 188 specs in dry-run mode (refused with --write to enforce stage gates)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, protocol, run
from scripts.tier2_common import (
    OPS_DIR,
    QUEUE_DIR,
    add_dry_run_flags,
    assert_unique_caches,
    build_lme_judge_spec,
    build_matrix_read_specs,
    default_server_runtime,
    pending_jobs,
    verify_e4_complete,
    verify_lme_run_keys,
    verify_release_gates,
    verify_summaries_present,
    write_specs,
)

E17_CONDITIONS = ("frame_self", "frame_other")
E17_SUMMARY_CONDITIONS = ("default|-|S|words|t0.0",)


def _normalize_conditions(conditions: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    selected = tuple(E17_CONDITIONS if conditions is None else conditions)
    if not selected:
        raise ValueError("At least one E17 condition (frame_self, frame_other) must be selected")
    for c in selected:
        if c not in E17_CONDITIONS:
            raise ValueError(f"Unknown E17 condition {c!r}; expected subset of {E17_CONDITIONS}")
    return selected


def build_e17_read_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    tasks: tuple[str, ...] | list[str] | None = None,
    priority: int = 65,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    # experiments.yaml pins E17.n_per_task = 150, so pass_limit_flag=False keeps smoke_limit=None
    # and ensures protocol.validate_complete("E17") passes natively!
    with default_server_runtime():
        return build_matrix_read_specs(
            exp="E17",
            conditions=selected_conds,
            tasks=tasks,
            n_items=None,
            pass_limit_flag=False,
            priority=priority,
            cache_subdir="E17",
            include_cond_in_name=True,
            reuse_prefix="e17_read",
        )


def build_e17_judge_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    priority: int = 72,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    specs = [
        build_lme_judge_spec("E17", condition_slug=cond, priority=priority + idx, cache_subdir="E17")
        for idx, cond in enumerate(selected_conds)
    ]
    assert_unique_caches(specs)
    return specs


def verify_e17_seeded(
    tasks: tuple[str, ...] | list[str] | None = None,
    results_dir: Path | None = None,
) -> None:
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    res = config.RESULTS if results_dir is None else results_dir
    cfg = run.exp_cfg("E17")
    n_per_task = int(cfg["n_per_task"])
    e17_dir = res / "E17"
    for t in selected_tasks:
        manifest = e17_dir / f"protocol_{t}.json"
        if not manifest.is_file():
            raise RuntimeError(
                f"Missing E17 protocol manifest {manifest}; run scripts/run_e17_seed.py first"
            )
        mdata = json.loads(manifest.read_text())
        if mdata.get("smoke_limit") is not None:
            raise RuntimeError(f"Unexpected smoke_limit in {manifest}: {mdata.get('smoke_limit')!r}")
        if mdata.get("component_versions") != protocol.component_versions(t):
            raise RuntimeError(f"Outdated component_versions in {manifest}")
    verify_summaries_present(
        exp="E17",
        summary_conditions=E17_SUMMARY_CONDITIONS,
        tasks=selected_tasks,
        budgets=("medium",),
        n_items=n_per_task,
        results_dir=res,
    )


def enqueue_e17(
    *,
    stage: str = "read",
    conditions: tuple[str, ...] | list[str] | None = None,
    tasks: tuple[str, ...] | list[str] | None = None,
    write: bool = False,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_ops: bool = True,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)

    if stage == "read":
        specs = build_e17_read_specs(conditions=selected_conds, tasks=selected_tasks)
    elif stage == "judge":
        specs = build_e17_judge_specs(conditions=selected_conds)
    elif stage == "all":
        specs = (
            build_e17_read_specs(conditions=selected_conds, tasks=selected_tasks)
            + build_e17_judge_specs(conditions=selected_conds)
        )
    else:
        raise ValueError(f"Unknown E17 stage {stage!r}")

    assert_unique_caches(specs)
    if not write:
        return specs

    if stage == "all":
        raise RuntimeError("Refusing to --write stage='all' at once; enqueue read -> judge sequentially")

    verify_release_gates()
    verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir, check_ops=check_ops)

    if stage == "read":
        verify_e17_seeded(tasks=selected_tasks, results_dir=results_dir)
    elif stage == "judge":
        if check_ops:
            lme_names = [
                s["name"]
                for s in build_e17_read_specs(conditions=selected_conds, tasks=("longmemeval",))
            ]
            pend = pending_jobs(lme_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue E17 LME judge; {len(pend)} LME read jobs pending: {pend[:5]}")
        n_per_task = int(run.exp_cfg("E17")["n_per_task"])
        verify_lme_run_keys(
            exp="E17",
            conditions=selected_conds,
            budgets=("medium",),
            n_items=n_per_task,
            results_dir=results_dir,
        )

    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate idle_pool specs for E17 Authorship Framing (0 writes).")
    ap.add_argument("--stage", choices=["read", "judge", "all"], default="read")
    ap.add_argument("--conditions", nargs="+", choices=list(E17_CONDITIONS), default=list(E17_CONDITIONS))
    ap.add_argument("--tasks", nargs="+", choices=list(config.TASKS), default=None)
    add_dry_run_flags(ap)
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    ap.add_argument("--ops-dir", type=Path, default=OPS_DIR)
    args = ap.parse_args()
    specs = enqueue_e17(
        stage=args.stage,
        conditions=args.conditions,
        tasks=args.tasks,
        write=args.write,
        queue_dir=args.queue_dir,
        ops_dir=args.ops_dir,
    )
    print(json.dumps({
        "mode": "write" if args.write else "dry-run",
        "exp": "E17",
        "stage": args.stage,
        "conditions": args.conditions,
        "n_specs": len(specs),
        "names": [s["name"] for s in specs],
    }, indent=2))


if __name__ == "__main__":
    main()
