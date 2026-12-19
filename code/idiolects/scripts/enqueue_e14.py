"""Generate idle_pool JSON queue specs for E14 (Mitigation Interventions: Stranger & Schema, T25).

Defaults to --dry-run and C10 `--n-items 150` (deterministic prefix matching E4/E7/E10/E15/E17 so
`T25` pairs cleanly against E4 Default and E10 `para_P1` on identical `instance_id`s; pass
`--n-items full` for full test splits).

Stages:
  write : 18 writer specs per condition (36 total for stranger + schema)
  read  : 93 reader specs per condition (186 total: 72 agent task x reader x writer + 21 LME per cond)
  judge : 1 per-condition LME judge spec (`e14_judge_lme_stranger`, `e14_judge_lme_schema`) so
          split condition submissions never collide in idle_pool
  score : validate the paired cohort (--dry-run default) or write T25 locally (with --write)
  all   : preview all queue specs in dry-run mode (refused with --write to enforce stage gates)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, metrics as mx, protocol
from idiolects.experiments import cells
from idiolects.schemas import RUN_KEY, io
from idiolects.tables import write_cells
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
    selected_instance_ids,
    server_lme_fingerprint,
    validate_run_row,
    verify_e4_complete,
    verify_lme_run_keys,
    verify_release_gates,
    verify_summaries_present,
    write_specs,
)

E14_CONDITIONS = ("stranger", "schema")
E14_COND_TO_SCOND = {
    "stranger": "stranger|-|S|words|t0.0",
    "schema": "schema|-|S|words|t0.0",
}


def _normalize_conditions(conditions: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    selected = tuple(E14_CONDITIONS if conditions is None else conditions)
    if not selected:
        raise ValueError("At least one E14 condition (stranger, schema) must be selected")
    for c in selected:
        if c not in E14_COND_TO_SCOND:
            raise ValueError(f"Unknown E14 condition {c!r}; expected subset of {E14_CONDITIONS}")
    return selected


def build_e14_write_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    tasks: tuple[str, ...] | list[str] | None = None,
    priority: int = 82,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    for t in selected_tasks:
        if t not in config.TASKS:
            raise ValueError(f"Unknown task {t!r}")
    task_order = sorted(selected_tasks, key=lambda t: (0 if t == "longmemeval" else 1, config.TASKS.index(t)))
    limit_args = ["--limit", str(n_items)] if n_items is not None else []
    with default_server_runtime():
        roster = config.models()
    specs: list[dict] = []
    for cond_idx, cond in enumerate(selected_conds):
        for writer in ordered_matrix(roster):
            max_seqs = model_max_num_seqs(writer, roster)
            is_constrained = max_seqs < 8
            for task in task_order:
                name = f"e14_write_{cond}_{task}_{writer}"
                specs.append({
                    "name": name,
                    "model": writer,
                    "task": task,
                    "priority": priority + cond_idx * 2 + (0 if is_constrained else 2) + (0 if task == "longmemeval" else 1),
                    "dtype": "bfloat16",
                    "max_num_seqs": max_seqs,
                    "max_num_batched_tokens": 1024,
                    "memory_utilization": 0.85,
                    "min_gpu_mem_mb": 40000,
                    "reuse_group": f"e14_write_{writer}",
                    "cmd": [
                        "$PYTHON", "-u", "-m", "idiolects.run",
                        "--exp", "E14", "--stage", "write",
                        "--model", writer, "--task", task, "--condition", cond,
                        "--workers", str(max_seqs),
                        *limit_args,
                    ],
                    "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E14/{name}.sqlite"},
                })
    assert_unique_caches(specs)
    return specs


def build_e14_read_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    tasks: tuple[str, ...] | list[str] | None = None,
    priority: int = 86,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    with default_server_runtime():
        return build_matrix_read_specs(
            exp="E14",
            conditions=selected_conds,
            tasks=tasks,
            n_items=n_items,
            pass_limit_flag=True,
            priority=priority,
            cache_subdir="E14",
            include_cond_in_name=True,
            reuse_prefix="e14_read",
        )


def build_e14_judge_specs(
    *,
    conditions: tuple[str, ...] | list[str] | None = None,
    priority: int = 92,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    specs = [
        build_lme_judge_spec("E14", condition_slug=cond, priority=priority + idx, cache_subdir="E14")
        for idx, cond in enumerate(selected_conds)
    ]
    assert_unique_caches(specs)
    return specs


def verify_e14_complete(
    *,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    conditions: tuple[str, ...] | list[str] | None = None,
    require_e10_p1: bool = True,
    results_dir: Path | None = None,
) -> dict:
    """Verify exact E14, E4 paired baseline, and E10/para_P1 completeness & cohort match on `test[:n_items]`."""
    selected_conds = _normalize_conditions(conditions)
    res = config.RESULTS if results_dir is None else results_dir
    e14_dir = res / "E14"
    runs_path = e14_dir / "runs.jsonl"
    if not runs_path.is_file():
        raise RuntimeError(f"Missing E14 runs at {runs_path}")

    matrix = config.model_group("matrix")
    expected: set[tuple] = set()
    keep_by_task: dict[str, list[str]] = {}
    for t in config.TASKS:
        manifest = e14_dir / f"protocol_{t}.json"
        if not manifest.is_file():
            raise RuntimeError(f"Missing E14 protocol manifest {manifest}")
        mdata = json.loads(manifest.read_text())
        if mdata.get("smoke_limit") != n_items:
            raise RuntimeError(
                f"E14 manifest smoke_limit mismatch for {t}: got {mdata.get('smoke_limit')!r}, expected {n_items!r}"
            )
        if mdata.get("component_versions") != protocol.component_versions(t):
            raise RuntimeError(f"Outdated component_versions in {manifest}")
        iids = selected_instance_ids(t, n_items)
        keep_by_task[t] = iids
        for cond in selected_conds:
            for iid in iids:
                for w in matrix:
                    for r in matrix:
                        expected.add((cond, t, iid, w, r, "medium", 0))

    lme_fp = server_lme_fingerprint()
    actual_list = []
    for row in io.read(runs_path):
        if row.get("condition") not in selected_conds:
            continue
        ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
        if not ok:
            raise RuntimeError(
                f"Invalid E14 run ({reason}): task={row.get('task')} cond={row.get('condition')} id={row.get('instance_id')}"
            )
        actual_list.append(tuple(row[k] for k in RUN_KEY))
    if len(actual_list) != len(set(actual_list)):
        raise RuntimeError("Duplicate run keys detected in results/E14/runs.jsonl")
    missing = expected - set(actual_list)
    extra = set(actual_list) - expected
    if missing or extra:
        raise RuntimeError(
            f"Incomplete or mismatched E14 runs: missing={len(missing)}, unexpected={len(extra)} "
            f"(expected {len(expected)})"
        )

    # Verify E4 Default baseline has every paired test[:n_items] run (finite, versioned, valid LME judge)
    e4_runs = res / "E4" / "runs.jsonl"
    if not e4_runs.is_file():
        raise RuntimeError(f"Missing E4 runs at {e4_runs}; T25 requires E4 Default baseline")
    e4_expected = {
        ("default", t, iid, w, r, "medium", 0)
        for t, iids in keep_by_task.items()
        for iid in iids
        for w in matrix
        for r in matrix
    }
    e4_actual_list = []
    keep_sets = {t: set(v) for t, v in keep_by_task.items()}
    matrix_set = set(matrix)
    for row in io.read(e4_runs):
        t = row.get("task")
        if (
            t in keep_sets
            and row.get("condition") == "default"
            and row.get("budget") == "medium"
            and row.get("writer") in matrix_set
            and row.get("reader") in matrix_set
            and row.get("sample", 0) == 0
            and row.get("instance_id") in keep_sets[t]
        ):
            ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
            if not ok:
                raise RuntimeError(f"Invalid paired E4 run ({reason}): {t}/{row.get('instance_id')}")
            e4_actual_list.append(tuple(row[k] for k in RUN_KEY))
    if len(e4_actual_list) != len(set(e4_actual_list)):
        raise RuntimeError("Duplicate paired run keys in results/E4/runs.jsonl")
    e4_actual_set = set(e4_actual_list)
    if e4_actual_set != e4_expected:
        raise RuntimeError(
            f"Incomplete or mismatched paired E4 Default runs for T25: "
            f"missing={len(e4_expected - e4_actual_set)}, extra={len(e4_actual_set - e4_expected)}"
        )

    e10_p1_verified = 0
    if require_e10_p1:
        e10_runs = res / "E10" / "runs.jsonl"
        if not e10_runs.is_file():
            raise RuntimeError(f"Missing E10 runs at {e10_runs}; T25 requires E10/para_P1")
        e10_expected = {
            ("para_P1", t, iid, w, r, "medium", 0)
            for t, iids in keep_by_task.items()
            for iid in iids
            for w in matrix
            for r in matrix
        }
        e10_actual_list = []
        for row in io.read(e10_runs):
            if row.get("condition") != "para_P1":
                continue
            ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
            if not ok:
                raise RuntimeError(f"Invalid E10/para_P1 run ({reason}): {row.get('task')}/{row.get('instance_id')}")
            e10_actual_list.append(tuple(row[k] for k in RUN_KEY))
        if len(e10_actual_list) != len(set(e10_actual_list)):
            raise RuntimeError("Duplicate E10/para_P1 run keys in results/E10/runs.jsonl")
        miss_p1 = e10_expected - set(e10_actual_list)
        extra_p1 = set(e10_actual_list) - e10_expected
        if miss_p1 or extra_p1:
            raise RuntimeError(
                f"Mismatched E10/para_P1 cohort for T25 (expected exact test[:{n_items}]): "
                f"missing={len(miss_p1)}, unexpected={len(extra_p1)}"
            )
        e10_p1_verified = len(e10_expected)

    return {
        "exp": "E14",
        "conditions": list(selected_conds),
        "n_items": n_items,
        "e4_default_paired_verified": len(e4_expected),
        "e14_runs_verified": len(expected),
        "e10_para_P1_runs_verified": e10_p1_verified,
    }


def score_e14_paired(
    *,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    conditions: tuple[str, ...] | list[str] | None = None,
    require_e10_p1: bool = True,
    results_dir: Path | None = None,
) -> dict:
    """Cohort-aligned T25 scorer restricting E4 Default, E14, and E10/para_P1 to exact `test[:n_items]`."""
    selected_conds = _normalize_conditions(conditions)
    res = config.RESULTS if results_dir is None else results_dir
    prev_res = config.RESULTS
    try:
        config.RESULTS = res
        verify_e14_complete(
            n_items=n_items,
            conditions=selected_conds,
            require_e10_p1=require_e10_p1,
            results_dir=res,
        )
        M = config.model_group("matrix")
        LBL = config.TASK_LABEL
        keep_by_task = {t: set(selected_instance_ids(t, n_items)) for t in config.TASKS}

        matrix_set = set(M)

        def _cohort_df(df: pd.DataFrame) -> pd.DataFrame:
            mask = (
                df["writer"].isin(matrix_set)
                & df["reader"].isin(matrix_set)
                & (df["sample"].fillna(0).astype(int) == 0 if "sample" in df.columns else True)
                & df.apply(lambda r: r["instance_id"] in keep_by_task.get(r["task"], set()), axis=1)
            )
            return df[mask]

        df4 = _cohort_df(cells.runs("E4"))
        df14 = _cohort_df(cells.runs("E14"))
        df10 = _cohort_df(cells.runs("E10")) if require_e10_p1 else pd.DataFrame()
        e9_path = res / "E9" / "content.jsonl"
        if e9_path.is_file():
            ver_content = [r for r in io.read(e9_path) if protocol.matches_versions(r)]
            content = cells.primary_lme(pd.DataFrame(ver_content)) if ver_content else pd.DataFrame()
        else:
            content = pd.DataFrame()
        sm_parts = [cells.summaries("E4"), cells.summaries("E14")]
        if require_e10_p1 and (res / "E10" / "summaries.jsonl").is_file():
            sm_parts.append(cells.summaries("E10"))
        sm = cells.primary_lme(pd.concat(sm_parts, ignore_index=True))

        off = lambda S: float(S[~np.eye(len(S), dtype=bool)].mean())  # noqa: E731
        arms = [("Default", df4, "default", "default|-|S|words|t0.0")]
        if "stranger" in selected_conds:
            arms.append(("Stranger prompt", df14, "stranger", "stranger|-|S|words|t0.0"))
        if require_e10_p1:
            arms.append(("Neutral rewrite (P1)", df10, "para_P1", "default|P1|S|words|t0.0"))
        if "schema" in selected_conds:
            arms.append(("Schema", df14, "schema", "schema|-|S|words|t0.0"))

        c = {}
        for t in config.TASKS:
            L = LBL[t]
            base_insts, base_arr = mx.cube(cells.sel(df4, t, "default", "medium", exclude_lme_abs=True), "success", M)
            base_pos = {iid: idx for idx, iid in enumerate(base_insts)}
            for lab, df, cond, scond in arms:
                st = cells.matrix_stats(cells.sel(df, t, cond, "medium", exclude_lme_abs=True), M)
                k = f"{L} | {lab}"
                c[(k, "Mean success, all cells (%)")] = mx.pct(st["S"].mean())
                c[(k, "Diagonal mean (%)")] = mx.pct(st["groups"]["self"])
                c[(k, "Off-diagonal mean (%)")] = mx.pct(off(st["S"]))
                c[(k, "Δ_self (pp) [95% CI]")] = mx.pct_ci(st["dself"], st["ci"], signed=True)
                if lab != "Default":
                    arm_pos = {iid: idx for idx, iid in enumerate(st["insts"])}
                    common = sorted(set(base_pos) & set(arm_pos))
                    if len(common) != len(base_insts):
                        raise RuntimeError(f"[E14] cohort mismatch on {t}/{lab}: {len(common)} vs {len(base_insts)}")
                    arm_paired = st["arr"][[arm_pos[i] for i in common]]
                    base_paired = base_arr[[base_pos[i] for i in common]]
                    gain = off(mx.cell_means(arm_paired)) - off(mx.cell_means(base_paired))
                    c[(k, "Off-diagonal gain vs Default (pp) [95% CI]")] = mx.pct_ci(
                        gain, mx.bootstrap_diff(arm_paired, base_paired, off), signed=True
                    )
                arm_ids = set(st["insts"])
                s = sm[(sm["task"] == t) & (sm["condition"] == scond) & (sm["budget"] == "medium") & sm["instance_id"].isin(arm_ids)]
                c[(k, "Words (mean)")] = mx.num(s["n_words"].mean(), 1) if len(s) else ""
                if not content.empty:
                    cc = content[
                        (content["task"] == t)
                        & (content["condition"] == scond)
                        & (content["budget"] == "medium")
                        & content["writer"].isin(matrix_set)
                        & content["instance_id"].isin(arm_ids)
                    ]
                    c[(k, "KFR (%)")] = mx.pct(cc["kfr"].mean()) if len(cc) else ""
        write_cells("T25", c)
        return {"exp": "E14", "n_items": n_items, "arms": [a[0] for a in arms], "t25_cells": len(c)}
    finally:
        config.RESULTS = prev_res


def enqueue_e14(
    *,
    stage: str = "write",
    conditions: tuple[str, ...] | list[str] | None = None,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    tasks: tuple[str, ...] | list[str] | None = None,
    write: bool = False,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_ops: bool = True,
) -> list[dict]:
    selected_conds = _normalize_conditions(conditions)
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)

    if stage == "write":
        specs = build_e14_write_specs(conditions=selected_conds, n_items=n_items, tasks=selected_tasks)
    elif stage == "read":
        specs = build_e14_read_specs(conditions=selected_conds, n_items=n_items, tasks=selected_tasks)
    elif stage == "judge":
        specs = build_e14_judge_specs(conditions=selected_conds)
    elif stage == "all":
        specs = (
            build_e14_write_specs(conditions=selected_conds, n_items=n_items, tasks=selected_tasks)
            + build_e14_read_specs(conditions=selected_conds, n_items=n_items, tasks=selected_tasks)
            + build_e14_judge_specs(conditions=selected_conds)
        )
    else:
        raise ValueError(f"Unknown E14 stage {stage!r}")

    assert_unique_caches(specs)
    if not write:
        return specs

    if stage == "all":
        raise RuntimeError("Refusing to --write stage='all' at once; enqueue write -> read -> judge sequentially")

    verify_release_gates()
    verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir, check_ops=check_ops)

    if stage == "read":
        if check_ops:
            write_names = [
                s["name"]
                for s in build_e14_write_specs(conditions=selected_conds, n_items=n_items, tasks=selected_tasks)
            ]
            pend = pending_jobs(write_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue E14 read; {len(pend)} write jobs pending: {pend[:5]}")
        verify_summaries_present(
            exp="E14",
            summary_conditions=[E14_COND_TO_SCOND[c] for c in selected_conds],
            tasks=selected_tasks,
            budgets=("medium",),
            n_items=n_items,
            results_dir=results_dir,
        )
    elif stage == "judge":
        if check_ops:
            lme_names = [
                s["name"]
                for s in build_e14_read_specs(conditions=selected_conds, n_items=n_items, tasks=("longmemeval",))
            ]
            pend = pending_jobs(lme_names, ops_dir)
            if pend:
                raise RuntimeError(f"Refusing to enqueue E14 LME judge; {len(pend)} LME read jobs pending: {pend[:5]}")
        verify_lme_run_keys(
            exp="E14",
            conditions=selected_conds,
            budgets=("medium",),
            n_items=n_items,
            results_dir=results_dir,
        )

    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate E14 idle_pool specs or score paired mitigation results in T25.")
    ap.add_argument("--stage", choices=["write", "read", "judge", "score", "all"], default="write",
                    help="score verifies paired cohort by default (dry-run) or writes T25 with --write. "
                         "all previews queue specs (--write is refused).")
    ap.add_argument("--conditions", nargs="+", choices=list(E14_CONDITIONS), default=list(E14_CONDITIONS))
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
    if args.stage == "score":
        if args.tasks and set(args.tasks) != set(config.TASKS):
            ap.error("T25 scoring requires all tasks")
        if not args.write:
            report = verify_e14_complete(n_items=n_items, conditions=args.conditions)
            print(json.dumps({"mode": "dry-run", **report}, indent=2))
        else:
            report = score_e14_paired(n_items=n_items, conditions=args.conditions)
            print(json.dumps({"mode": "write", **report}, indent=2))
        return

    specs = enqueue_e14(
        stage=args.stage,
        conditions=args.conditions,
        n_items=n_items,
        tasks=args.tasks,
        write=args.write,
        queue_dir=args.queue_dir,
        ops_dir=args.ops_dir,
    )
    print(json.dumps({
        "mode": "write" if args.write else "dry-run",
        "exp": "E14",
        "stage": args.stage,
        "conditions": args.conditions,
        "n_items": n_items,
        "n_specs": len(specs),
        "names": [s["name"] for s in specs],
    }, indent=2))


if __name__ == "__main__":
    main()
