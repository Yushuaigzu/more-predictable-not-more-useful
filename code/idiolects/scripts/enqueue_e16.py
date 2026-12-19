"""Prepare E16 idle_pool jobs or score a completed variant on its frozen 150-item cohort.

R6 adds only the X1 row and column. For R2, --reuse-lme (also implied by an
agent-only submission or an existing LME seed) reuses E4 answers and labels.
With all three tasks and fresh LME, R2 has 18 writes, 93 reads and one judge.
Use --stage finalize-source after the M2 workers. All stages default to dry-run.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, metrics as mx, protocol, run
from idiolects.experiments import cells
from idiolects.schemas import RUN_KEY, SUMMARY_KEY
from idiolects.tables import write_cells
from scripts.run_e16_prep import (
    AGENT_TASKS, LME, SOURCE_SHARDS, VARIANTS, checked_rows, cohort, finalize_source,
    matrix_keys, seed_e16_from_e4, task_limit, task_list,
)
from scripts.tier2_common import (
    OPS_DIR, add_dry_run_flags, assert_unique_caches, build_lme_judge_spec, build_matrix_read_specs,
    default_server_runtime, model_max_num_seqs, pending_jobs, verify_e4_complete,
    verify_model_det_passed, verify_release_gates, write_specs,
)

REFERENCE_ROW = "R1 Main | Reference, copied from T09"
SIGN_COLUMN = "Same sign as main in all 3 tasks (Y/N)"


def _cfg(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported E16 variant {variant!r}")
    return run.exp_cfg("E16", variant)


def _spec(variant, suffix, model, task, priority, seqs, cmd):
    if seqs <= 0:
        raise ValueError("max_num_seqs must be positive")
    exp = f"E16_{variant}"
    name = f"{exp.lower()}_{suffix}"
    return {"name": name, "model": model, "task": task, "priority": priority, "dtype": "bfloat16",
            "max_num_seqs": seqs, "max_num_batched_tokens": 1024, "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000, "reuse_group": f"{exp.lower()}_{model}",
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/{exp}/{name}.sqlite"},
            "cmd": ["$PYTHON", "-u", *cmd]}


def build_e16_det_specs(x1_max_seqs=4, priority=78):
    suffix = "det_X1" if x1_max_seqs == 4 else f"det_X1_seq{x1_max_seqs}"
    return [_spec("R6", suffix, "X1", "all", priority, x1_max_seqs,
                  ["scripts/run_e16_prep.py", "--variant", "R6", "--stage", "det", "--workers",
                   str(x1_max_seqs), "--x1-max-seqs", str(x1_max_seqs), "--write"])]


def build_e16_source_specs(tasks=None, source_shards=SOURCE_SHARDS, priority=83):
    n = _cfg("R2")["n_per_task"]
    if not 1 <= source_shards <= n:
        raise ValueError(f"source_shards must be in [1,{n}]")
    seqs = model_max_num_seqs("M2")
    specs = []
    for t in task_list(tasks):
        if t == LME:
            continue
        count = 1 if t == "alfworld" else source_shards
        for i in range(count):
            suffix = "source_alfworld" if t == "alfworld" else f"source_musique_shard_{i:02d}"
            specs.append(_spec("R2", suffix, "M2", t, priority, seqs,
                               ["scripts/run_e16_prep.py", "--variant", "R2", "--stage", "source",
                                "--task", t, "--shard", str(i), "--source-shards", str(count),
                                "--workers", str(seqs), "--write"]))
    return specs


def _matrix_args(variant, stage, task, model, cfg, seqs):
    return ["-m", "idiolects.run", "--exp", "E16", "--variant", variant, "--stage", stage,
            "--task", task, "--model", model, "--condition", cfg["conditions"][0].name,
            "--workers", str(seqs), "--limit", str(cfg["n_per_task"])]


def _gpu_tasks(variant, tasks, reuse_lme):
    return tuple(t for t in task_list(tasks) if not (variant == "R2" and reuse_lme and t == LME))


def _match_limits(specs, variant, n):
    tasks = {s["task"] for s in specs}
    native = {t for t in tasks if task_limit(variant, t, n) is None}
    for s in specs:
        if s["task"] in native:
            i = s["cmd"].index("--limit")
            del s["cmd"][i:i + 2]
    return specs


def build_e16_write_specs(variant, tasks=None, *, reuse_lme=False, x1_max_seqs=4, priority=None):
    cfg = _cfg(variant)
    prio = (84 if variant == "R2" else 80) if priority is None else priority
    writers = {"R5": [], "R6": ["X1"]}.get(variant, cfg["writers"])
    specs = []
    for t in _gpu_tasks(variant, tasks, reuse_lme):
        for w in writers:
            seqs = x1_max_seqs if w == "X1" else model_max_num_seqs(w)
            specs.append(_spec(variant, f"write_{t}_{w}", w, t, prio, seqs,
                               _matrix_args(variant, "write", t, w, cfg, seqs)))
    return _match_limits(specs, variant, cfg["n_per_task"])


def _variant_command(spec, variant):
    cmd = spec["cmd"]
    i = cmd.index("--exp") + 1
    cmd[i:i + 1] = ["E16", "--variant", variant]
    return spec


def build_e16_read_specs(variant, tasks=None, *, reuse_lme=False, x1_max_seqs=4, priority=None):
    cfg = _cfg(variant)
    prio = (85 if variant == "R2" else 81) if priority is None else priority
    selected = _gpu_tasks(variant, tasks, reuse_lme)
    if variant != "R6":
        specs = build_matrix_read_specs(exp=f"E16_{variant}", conditions=(cfg["conditions"][0].name,),
                                        tasks=selected, n_items=cfg["n_per_task"], priority=prio,
                                        include_cond_in_name=False)
        return _match_limits([_variant_command(s, variant) for s in specs], variant, cfg["n_per_task"])
    specs = []
    for t in selected:
        for r in cfg["readers"]:
            seqs = x1_max_seqs if r == "X1" else model_max_num_seqs(r)
            for w in (cfg["writers"] if r == "X1" else ["X1"]):
                cmd = _matrix_args(variant, "read", t, r, cfg, seqs)
                specs.append(_spec(variant, f"read_{t}_{r}_w{w}", r, t, prio, seqs,
                                   [*cmd, "--writer", w, "--defer-judge"]))
    return _match_limits(specs, variant, cfg["n_per_task"])


def build_e16_judge_specs(variant, *, reuse_lme=False, priority=64):
    run.exp_cfg("E16", variant)
    if variant == "R2" and reuse_lme:
        return []
    return [_variant_command(build_lme_judge_spec(f"E16_{variant}", priority=priority), variant)]


def reuse_r2_lme(variant, selected, requested=False):
    return variant == "R2" and (requested or LME not in selected or
                                (config.RESULTS / "E16_R2" / "lme_seed.json").is_file())


def _verify_manifests(variant, cfg, cohorts, *, guard=False):
    root = config.RESULTS / f"E16_{variant}"
    for t, insts in cohorts.items():
        path = root / f"protocol_{t}.json"
        manifest = json.loads(path.read_text())
        if (manifest["smoke_limit"] not in (None, cfg["n_per_task"])
                or manifest["component_versions"] != protocol.component_versions(t)
                or manifest["instance_hash"] != protocol.digest([asdict(i) for i in insts])
                or manifest["experiment"]["conditions"] != [asdict(c) for c in cfg["conditions"]]
                or any(manifest["experiment"][k] != cfg[k] for k in ("writers", "readers", "budgets", "split", "n_per_task"))):
            raise RuntimeError(f"Protocol/cohort mismatch in {path}")
        if guard:
            protocol.guard(f"E16_{variant}", cfg, t, insts, manifest["smoke_limit"])


def score_e16(variant, *, write=False):
    """Score full primary cubes, matching the E4 prefix for every shared-input arm.

    R2 has its own frozen M2 agent trajectories. Its comparison with the E4
    prefix is a source-cohort comparison; intersecting those IDs would change n.
    """
    cfg = run.exp_cfg("E16", variant)
    cond, = cfg["conditions"]
    exp = f"E16_{variant}"
    root = config.RESULTS / exp
    matrix = config.model_group("matrix")
    with default_server_runtime():
        insts = cohort(cfg, cfg["tasks"], cond.source)
        _verify_manifests(variant, cfg, insts, guard=write)
        keys = matrix_keys(insts, cond.summary_condition, cfg["writers"], samples=cond.n_samples)
        checked_rows(root / "summaries.jsonl", SUMMARY_KEY, keys, strict_tasks=True)
        base = cohort(cfg, cfg["tasks"], "S") if cond.source != "S" else insts
        table = {}
        signs = {}
        primary_counts = {}
        for row_label, path, cname, models, arm, strict, samples in (
            (REFERENCE_ROW, config.RESULTS / "E4/runs.jsonl", "default", matrix, base, (), 1),
            (cells.R_ROWS[variant], root / "runs.jsonl", cond.name, cfg["writers"], insts, True, cond.n_samples),
        ):
            scores = checked_rows(path, RUN_KEY, matrix_keys(arm, cname, models, models, samples=samples),
                                  strict_tasks=strict, scores_only=True)
            frame = pd.DataFrame([(*key, value) for key, value in scores.items()], columns=[*RUN_KEY, "success"])
            signs[row_label] = []
            for t, items in arm.items():
                data = cells.sel(frame, t, cname, "medium", exclude_lme_abs=True)
                if t == LME:
                    abstentions = {i.instance_id for i in items
                                   if i.meta.get("abstention") or i.meta.get("group") == "Abstention"}
                    data = data[~data.instance_id.isin(abstentions)]
                ids, cube = mx.cube(data, "success", models)
                if not ids or not np.isfinite(cube).all():
                    raise RuntimeError(f"Incomplete primary matrix in {path} for {t}")
                delta = mx.delta_self(mx.cell_means(cube), models)
                ci = mx.bootstrap(cube, lambda s: mx.delta_self(s, models))
                table[(row_label, cells.LBL[t])] = mx.pct_ci(delta, ci, signed=True)
                signs[row_label].append(np.sign(delta))
                primary_counts[t] = len(ids)
        label = cells.R_ROWS[variant]
        table[(label, SIGN_COLUMN)] = "Y" if signs[label] == signs[REFERENCE_ROW] else "N"
        if write:
            write_cells("T27", table)
    return {"exp": exp, "n_per_task": cfg["n_per_task"], "primary_items": primary_counts,
            "shared_ids_with_e4": {t: len({i.instance_id for i in base[t]} & {i.instance_id for i in items})
                                   for t, items in insts.items()}, "t27_cells": len(table)}


def _require_done(specs, ops_dir):
    pending = pending_jobs([s["name"] for s in specs], ops_dir)
    if pending:
        raise RuntimeError(f"Waiting for {len(pending)} E16 jobs, including {pending[:3]}")


def verify_read_inputs(variant, selected):
    cfg = _cfg(variant)
    cond, = cfg["conditions"]
    root = config.RESULTS / f"E16_{variant}"
    arm = cohort(cfg, selected, cond.source)
    _verify_manifests(variant, cfg, arm)
    checked_rows(root / "summaries.jsonl", SUMMARY_KEY,
                 matrix_keys(arm, cond.summary_condition, cfg["writers"]), strict_tasks=selected)
    if variant == "R6":
        m = config.model_group("matrix")
        checked_rows(root / "runs.jsonl", RUN_KEY, matrix_keys(arm, cond.name, m, m))


def enqueue_e16(*, variant="R6", stage="write", tasks=None, write=False, reuse_lme=False,
                x1_max_seqs=4, source_shards=SOURCE_SHARDS, priority=None, ops_dir=OPS_DIR, queue_dir=None):
    cfg = run.exp_cfg("E16", variant) if stage == "score" else _cfg(variant)
    selected = task_list(tasks)
    if (stage in ("source", "finalize-source") and variant != "R2") or (stage == "det" and variant != "R6"):
        raise ValueError(f"{stage} is unavailable for {variant}")
    reuse = reuse_r2_lme(variant, selected, reuse_lme)
    with default_server_runtime():
        if stage == "score":
            if set(selected) != set(cfg["tasks"]) and not (variant == "R2" and set(selected) == set(AGENT_TASKS)):
                raise ValueError("T27 requires all three tasks")
            return score_e16(variant, write=write)
        if stage == "seed":
            return seed_e16_from_e4(variant, selected, write=write)
        if stage == "finalize-source":
            return finalize_source(selected, write=write)
        opts = dict(tasks=selected, reuse_lme=reuse, x1_max_seqs=x1_max_seqs, priority=priority)
        if stage == "source":
            specs = build_e16_source_specs(selected, source_shards, **({"priority": priority} if priority is not None else {}))
        elif stage == "det":
            specs = build_e16_det_specs(x1_max_seqs, **({"priority": priority} if priority is not None else {}))
        elif stage == "write":
            specs = build_e16_write_specs(variant, **opts)
        elif stage == "read":
            specs = build_e16_read_specs(variant, **opts)
        elif stage == "judge":
            specs = build_e16_judge_specs(variant, reuse_lme=reuse, **({"priority": priority} if priority is not None else {}))
        else:
            raise ValueError(f"Unknown stage {stage!r}")
        assert_unique_caches(specs)
        if not write:
            return specs
        verify_release_gates()
        if stage not in ("det", "source"):
            verify_e4_complete(ops_dir=ops_dir)
            if variant == "R6":
                need = {"X1": x1_max_seqs} if stage in ("read", "write") else None
                verify_model_det_passed(("X1",), required_max_num_seqs=need)
        cond, = cfg["conditions"]
        root = config.RESULTS / f"E16_{variant}"
        if stage == "write":
            cohort(cfg, _gpu_tasks(variant, selected, reuse), cond.source)
            if variant in ("R6", "R5") or reuse:
                seed_e16_from_e4(variant, selected, write=True)
        elif stage == "read":
            _require_done(build_e16_write_specs(variant, **opts), ops_dir)
            if variant == "R5" or reuse:
                seed_e16_from_e4(variant, selected, write=True)
            verify_read_inputs(variant, selected)
        elif stage == "judge":
            _require_done(build_e16_read_specs(variant, tasks=(LME,), reuse_lme=reuse), ops_dir)
            arm = cohort(cfg, (LME,), cond.source)
            checked_rows(root / "runs.jsonl", RUN_KEY, matrix_keys(arm, cond.name, cfg["writers"], cfg["readers"]),
                         strict_tasks=(LME,), judged=reuse)
        return write_specs(specs, queue_dir=queue_dir or ops_dir / "queue") if specs else []


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    variants = config.load("experiments")["E16"]["variants"]
    ap.add_argument("--variant", choices=variants, help="Defaults to R6, R2 for source, or all active variants for score.")
    ap.add_argument("--stage", choices=("det", "source", "finalize-source", "seed", "write", "read", "judge", "score"),
                    default="write")
    ap.add_argument("--tasks", nargs="+", choices=config.TASKS)
    ap.add_argument("--x1-max-seqs", type=int, default=4)
    ap.add_argument("--source-shards", type=int, default=SOURCE_SHARDS)
    ap.add_argument("--priority", type=int, default=None)
    ap.add_argument("--reuse-lme", action="store_true", help="Seed R2's LME summary, answer and judgment from E4.")
    ap.add_argument("--ops-dir", type=Path, default=OPS_DIR)
    ap.add_argument("--queue-dir", type=Path)
    add_dry_run_flags(ap)
    args = vars(ap.parse_args())
    variant = args.pop("variant")
    args.pop("dry_run")
    mode = "write" if args["write"] else "dry-run"
    if args["stage"] == "score" and not variant:
        completed, incomplete = {}, {}
        for v in variants:
            if (config.RESULTS / f"E16_{v}" / "runs.jsonl").is_file():
                try:
                    completed[v] = enqueue_e16(variant=v, **args)
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    incomplete[v] = str(exc)
        report = {"completed": completed, "incomplete": incomplete}
    else:
        variant = variant or ("R2" if "source" in args["stage"] else "R6")
        output = enqueue_e16(variant=variant, **args)
        report = {"n_specs": len(output), "specs": output} if isinstance(output, list) else output
    print(json.dumps({"mode": mode, "stage": args["stage"], **report}, indent=2))


if __name__ == "__main__":
    main()
