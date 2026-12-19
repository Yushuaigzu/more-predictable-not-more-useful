"""Shared helpers, determinism checks, sharding builders, and release gates for Tier-2 scripts (E7, E10, E14, E17).

All Tier-2 scripts reuse `tier1_common` (C18 serving caps M4=4/M5=1/M6=2, Rule R1 unique per-job
SQLite caches, `default_server_runtime()`, `verify_release_gates`, and `verify_e4_complete`) without
modifying frozen `idiolects/` package code or `configs/` at `prereg-v1`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, judge, protocol, run
from idiolects.llm import Cache, LLM, pmap
from idiolects.schemas import RUN_KEY, SUMMARY_KEY, io
from scripts.tier1_common import (
    OPS_DIR,
    QUEUE_DIR,
    assert_unique_caches,
    default_server_runtime,
    model_max_num_seqs,
    ordered_matrix,
    pending_jobs,
    verify_e4_complete,
    verify_release_gates,
    write_specs,
)

DEFAULT_TIER2_N_ITEMS = 150
LME_WRITER_SHARDED_READERS = ("M4", "M5", "M6")
_WORKSTATION_RSCRIPT = Path("/home/user/.local/share/machine-idiolects/r-env/bin/Rscript")

__all__ = [
    "DEFAULT_TIER2_N_ITEMS",
    "LME_WRITER_SHARDED_READERS",
    "OPS_DIR",
    "PROJECT",
    "QUEUE_DIR",
    "ROOT",
    "add_dry_run_flags",
    "assert_unique_caches",
    "build_lme_judge_spec",
    "build_matrix_read_specs",
    "default_server_runtime",
    "find_rscript",
    "model_max_num_seqs",
    "ordered_matrix",
    "parse_n_items",
    "pending_jobs",
    "run_model_determinism",
    "selected_instance_ids",
    "selected_instances",
    "server_lme_fingerprint",
    "validate_run_row",
    "verify_e4_complete",
    "verify_lme_run_keys",
    "verify_model_det_passed",
    "verify_release_gates",
    "verify_summaries_present",
    "write_specs",
]


def find_rscript(root: Path) -> Path | None:
    """Locate Rscript in the override, project environment, workstation environment, or PATH."""
    for candidate in (os.environ.get("RSCRIPT_BIN"), root.parent / "environments/r/bin/Rscript",
                      _WORKSTATION_RSCRIPT, "Rscript"):
        if candidate and (executable := shutil.which(str(candidate))):
            return Path(executable).absolute()
    return None


def add_dry_run_flags(ap: argparse.ArgumentParser) -> None:
    """Add mutually exclusive --write / --dry-run flags (default: dry-run)."""
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--write", action="store_true", help="Write specs into queue dir (default: dry-run).")
    grp.add_argument("--dry-run", action="store_true", help="Print specs without writing files (default).")


def parse_n_items(value: str | int | None) -> int | None:
    """Parse `--n-items` value: positive int (e.g. 150) or 'full'/'all'/'none'/0 -> None (full test split)."""
    if value is None:
        return None
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"--n-items must be >= 0, got {value}")
        return None if value == 0 else value
    s = str(value).strip().lower()
    if s in ("", "full", "all", "none", "0"):
        return None
    n = int(s)
    if n <= 0:
        raise ValueError(f"--n-items must be a positive integer or 'full', got {value!r}")
    return n


def selected_instances(task: str, n_items: int | None, split: str = "test", source: str = "S") -> list:
    """Deterministic prefix instance selection matching `idiolects.run.instances(..., limit)` (E15/E17 aligned)."""
    if task not in config.TASKS:
        raise ValueError(f"Unknown task {task!r}")
    insts = run.instances(task, split, source, n_items)
    if n_items is not None and len(insts) != n_items:
        raise RuntimeError(f"Expected {n_items} {split} instances for {task}, got {len(insts)}")
    return insts


def selected_instance_ids(task: str, n_items: int | None, split: str = "test", source: str = "S") -> list[str]:
    return [x.instance_id for x in selected_instances(task, n_items, split=split, source=source)]


def server_lme_fingerprint() -> dict:
    """Return LME judge fingerprint under server-runtime.json (so J execution_id matches server runs)."""
    with default_server_runtime():
        return judge.lme_fingerprint()


def validate_run_row(
    row: dict,
    *,
    require_judged: bool = True,
    lme_fp: dict | None = None,
) -> tuple[bool, str | None]:
    """Validate version stamp, finite numeric `success`, and LME judge fingerprint on a run row."""
    if not protocol.matches_versions(row):
        return False, "outdated_or_unversioned"
    if not require_judged:
        return True, None
    s = row.get("success")
    if not isinstance(s, (int, float)) or isinstance(s, bool):
        return False, "unjudged_or_non_numeric"
    if not math.isfinite(float(s)):
        return False, "non_finite_success"
    if row.get("task") == "longmemeval":
        fp = server_lme_fingerprint() if lme_fp is None else lme_fp
        if (row.get("meta") or {}).get("judge") != fp:
            return False, "outdated_or_missing_lme_judge_fingerprint"
    return True, None


def build_matrix_read_specs(
    *,
    exp: str,
    conditions: tuple[str, ...] | list[str],
    tasks: tuple[str, ...] | list[str] | None = None,
    n_items: int | None = None,
    pass_limit_flag: bool = True,
    priority: int = 72,
    cache_subdir: str | None = None,
    include_cond_in_name: bool = True,
    reuse_prefix: str | None = None,
) -> list[dict]:
    """Build sharded 6x6 reader specs honoring C18 caps and Rule R1 unique per-job SQLite caches.

    Sharding policy:
    - Agent tasks (`alfworld`, `musique`): sharded by `(condition, task, reader, writer)` (72/cond).
    - `longmemeval`: sharded by `(condition, reader, writer)` for constrained readers (`M4`, `M5`, `M6`;
      18/cond) and whole-reader `(condition, reader)` for fast 8-seq readers (`M1`, `M2`, `M3`; 3/cond).
    Total: 93 specs per condition, each with its own `{PROJECT}/cache/<subdir>/<name>.sqlite`.
    """
    roster = config.models()
    writers = config.model_group("matrix")
    selected_tasks = tuple(config.TASKS if tasks is None else tasks)
    for t in selected_tasks:
        if t not in config.TASKS:
            raise ValueError(f"Unknown task {t!r}")
    task_order = sorted(selected_tasks, key=lambda t: (0 if t == "alfworld" else (1 if t == "musique" else 2)))
    exp_lower = exp.lower()
    subdir = cache_subdir or exp
    rprefix = reuse_prefix or f"{exp_lower}_read"

    specs: list[dict] = []
    for cond_idx, cond in enumerate(conditions):
        for reader in ordered_matrix(roster):
            max_seqs = model_max_num_seqs(reader, roster)
            is_constrained = max_seqs < 8
            workers = str(max_seqs)
            for task in task_order:
                shard_by_writer = (task != "longmemeval") or (reader in LME_WRITER_SHARDED_READERS)
                task_prio = (
                    priority
                    + cond_idx * 2
                    + (0 if is_constrained else 2)
                    + (0 if task == "alfworld" else 1)
                )
                cond_slug = f"_{cond}" if include_cond_in_name else ""
                limit_args = ["--limit", str(n_items)] if (pass_limit_flag and n_items is not None) else []
                if shard_by_writer:
                    for writer in writers:
                        name = f"{exp_lower}_read{cond_slug}_{task}_{reader}_w{writer}"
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
                            "reuse_group": f"{rprefix}_{reader}",
                            "cmd": [
                                "$PYTHON", "-u", "-m", "idiolects.run",
                                "--exp", exp, "--stage", "read",
                                "--model", reader, "--task", task, "--condition", cond,
                                "--writer", writer, "--workers", workers, "--defer-judge",
                                *limit_args,
                            ],
                            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/{subdir}/{name}.sqlite"},
                        })
                else:
                    name = f"{exp_lower}_read{cond_slug}_{task}_{reader}"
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
                        "reuse_group": f"{rprefix}_{reader}",
                        "cmd": [
                            "$PYTHON", "-u", "-m", "idiolects.run",
                            "--exp", exp, "--stage", "read",
                            "--model", reader, "--task", task, "--condition", cond,
                            "--workers", workers, "--defer-judge",
                            *limit_args,
                        ],
                        "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/{subdir}/{name}.sqlite"},
                    })
    assert_unique_caches(specs)
    return specs


def build_lme_judge_spec(
    exp: str,
    *,
    condition_slug: str | None = None,
    priority: int = 80,
    cache_subdir: str | None = None,
) -> dict:
    """Build a J-model LME judge spec with optional per-condition slug (prevents split-arm collisions)."""
    exp_lower = exp.lower()
    subdir = cache_subdir or exp
    suffix = f"_{condition_slug}" if condition_slug else ""
    name = f"{exp_lower}_judge_lme{suffix}"
    spec = {
        "name": name,
        "model": "J",
        "task": "longmemeval",
        "priority": priority,
        "dtype": "bfloat16",
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "memory_utilization": 0.85,
        "min_gpu_mem_mb": 40000,
        "reuse_group": f"{exp_lower}_judge_J",
        "cmd": ["$PYTHON", "-u", "-m", "idiolects.run", "--exp", exp, "--stage", "judge", "--workers", "8"],
        "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/{subdir}/{name}.sqlite"},
    }
    assert_unique_caches([spec])
    return spec


def verify_summaries_present(
    *,
    exp: str,
    summary_conditions: tuple[str, ...] | list[str],
    tasks: tuple[str, ...] | list[str],
    budgets: tuple[str, ...] | list[str],
    n_items: int | None,
    results_dir: Path | None = None,
    writers: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Verify every expected version-matched summary key exists in results/<exp>/summaries.jsonl."""
    res = config.RESULTS if results_dir is None else results_dir
    summ_path = res / exp / "summaries.jsonl"
    if not summ_path.is_file():
        raise RuntimeError(f"Missing {exp} summaries file {summ_path}; complete write/seed stage first")
    writer_list = config.model_group("matrix") if writers is None else list(writers)
    expected: set[tuple] = set()
    for t in tasks:
        iids = selected_instance_ids(t, n_items)
        for iid in iids:
            for sc in summary_conditions:
                for b in budgets:
                    for w in writer_list:
                        expected.add((sc, t, iid, w, b, 0))
    actual_list = [tuple(r[k] for k in SUMMARY_KEY) for r in io.read(summ_path) if protocol.matches_versions(r)]
    if len(actual_list) != len(set(actual_list)):
        raise RuntimeError(f"Duplicate versioned summary keys detected in {summ_path}")
    missing = expected - set(actual_list)
    if missing:
        raise RuntimeError(
            f"Refusing to advance {exp}: missing {len(missing)}/{len(expected)} versioned summaries "
            f"(first 3: {sorted(missing)[:3]})"
        )


def verify_lme_run_keys(
    *,
    exp: str,
    conditions: tuple[str, ...] | list[str],
    budgets: tuple[str, ...] | list[str],
    n_items: int | None,
    results_dir: Path | None = None,
    writers: tuple[str, ...] | list[str] | None = None,
    readers: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Verify all expected versioned LME run keys exist in results/<exp>/runs.jsonl before judging."""
    res = config.RESULTS if results_dir is None else results_dir
    runs_path = res / exp / "runs.jsonl"
    if not runs_path.is_file():
        raise RuntimeError(f"Missing {exp} runs file {runs_path}; complete LME reads first")
    w_list = config.model_group("matrix") if writers is None else list(writers)
    r_list = config.model_group("matrix") if readers is None else list(readers)
    iids = selected_instance_ids("longmemeval", n_items)
    expected = {
        (cond, "longmemeval", iid, w, r, b, 0)
        for cond in conditions
        for iid in iids
        for w in w_list
        for r in r_list
        for b in budgets
    }
    actual = {
        tuple(r[k] for k in RUN_KEY)
        for r in io.read(runs_path)
        if r.get("task") == "longmemeval" and protocol.matches_versions(r)
    }
    missing = expected - actual
    if missing:
        raise RuntimeError(
            f"Refusing to enqueue {exp.lower()}_judge_lme: {len(missing)}/{len(expected)} versioned "
            f"LME run keys missing in {runs_path} (first 3: {sorted(missing)[:3]})"
        )


def run_model_determinism(
    model: str,
    *,
    allowed_models: tuple[str, ...],
    workers: int = 8,
    max_num_seqs: int | None = None,
    prefix: str = "tier2_det",
) -> dict:
    """Run the exact E0 200-pair greedy decoding determinism gate (>= 98%) for a non-matrix model."""
    if model not in allowed_models:
        raise ValueError(f"Expected one of {allowed_models}, got {model!r}")
    out = config.RESULTS / "E0"
    out.mkdir(parents=True, exist_ok=True)
    with default_server_runtime():
        m = config.models()[model]
        eff_max_seqs = int(max_num_seqs if max_num_seqs is not None else model_max_num_seqs(model))
        if eff_max_seqs <= 0:
            raise ValueError(f"Invalid max_num_seqs for {model}: {eff_max_seqs}")
        rng = random.Random(13)
        prompts = [
            f"Summarize in one sentence: the agent opened drawer {rng.randint(1, 9)} and found a key {i}."
            for i in range(200)
        ]
        archive = os.environ.get("IDIOLECTS_DET_ARCHIVE")
        storage = {"dir": archive, "delete": False} if archive else {}
        with tempfile.TemporaryDirectory(prefix=f"{prefix}_{model}_", **storage) as tmpdir:
            c1 = Cache(Path(tmpdir) / f"check_{model}_a.sqlite")
            c2 = Cache(Path(tmpdir) / f"check_{model}_b.sqlite")
            a, b = LLM(cache=c1), LLM(cache=c2)
            o1 = pmap(lambda p: a.chat(model, [{"role": "user", "content": p}], max_tokens=64), prompts, workers)
            o2 = pmap(lambda p: b.chat(model, [{"role": "user", "content": p}], max_tokens=64), prompts, workers)
        errs = [x for x in o1 + o2 if isinstance(x, Exception)]
        if errs:
            raise RuntimeError(f"{model}: failed determinism requests") from errs[0]
        identical = int(sum(x == y for x, y in zip(o1, o2)))
        rate = float(np.mean([x == y for x, y in zip(o1, o2)]))
        rec = {
            "model": model,
            "hf_id": m["hf_id"],
            "revision": m["revision"],
            "execution_id": m.get("execution_id"),
            "max_num_seqs": eff_max_seqs,
            "n_pairs": len(prompts),
            "identical": identical,
            "determinism": rate,
            "passed": bool(rate >= 0.98),
            "time": time.time(),
        }
    (out / f"model_{model}_det.json").write_text(json.dumps(rec, indent=2) + "\n")
    if rate < 0.98:
        raise RuntimeError(f"{model}: decoding determinism {rate:.1%} < 98% gate")
    return rec


def verify_model_det_passed(
    models: tuple[str, ...] | list[str],
    results_dir: Path | None = None,
    *,
    required_max_num_seqs: dict[str, int] | None = None,
) -> dict[str, dict]:
    """Verify every model passed the E0 200-pair >= 98% gate for its exact pinned revision, execution_id, & seq cap."""
    res = config.RESULTS if results_dir is None else results_dir
    with default_server_runtime():
        roster = config.models()
    records: dict[str, dict] = {}
    for m in models:
        p = res / "E0" / f"model_{m}_det.json"
        if not p.is_file():
            raise RuntimeError(f"Missing determinism check {p}; run --stage det first")
        d = json.loads(p.read_text())
        if d.get("model") != m or d.get("revision") != roster[m]["revision"]:
            raise RuntimeError(
                f"Determinism metadata mismatch for {m}: got {(d.get('model'), d.get('revision'))}, "
                f"expected {(m, roster[m]['revision'])}"
            )
        if d.get("execution_id") != roster[m].get("execution_id"):
            raise RuntimeError(
                f"Determinism execution_id mismatch for {m}: got {d.get('execution_id')!r}, "
                f"expected {roster[m].get('execution_id')!r}; rerun --stage det under current runtime"
            )
        det_max = d.get("max_num_seqs")
        if not isinstance(det_max, int) or isinstance(det_max, bool) or det_max <= 0:
            raise RuntimeError(
                f"Determinism record {p} missing positive integer max_num_seqs (got {det_max!r}); rerun --stage det"
            )
        det = float(d.get("determinism", 0.0))
        if int(d.get("n_pairs", 0)) != 200 or not (math.isfinite(det) and det >= 0.98) or d.get("passed") is not True:
            raise RuntimeError(
                f"Determinism check failed for {m}: n_pairs={d.get('n_pairs')}, "
                f"determinism={d.get('determinism')}, passed={d.get('passed')}"
            )
        if required_max_num_seqs and m in required_max_num_seqs:
            req = int(required_max_num_seqs[m])
            if req > det_max:
                raise RuntimeError(
                    f"Refusing to enqueue {m} at max_num_seqs={req} > verified det max_num_seqs={det_max}; "
                    f"pass --{m.lower()}-max-num-seqs {det_max} or re-verify det at seq={req}"
                )
        records[m] = d
    return records
