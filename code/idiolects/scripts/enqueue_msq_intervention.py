"""Generate idle_pool JSON queue specs for E18 (106-Item MuSiQue Reserve Causal Intervention).

Defaults to --dry-run. Enforces strict stage gates:
  --stage write : 2 write-natural specs (M1: natural_M1 + schema_M1 + closedbook_guess_M1; M6: natural_M6)
  --stage read  : requires write-natural done -> runs build-controlled -> verifies all 6 note sets ->
                  enqueues 42 reader specs (6 readers x 7 conditions: none, natural_M1, schema_M1,
                  natural_M6, ctrl_stem_only, ctrl_open, ctrl_conjecture)
  --stage all   : previews all 44 specs in --dry-run mode (refused with --write to enforce stage gate)

Every spec uses C18 serving caps (M4=4, M5=1, M6=2, M1-M3=8), per-model reuse_group,
forwarded --reserve-path / --results-dir when specified, and a unique per-job SQLite cache
`{PROJECT}/cache/E18/{name}.sqlite` (Rule R1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, protocol
from scripts.run_msq_reserve_intervention import (
    BUDGET_LEVEL,
    EXPECTED_RESERVE_COUNT,
    NOTE_CONDITIONS,
    READ_CONDITIONS,
    WRITE_NATURAL_MODELS,
    default_e18_dir,
    load_reserve_instances,
    run_build_controlled,
)
from scripts.tier1_common import read_jsonl_resilient
from scripts.tier2_common import (
    OPS_DIR,
    QUEUE_DIR,
    add_dry_run_flags,
    assert_unique_caches,
    default_server_runtime,
    model_max_num_seqs,
    ordered_matrix,
    pending_jobs,
    verify_release_gates,
    write_specs,
)

DEFAULT_E18_PRIORITY = 78


def _path_flags(reserve_path: Path | None, e18_dir: Path | None) -> list[str]:
    flags: list[str] = []
    if reserve_path is not None:
        flags.extend(["--reserve-path", str(reserve_path)])
    if e18_dir is not None:
        flags.extend(["--results-dir", str(e18_dir)])
    return flags


def build_e18_write_specs(
    *,
    priority: int = DEFAULT_E18_PRIORITY,
    reserve_path: Path | None = None,
    e18_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Build 2 idle_pool write-natural specs (M1 and M6), constrained model M6 first."""
    with default_server_runtime():
        roster = config.models()
    ordered_writers = sorted(
        WRITE_NATURAL_MODELS,
        key=lambda m: (0 if model_max_num_seqs(m, roster) < 8 else 1, model_max_num_seqs(m, roster), m),
    )
    extra_paths = _path_flags(reserve_path, e18_dir)
    specs: list[dict[str, Any]] = []
    for model in ordered_writers:
        max_seqs = model_max_num_seqs(model, roster)
        is_constrained = max_seqs < 8
        name = f"e18_write_natural_{model}"
        specs.append({
            "name": name,
            "model": model,
            "task": "musique",
            "priority": priority + (0 if is_constrained else 1),
            "dtype": "bfloat16",
            "max_num_seqs": max_seqs,
            "max_num_batched_tokens": 1024,
            "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000,
            "reuse_group": f"e18_write_{model}",
            "cmd": [
                "$PYTHON", "-u", "scripts/run_msq_reserve_intervention.py",
                "--stage", "write-natural",
                "--model", model,
                "--workers", str(max_seqs),
                *extra_paths,
            ],
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E18/{name}.sqlite"},
        })
    assert_unique_caches(specs)
    return specs


def build_e18_read_specs(
    *,
    priority: int = DEFAULT_E18_PRIORITY,
    conditions: tuple[str, ...] | list[str] | None = None,
    readers: tuple[str, ...] | list[str] | None = None,
    reserve_path: Path | None = None,
    e18_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Build 42 (6 readers x 7 conditions) idle_pool specs with C18 caps and unique caches."""
    selected_conds = tuple(READ_CONDITIONS if conditions is None else conditions)
    for c in selected_conds:
        if c not in READ_CONDITIONS:
            raise ValueError(f"Unknown E18 condition {c!r}; expected subset of {READ_CONDITIONS}")
    with default_server_runtime():
        roster = config.models()
    matrix_order = ordered_matrix(roster)
    if readers is not None:
        selected_readers = [r for r in matrix_order if r in set(readers)]
        unknown = set(readers) - set(matrix_order)
        if unknown:
            raise ValueError(f"Unknown reader(s): {sorted(unknown)}")
    else:
        selected_readers = matrix_order

    extra_paths = _path_flags(reserve_path, e18_dir)
    specs: list[dict[str, Any]] = []
    for reader in selected_readers:
        max_seqs = model_max_num_seqs(reader, roster)
        is_constrained = max_seqs < 8
        for cond in selected_conds:
            name = f"e18_read_{reader}_{cond}"
            specs.append({
                "name": name,
                "model": reader,
                "task": "musique",
                "priority": priority + (0 if is_constrained else 1),
                "dtype": "bfloat16",
                "max_num_seqs": max_seqs,
                "max_num_batched_tokens": 1024,
                "memory_utilization": 0.85,
                "min_gpu_mem_mb": 40000,
                "reuse_group": f"e18_read_{reader}",
                "cmd": [
                    "$PYTHON", "-u", "scripts/run_msq_reserve_intervention.py",
                    "--stage", "read",
                    "--model", reader,
                    "--condition", cond,
                    "--workers", str(max_seqs),
                    *extra_paths,
                ],
                "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E18/{name}.sqlite"},
            })
    assert_unique_caches(specs)
    return specs


def verify_write_natural_summaries(
    *,
    reserve_path: Path | None = None,
    e18_dir: Path | None = None,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    require_splits: bool | None = None,
) -> None:
    """Verify all 106 reserve items have natural_M1, schema_M1, closedbook_guess_M1, and natural_M6."""
    insts, _ = load_reserve_instances(reserve_path, expected_count=expected_count, require_splits=require_splits)
    edir = default_e18_dir() if e18_dir is None else Path(e18_dir)
    summ_path = edir / "summaries.jsonl"
    if not summ_path.is_file():
        raise RuntimeError(f"Missing E18 summaries file {summ_path}; complete write-natural first")
    versions = protocol.component_versions("musique")
    actual = {
        (r.get("condition"), r.get("instance_id"), r.get("writer"), r.get("budget"), r.get("sample", 0))
        for r in read_jsonl_resilient(summ_path)
        if protocol.matches_versions(r, versions)
    }
    expected = set()
    for inst in insts:
        for cond in ("natural_M1", "schema_M1", "closedbook_guess_M1"):
            expected.add((cond, inst.instance_id, "M1", BUDGET_LEVEL, 0))
        expected.add(("natural_M6", inst.instance_id, "M6", BUDGET_LEVEL, 0))
    missing = expected - actual
    if missing:
        raise RuntimeError(
            f"Refusing to advance E18 to build-controlled/read: missing {len(missing)}/{len(expected)} "
            f"write-natural summaries (first 3: {sorted(missing)[:3]})"
        )


def verify_all_read_summaries(
    *,
    conditions: tuple[str, ...] | list[str] = READ_CONDITIONS,
    reserve_path: Path | None = None,
    e18_dir: Path | None = None,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    require_splits: bool | None = None,
) -> None:
    """Verify every required non-none condition has all 106 summaries present in summaries.jsonl."""
    insts, _ = load_reserve_instances(reserve_path, expected_count=expected_count, require_splits=require_splits)
    edir = default_e18_dir() if e18_dir is None else Path(e18_dir)
    summ_path = edir / "summaries.jsonl"
    if not summ_path.is_file():
        raise RuntimeError(f"Missing E18 summaries file {summ_path}")
    versions = protocol.component_versions("musique")
    actual = {
        (r.get("condition"), r.get("instance_id"), r.get("writer"), r.get("budget"), r.get("sample", 0))
        for r in read_jsonl_resilient(summ_path)
        if protocol.matches_versions(r, versions)
    }
    expected = set()
    for c in conditions:
        if c == "none":
            continue
        if c not in NOTE_CONDITIONS:
            raise ValueError(f"Unexpected note condition {c!r}")
        w = "M6" if c == "natural_M6" else "M1"
        for inst in insts:
            expected.add((c, inst.instance_id, w, BUDGET_LEVEL, 0))
    missing = expected - actual
    if missing:
        raise RuntimeError(
            f"Refusing to enqueue E18 read: missing {len(missing)}/{len(expected)} note summaries "
            f"(first 3: {sorted(missing)[:3]})"
        )


def enqueue_msq_intervention(
    *,
    stage: str = "write",
    priority: int = DEFAULT_E18_PRIORITY,
    conditions: tuple[str, ...] | list[str] | None = None,
    readers: tuple[str, ...] | list[str] | None = None,
    write: bool = False,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    reserve_path: Path | None = None,
    e18_dir: Path | None = None,
    check_gates: bool = True,
    check_ops: bool = True,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    require_splits: bool | None = None,
) -> dict[str, Any]:
    """Generate and optionally write E18 idle_pool specs while enforcing stage gates."""
    if stage == "write":
        specs = build_e18_write_specs(priority=priority, reserve_path=reserve_path, e18_dir=e18_dir)
    elif stage == "read":
        specs = build_e18_read_specs(
            priority=priority,
            conditions=conditions,
            readers=readers,
            reserve_path=reserve_path,
            e18_dir=e18_dir,
        )
    elif stage == "all":
        specs = build_e18_write_specs(
            priority=priority, reserve_path=reserve_path, e18_dir=e18_dir
        ) + build_e18_read_specs(
            priority=priority + 2,
            conditions=conditions,
            readers=readers,
            reserve_path=reserve_path,
            e18_dir=e18_dir,
        )
    else:
        raise ValueError(f"Unsupported stage {stage!r}; expected write, read, or all")

    assert_unique_caches(specs)
    build_manifest = None
    if not write:
        return {
            "mode": "dry-run",
            "stage": stage,
            "priority": priority,
            "n_specs": len(specs),
            "names": [s["name"] for s in specs],
            "specs": specs,
            "build_controlled": None,
        }

    if stage == "all":
        raise RuntimeError(
            "Refusing to --write stage='all' at once; enqueue --stage write, wait for completion, "
            "then run --stage read (which gates on write-natural and runs build-controlled)"
        )

    if check_gates:
        verify_release_gates()
    load_reserve_instances(reserve_path, expected_count=expected_count, require_splits=require_splits)

    if stage == "read":
        if check_ops:
            write_names = [
                s["name"]
                for s in build_e18_write_specs(priority=priority, reserve_path=reserve_path, e18_dir=e18_dir)
            ]
            pend = pending_jobs(write_names, ops_dir)
            if pend:
                raise RuntimeError(
                    f"Refusing to enqueue E18 read; write-natural jobs still pending in {ops_dir}: {pend}"
                )
        verify_write_natural_summaries(
            reserve_path=reserve_path,
            e18_dir=e18_dir,
            expected_count=expected_count,
            require_splits=require_splits,
        )
        build_manifest = run_build_controlled(
            reserve_path=reserve_path,
            out_dir=e18_dir,
            expected_count=expected_count,
            require_splits=require_splits,
        )
        selected_conds = tuple(READ_CONDITIONS if conditions is None else conditions)
        verify_all_read_summaries(
            conditions=selected_conds,
            reserve_path=reserve_path,
            e18_dir=e18_dir,
            expected_count=expected_count,
            require_splits=require_splits,
        )

    write_specs(specs, queue_dir=queue_dir)
    return {
        "mode": "write",
        "stage": stage,
        "priority": priority,
        "n_specs": len(specs),
        "names": [s["name"] for s in specs],
        "queue_dir": str(queue_dir),
        "build_controlled": build_manifest,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate or enqueue E18 idle_pool specs.")
    ap.add_argument("--stage", choices=["write", "read", "all"], default="write")
    ap.add_argument("--priority", type=int, default=DEFAULT_E18_PRIORITY)
    ap.add_argument("--conditions", nargs="+", choices=list(READ_CONDITIONS), default=None)
    ap.add_argument("--readers", nargs="+", default=None)
    add_dry_run_flags(ap)
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    ap.add_argument("--ops-dir", type=Path, default=OPS_DIR)
    ap.add_argument("--reserve-path", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    args = ap.parse_args()

    res = enqueue_msq_intervention(
        stage=args.stage,
        priority=args.priority,
        conditions=args.conditions,
        readers=args.readers,
        write=bool(args.write and not args.dry_run),
        queue_dir=args.queue_dir,
        ops_dir=args.ops_dir,
        reserve_path=args.reserve_path,
        e18_dir=args.results_dir,
    )
    out = dict(res)
    if "specs" in out and len(out["specs"]) > 2:
        out["sample_spec"] = out["specs"][0]
        del out["specs"]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
