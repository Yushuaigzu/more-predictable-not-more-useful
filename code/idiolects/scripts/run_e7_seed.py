"""Standalone Medium copy-seed and cohort-aligned paired T13-T15 scorer for E7 (Tight & Loose Budgets).

Why a separate Medium seed file (`results/E7/medium_from_e4_{summaries,runs}.jsonl`)?
- `idiolects.experiments.cells.E7()` concatenates `runs("E4")` and `runs("E7")` when building
  `glmm_input.csv`. Appending Medium rows directly into `results/E7/runs.jsonl` would double-count
  Medium in `cells.E7()` and violate `protocol.validate_complete("E7")` (which expects only
  `tight` and `loose` in `results/E7/runs.jsonl`).
- Storing the verified, instance-aligned Medium subset in `medium_from_e4_{summaries,runs}.jsonl`
  keeps `results/E7/{summaries,runs}.jsonl` strictly Tight+Loose while providing an exact,
  self-contained paired Medium reference for both C10 subset runs (`--n-items 150`) and full runs
  (`--n-items full`).
- `score_e7_paired()` aligns T13, T14, T15, E3 bounds (for T13 Mean HR & T14 Reader strength),
  and `results/E7/glmm_input.csv` (read by `analysis/glmm.R E7`) on the EXACT same `test[:n_items]`
  cohort so Python descriptive tables and R model outputs never mix populations.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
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
from idiolects.schemas import RUN_KEY, SUMMARY_KEY, io
from idiolects.tables import MNAMES, write_cells
from scripts.tier2_common import (
    DEFAULT_TIER2_N_ITEMS,
    default_server_runtime,
    parse_n_items,
    selected_instances,
    server_lme_fingerprint,
    validate_run_row,
)

E7_BUDGETS = ("tight", "loose")


def seed_e7_medium_from_e4(n_items: int | None = DEFAULT_TIER2_N_ITEMS) -> dict:
    """Copy verified Medium summaries & runs from E4 for `test[:n_items]` into E7's isolated seed files."""
    e4_paths = config.Paths("E4")
    e7_paths = config.Paths("E7")
    e7_paths.dir.mkdir(parents=True, exist_ok=True)
    if not e4_paths.summaries.is_file() or not e4_paths.runs.is_file():
        raise RuntimeError("Missing E4 summaries/runs; complete E4 before seeding E7 Medium reference")

    matrix = set(config.model_group("matrix"))
    keep_ids: dict[str, set[str]] = {}
    inst_hashes: dict[str, str] = {}
    with default_server_runtime():
        for t in config.TASKS:
            insts = selected_instances(t, n_items)
            keep_ids[t] = {x.instance_id for x in insts}
            inst_hashes[t] = protocol.digest([asdict(x) for x in insts])

    expected_summs: dict[tuple, dict] = {}
    for row in io.read(e4_paths.summaries):
        t = row.get("task")
        if (
            t in keep_ids
            and row.get("instance_id") in keep_ids[t]
            and row.get("writer") in matrix
            and row.get("budget") == "medium"
            and row.get("condition") == "default|-|S|words|t0.0"
            and row.get("sample", 0) == 0
            and protocol.matches_versions(row)
        ):
            k = tuple(row[f] for f in SUMMARY_KEY)
            if k in expected_summs:
                raise RuntimeError(f"Duplicate E4 summary key for E7 Medium seed: {k}")
            expected_summs[k] = dict(row, exp="E7")

    need_summs = sum(len(v) for v in keep_ids.values()) * len(matrix)
    if len(expected_summs) != need_summs:
        raise RuntimeError(
            f"Incomplete E4 Medium summaries for E7 seed: got {len(expected_summs)}, expected {need_summs}"
        )

    lme_fp = server_lme_fingerprint()
    expected_runs: dict[tuple, dict] = {}
    for row in io.read(e4_paths.runs):
        t = row.get("task")
        if (
            t in keep_ids
            and row.get("instance_id") in keep_ids[t]
            and row.get("writer") in matrix
            and row.get("reader") in matrix
            and row.get("budget") == "medium"
            and row.get("condition") == "default"
            and row.get("sample", 0) == 0
        ):
            ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
            if not ok:
                raise RuntimeError(f"Invalid E4 run row for E7 Medium seed ({reason}): {row.get('instance_id')}")
            k = tuple(row[f] for f in RUN_KEY)
            if k in expected_runs:
                raise RuntimeError(f"Duplicate E4 run key for E7 Medium seed: {k}")
            expected_runs[k] = dict(row, exp="E7")

    need_runs = sum(len(v) for v in keep_ids.values()) * len(matrix) * len(matrix)
    if len(expected_runs) != need_runs:
        raise RuntimeError(f"Incomplete E4 Medium runs for E7 seed: got {len(expected_runs)}, expected {need_runs}")

    med_summ_path = e7_paths.dir / "medium_from_e4_summaries.jsonl"
    med_runs_path = e7_paths.dir / "medium_from_e4_runs.jsonl"

    with (e7_paths.dir / "seed_medium.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp_s = med_summ_path.with_suffix(".jsonl.tmp")
        with tmp_s.open("w", encoding="utf-8") as f:
            for k in sorted(expected_summs):
                f.write(json.dumps(expected_summs[k], ensure_ascii=False) + "\n")
        tmp_s.replace(med_summ_path)

        tmp_r = med_runs_path.with_suffix(".jsonl.tmp")
        with tmp_r.open("w", encoding="utf-8") as f:
            for k in sorted(expected_runs):
                f.write(json.dumps(expected_runs[k], ensure_ascii=False) + "\n")
        tmp_r.replace(med_runs_path)

    report = {
        "exp": "E7",
        "n_items": n_items,
        "counts_by_task": {t: len(v) for t, v in keep_ids.items()},
        "instance_hashes": inst_hashes,
        "summaries_seeded": len(expected_summs),
        "runs_seeded": len(expected_runs),
        "summaries_path": str(med_summ_path),
        "runs_path": str(med_runs_path),
    }
    (e7_paths.dir / "medium_seed_manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def validate_e7_complete(n_items: int | None = DEFAULT_TIER2_N_ITEMS) -> dict:
    """Validate versioned, finite, judged Tight+Loose E7 runs for `test[:n_items]`."""
    e7_paths = config.Paths("E7")
    if not e7_paths.runs.is_file():
        raise RuntimeError(f"Missing E7 runs at {e7_paths.runs}")
    matrix = config.model_group("matrix")
    expected: set[tuple] = set()
    for t in config.TASKS:
        manifest = e7_paths.dir / f"protocol_{t}.json"
        if not manifest.is_file():
            raise RuntimeError(f"Missing E7 protocol manifest {manifest}")
        mdata = json.loads(manifest.read_text())
        if mdata.get("smoke_limit") != n_items:
            raise RuntimeError(
                f"E7 manifest smoke_limit mismatch for {t}: got {mdata.get('smoke_limit')!r}, expected {n_items!r}"
            )
        if mdata.get("component_versions") != protocol.component_versions(t):
            raise RuntimeError(f"Outdated component_versions in {manifest}")
        for inst in selected_instances(t, n_items):
            for w in matrix:
                for r in matrix:
                    for b in E7_BUDGETS:
                        expected.add(("default", t, inst.instance_id, w, r, b, 0))

    lme_fp = server_lme_fingerprint()
    actual_list = []
    for row in io.read(e7_paths.runs):
        ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
        if not ok:
            raise RuntimeError(
                f"Invalid run in results/E7/runs.jsonl ({reason}): "
                f"task={row.get('task')} id={row.get('instance_id')} reader={row.get('reader')}"
            )
        actual_list.append(tuple(row[k] for k in RUN_KEY))
    if len(actual_list) != len(set(actual_list)):
        raise RuntimeError("Duplicate run keys detected in results/E7/runs.jsonl")
    missing = expected - set(actual_list)
    extra = set(actual_list) - expected
    if missing or extra:
        raise RuntimeError(
            f"Incomplete or mismatched E7 runs: missing={len(missing)}, unexpected={len(extra)} "
            f"(expected {len(expected)})"
        )
    return {"exp": "E7", "n_items": n_items, "verified_runs": len(expected)}


def _paired_e3_bounds(keep_by_task: dict[str, set[str]], matrix: list[str]) -> dict[tuple[str, str], np.ndarray]:
    """Compute E3 None/Full per-reader bounds restricted to the exact paired `keep_by_task` cohort."""
    e3_runs = config.Paths("E3").runs
    if not e3_runs.is_file():
        raise RuntimeError(f"Missing E3 bounds at {e3_runs}")
    lme_fp = server_lme_fingerprint()
    matrix_set = set(matrix)
    rows = []
    seen: set[tuple] = set()
    for row in io.read(e3_runs):
        t = row.get("task")
        cond = row.get("condition")
        if (
            t not in keep_by_task
            or cond not in ("none", "full")
            or row.get("instance_id") not in keep_by_task[t]
            or row.get("reader") not in matrix_set
            or row.get("writer") is not None
            or row.get("budget") is not None
            or row.get("sample", 0) != 0
        ):
            continue
        ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
        if not ok:
            raise RuntimeError(f"Invalid E3 bound row ({reason}): {t}/{row.get('instance_id')}/{row.get('reader')}")
        k = tuple(row[f] for f in RUN_KEY)
        if k in seen:
            raise RuntimeError(f"Duplicate E3 bound key {k}")
        seen.add(k)
        rows.append(row)

    expected = {
        (cond, t, iid, None, rd, None, 0)
        for t, iids in keep_by_task.items()
        for iid in iids
        for cond in ("none", "full")
        for rd in matrix
    }
    if seen != expected:
        raise RuntimeError(
            f"Incomplete or mismatched paired E3 bounds: missing={len(expected - seen)}, extra={len(seen - expected)}"
        )
    df = pd.DataFrame(rows)
    out: dict[tuple[str, str], np.ndarray] = {}
    for t in config.TASKS:
        for cond in ("none", "full"):
            sub = cells.sel(df, t, cond, exclude_lme_abs=True)
            out[(t, cond)] = sub.groupby("reader")["success"].mean().reindex(matrix).to_numpy()
    return out


def score_e7_paired(n_items: int | None = DEFAULT_TIER2_N_ITEMS) -> dict:
    """Score T13/T14/T15 and export paired `results/E7/glmm_input.csv` on the exact same `test[:n_items]` cohort."""
    validate_e7_complete(n_items)
    e7_paths = config.Paths("E7")
    med_runs_path = e7_paths.dir / "medium_from_e4_runs.jsonl"
    med_manifest_path = e7_paths.dir / "medium_seed_manifest.json"
    need_reseed = not med_runs_path.is_file() or not med_manifest_path.is_file()
    if not need_reseed:
        mdata = json.loads(med_manifest_path.read_text())
        if mdata.get("n_items") != n_items:
            need_reseed = True
    if need_reseed:
        seed_e7_medium_from_e4(n_items)

    M = config.model_group("matrix")
    LBL = config.TASK_LABEL
    NAME = dict(zip(M, MNAMES))
    keep_by_task = {t: {x.instance_id for x in selected_instances(t, n_items)} for t in config.TASKS}

    lme_fp = server_lme_fingerprint()
    med_rows = []
    actual_med_list = []
    for row in io.read(med_runs_path):
        ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
        if not ok:
            raise RuntimeError(f"Invalid row in {med_runs_path} ({reason}): {row.get('instance_id')}")
        med_rows.append(row)
        actual_med_list.append(tuple(row[k] for k in RUN_KEY))

    if len(actual_med_list) != len(set(actual_med_list)):
        raise RuntimeError(f"Duplicate run keys detected in {med_runs_path}")

    expected_med_keys = {
        ("default", t, iid, w, r, "medium", 0)
        for t, iids in keep_by_task.items()
        for iid in iids
        for w in M
        for r in M
    }
    actual_med_keys = set(actual_med_list)
    if actual_med_keys != expected_med_keys:
        raise RuntimeError(
            f"Mismatched E7 Medium seed keys in {med_runs_path}: "
            f"missing={len(expected_med_keys - actual_med_keys)}, extra={len(actual_med_keys - expected_med_keys)}"
        )

    df_med = pd.DataFrame(med_rows)
    df7 = cells.runs("E7")
    B = _paired_e3_bounds(keep_by_task, M)

    c13, c14, c15 = {}, {}, {}
    for t in config.TASKS:
        L = LBL[t]
        for lvl, df, cap in [("tight", df7, "Tight"), ("medium", df_med, "Medium"), ("loose", df7, "Loose")]:
            st = cells.matrix_stats(cells.sel(df, t, "default", lvl, exclude_lme_abs=True), M)
            c13[(L, f"Δ_self {cap} (pp) [95% CI]")] = mx.pct_ci(st["dself"], st["ci"], signed=True)
            hr_info = mx.handoff_retention_summary(st["S"], B[(t, "none")], B[(t, "full")], M)
            c13[(L, f"Mean HR {cap}")] = mx.num(hr_info["mean_hr"])

        # Cohort-aligned T14 & T15 using the exact same `df_med` cohort exported to `E7/glmm_input.csv`
        st_m = cells.matrix_stats(cells.sel(df_med, t, "default", "medium", exclude_lme_abs=True), M)
        diagE = st_m["per_reader"]
        for i, m in enumerate(M):
            c14[(NAME[m], f"Δ_self(r) {L} (pp)")] = mx.pp(diagE[i])
        small = [i for i, m in enumerate(M) if config.size(m) == "small"]
        large = [i for i, m in enumerate(M) if config.size(m) == "large"]
        c14[("Small readers, mean", f"Δ_self(r) {L} (pp)")] = mx.pp(diagE[small].mean())
        c14[("Large readers, mean", f"Δ_self(r) {L} (pp)")] = mx.pp(diagE[large].mean())

        meta = cells.inst_meta(t)
        d = cells.sel(df_med, t, "default", "medium").merge(meta, on="instance_id")
        key, groups = {
            "alfworld": ("cut", [("early", "Early cut (⅓)"), ("late", "Late cut (⅔)")]),
            "musique": ("hops", [(3, "3-hop"), (4, "4-hop")]),
            "longmemeval": (
                "group",
                [
                    (g, g)
                    for g in [
                        "Information extraction",
                        "Multi-session reasoning",
                        "Knowledge update",
                        "Temporal reasoning",
                        "Single-session preference",
                        "Abstention",
                    ]
                ],
            ),
        }[t]
        for val, lab in groups:
            dd = d[d[key] == val]
            if dd.empty:
                continue
            s = cells.matrix_stats(dd, M)
            c15[(f"{L} | {lab}", "Instances")] = str(s["n"])
            c15[(f"{L} | {lab}", "Mean success, all cells (%)")] = mx.pct(s["S"].mean())
            c15[(f"{L} | {lab}", "Δ_self (pp) [95% CI]")] = mx.pct_ci(s["dself"], s["ci"], signed=True)

    for i, m in enumerate(M):
        c14[(NAME[m], "Reader strength: mean Full success (%)")] = mx.pct(
            np.mean([B[(t, "full")][i] for t in config.TASKS])
        )
        c14[(NAME[m], "Mean Δ_self(r) (pp)")] = mx.pp(
            np.mean([cells.matrix_stats(cells.sel(df_med, t, "default", "medium", exclude_lme_abs=True), M)["per_reader"][i] for t in config.TASKS])
        )

    write_cells("T13", c13)
    write_cells("T14", c14)
    write_cells("T15", c15)

    paired = pd.concat([df_med[df_med["condition"] == "default"], df7[df7["condition"] == "default"]], ignore_index=True)
    meta_all = pd.concat([cells.inst_meta(t) for t in config.TASKS], ignore_index=True)
    cells.export_glmm(paired, e7_paths.dir / "glmm_input.csv", meta_all)
    return {
        "exp": "E7",
        "n_items": n_items,
        "cohort_counts": {t: len(v) for t, v in keep_by_task.items()},
        "glmm_rows": int(len(paired)),
        "t13_cells": len(c13),
        "t14_cells": len(c14),
        "t15_cells": len(c15),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="E7 Medium copy-seed (from E4) and cohort-aligned paired T13-T15 scorer.")
    ap.add_argument("--stage", choices=["seed", "score"], required=True)
    ap.add_argument(
        "--n-items",
        default=str(DEFAULT_TIER2_N_ITEMS),
        help=f"Instances per task (default {DEFAULT_TIER2_N_ITEMS} per C10, or 'full' for full test splits).",
    )
    args = ap.parse_args()
    n_items = parse_n_items(args.n_items)
    if args.stage == "seed":
        print(json.dumps(seed_e7_medium_from_e4(n_items), indent=2))
    else:
        print(json.dumps(score_e7_paired(n_items), indent=2))


if __name__ == "__main__":
    main()
