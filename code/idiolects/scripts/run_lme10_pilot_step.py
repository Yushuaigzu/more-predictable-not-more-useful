"""Self-contained runner for the E2 LongMemEval pilot rerun (LME-10 / C16 LongMemEval_Oracle).

Stages:
  write_and_bounds  Write 180 dev summaries (3 budgets x 60) + read None/Full bounds for one model.
  read_default      Read all 3 writers x 3 budgets x 60 dev summaries for one reader (after all writes).
  judge_and_score   Judge all 1,980 LME responses with J, export glmm_input.csv, and write summary JSON.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiolects import config, metrics as mx, protocol, run
from idiolects.experiments import cells
from idiolects.schemas import RUN_KEY, io
from idiolects.tasks import longmemeval


def _expected_lme_run_keys() -> set[tuple]:
    cfg = run.exp_cfg("E2")
    insts = run.instances("longmemeval", cfg["split"])
    expected = set()
    for cond in cfg["conditions"]:
        for inst in insts:
            for r in cfg["readers"]:
                if cond.bound:
                    expected.add((cond.name, "longmemeval", inst.instance_id, None, r, None, 0))
                else:
                    for w in cfg["writers"]:
                        for b in cfg["budgets"]:
                            for s in range(cond.n_samples):
                                expected.add((cond.name, "longmemeval", inst.instance_id, w, r, b, s))
    return expected


def summarize_lme10() -> dict:
    """Compute primary (non-abstention) T02/T03 metrics, truncation stats, and C4 secondary abstention.

    Strictly verifies component_versions and complete key coverage on all LME runs before writing
    outputs or updating glmm_input.csv, so stale or partial pilot subsets can never overwrite complete rows.
    """
    exp_dir = config.Paths("E2").dir
    expected_versions = protocol.component_versions("longmemeval")
    variant = str(expected_versions.get("lme_variant", getattr(longmemeval, "LME_VARIANT", "v1")))
    is_oracle = variant.startswith("lme_oracle")
    raw_runs = [r for r in io.read(config.Paths("E2").runs) if r.get("task") == "longmemeval"]
    raw_sums = [s for s in io.read(config.Paths("E2").summaries) if s.get("task") == "longmemeval"]

    bad_runs = [r for r in raw_runs if not protocol.matches_versions(r, expected_versions)]
    if bad_runs:
        raise RuntimeError(
            f"{len(bad_runs)} LME runs have outdated/missing component_versions (expected {expected_versions})"
        )
    bad_sums = [s for s in raw_sums if not protocol.matches_versions(s, expected_versions)]
    if bad_sums:
        raise RuntimeError(
            f"{len(bad_sums)} LME summaries have outdated/missing component_versions (expected {expected_versions})"
        )
    expected_keys = _expected_lme_run_keys()
    actual_keys = [tuple(r.get(k) for k in RUN_KEY) for r in raw_runs]
    if len(actual_keys) != len(set(actual_keys)):
        raise RuntimeError("Duplicate LME run keys found in runs.jsonl")
    missing = expected_keys - set(actual_keys)
    unexpected = set(actual_keys) - expected_keys
    if missing or unexpected:
        raise RuntimeError(
            f"Incomplete LME pilot runs ({variant}): missing {len(missing)}, unexpected {len(unexpected)} (expected {len(expected_keys)})"
        )
    unscored = [r for r in raw_runs if r.get("success") is None]
    if unscored:
        raise RuntimeError(f"{len(unscored)} LME runs are still unscored; run judge stage first")

    df = pd.DataFrame(raw_runs)
    sm = pd.DataFrame(raw_sums) if raw_sums else pd.DataFrame()

    ids = config.model_group("pilot")
    sec = cells.write_lme_abstention_secondary(df, "E2")

    # Export LME GLMM input safely: write dedicated LME file and merge (preserving any other tasks) into glmm_input.csv
    meta = cells.inst_meta("longmemeval", "dev")
    lme_glmm_name = "glmm_input_lme_oracle.csv" if is_oracle else "glmm_input_lme10.csv"
    lme_glmm_path = exp_dir / lme_glmm_name
    cells.export_glmm(df[df["condition"] == "default"], lme_glmm_path, meta)
    shared_glmm = exp_dir / "glmm_input.csv"
    lme_df = pd.read_csv(lme_glmm_path)
    if shared_glmm.is_file():
        existing = pd.read_csv(shared_glmm)
        other = existing[existing["task"] != "longmemeval"]
        pd.concat([other, lme_df], ignore_index=True).to_csv(shared_glmm, index=False)
    else:
        lme_df.to_csv(shared_glmm, index=False)

    df_prim = cells.primary_lme(df)
    none_s = df_prim[df_prim["condition"] == "none"].groupby("reader")["success"].mean().reindex(ids)
    full_s = df_prim[df_prim["condition"] == "full"].groupby("reader")["success"].mean().reindex(ids)

    budgets_out = {}
    for b in ["tight", "medium", "loose"]:
        sub = df_prim[(df_prim["condition"] == "default") & (df_prim["budget"] == b)]
        st = cells.matrix_stats(sub, ids)
        S = st["S"]
        hr_sum = mx.handoff_retention_summary(S, none_s.to_numpy(), full_s.to_numpy(), readers=ids)
        med_hr = hr_sum["median_reader_hr"]
        budgets_out[b] = {
            "matrix_pct": {w: {r: round(100.0 * float(S[i, j]), 2) for j, r in enumerate(ids)} for i, w in enumerate(ids)},
            "mean_pct": round(100.0 * float(S.mean()), 2),
            "delta_self_pp": round(100.0 * float(st["dself"]), 2),
            "per_reader_delta_self_pp": {r: round(100.0 * float(st["per_reader"][j]), 2) for j, r in enumerate(ids)},
            "median_hr": None if not np.isfinite(med_hr) else round(float(med_hr), 3),
            "hr_by_reader": {r: (None if v is None else round(float(v), 3)) for r, v in hr_sum["per_reader_hr"].items()},
            "invalid_hr_readers": hr_sum["invalid_readers"],
            "n_primary_instances": int(st["n"]),
        }

    trunc_out = {}
    if not sm.empty:
        for b, grp in sm.groupby("budget"):
            trunc_out[str(b)] = {
                "all_truncated_pct": round(100.0 * float(grp["truncated"].mean()), 2),
                "all_first_try_ok_pct": round(100.0 * float(grp["first_try_ok"].mean()), 2),
                "by_writer": {
                    str(w): {
                        "truncated_pct": round(100.0 * float(g["truncated"].mean()), 2),
                        "first_try_ok_pct": round(100.0 * float(g["first_try_ok"].mean()), 2),
                        "mean_words": round(float(g["n_words"].mean()), 1),
                    }
                    for w, g in grp.groupby("writer")
                },
            }

    full_clipped = int(sum(bool((r.get("meta") or {}).get("full_history_truncated")) for r in io.read(config.Paths("E2").runs) if r["task"] == "longmemeval" and r["condition"] == "full"))

    out = {
        "task": "longmemeval",
        "lme_variant": variant,
        "writer_version": expected_versions.get("writer_version"),
        "design": f"Official LongMemEval_Oracle ({variant}, C16)" if is_oracle else f"Bounded-Haystack LongMemEval ({variant})",
        "n_primary_qa_instances": int(df_prim["instance_id"].nunique()),
        "n_abstention_excluded": int(sec["n_instances"]),
        "full_clipped_runs": full_clipped,
        "bounds_primary_pct": {
            "none": {r: round(100.0 * float(none_s[r]), 2) for r in ids},
            "full": {r: round(100.0 * float(full_s[r]), 2) for r in ids},
        },
        "budgets_primary": budgets_out,
        "truncation": trunc_out,
        "abstention_secondary": sec,
    }
    summary_name = "lme_oracle_summary.json" if is_oracle else "lme10_summary.json"
    (exp_dir / summary_name).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["write_and_bounds", "read_default", "judge_and_score"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if a.stage == "write_and_bounds":
        if not a.model:
            ap.error("--model is required for write_and_bounds")
        os.environ["IDIOLECTS_DEFER_JUDGE"] = "1"
        run.stage_write("E2", None, "longmemeval", a.workers, only_model=a.model, only_condition="default")
        run.stage_read("E2", None, "longmemeval", a.workers, only_model=a.model, only_condition="none")
        run.stage_read("E2", None, "longmemeval", a.workers, only_model=a.model, only_condition="full")
    elif a.stage == "read_default":
        if not a.model:
            ap.error("--model is required for read_default")
        os.environ["IDIOLECTS_DEFER_JUDGE"] = "1"
        run.stage_read("E2", None, "longmemeval", a.workers, only_model=a.model, only_condition="default")
    elif a.stage == "judge_and_score":
        run.stage_judge("E2", None, a.workers)
        summary = summarize_lme10()
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
