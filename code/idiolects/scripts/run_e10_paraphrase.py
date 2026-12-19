"""Standalone single-model E10 helper: E0 determinism pre-flight, E4-fed paraphrasing, KFR gate, and paired T19 scorer.

Resolves BLOCKER 1 from `tier2_readiness.md` and `#243` review gates:
1. `--stage det --model {P1,P2}`: runs the exact E0 200-pair greedy decoding determinism gate
   (>= 98%), writing `results/E0/model_{P1,P2}_det.json` with `revision`, `execution_id`, & `max_num_seqs`.
2. `--stage paraphrase --model {P1,P2} --task <task> [--n-items 150|full]`: reads verified Medium
   summaries from `results/E4/summaries.jsonl`, calls `idiolects.paraphrase.paraphrase()` under
   C3 budget enforcement (single model per GPU, zero dual-model deadlock), stamps `Summary` +
   `component_versions` (preserving `first_try_ok` from the original writer summary per `writer.py:172`),
   locks `protocol.guard("E10", ...)` identically to `idiolects.run --exp E10 --stage read [--limit N]`,
   and appends idempotently to `results/E10/summaries.jsonl`.
3. `--stage score [--conditions para_P1 [para_P2]] [--n-items 150|full]`: validates versioned,
   finite, judged E10 runs (with LME judge fingerprint), enforces the preregistered `KFR drop <= 3 pp`
   gate (`prereg_v1.md:42`) on primary non-`_abs` instances, pairs Original (`E4`) on the EXACT same
   `test[:n_items]` instances, skips absent arms cleanly (never scoring an empty arm), and writes `T19`
   plus `results/E10/e10_score_summary.json`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, metrics as mx, paraphrase as P, protocol, run
from idiolects.conditions import Condition
from idiolects.experiments import cells
from idiolects.llm import LLM, pmap
from idiolects.schemas import RUN_KEY, SUMMARY_KEY, Summary, io
from idiolects.tables import write_cells
from idiolects.textutil import count_words
from scripts.tier2_common import (
    DEFAULT_TIER2_N_ITEMS,
    default_server_runtime,
    parse_n_items,
    run_model_determinism,
    selected_instance_ids,
    selected_instances,
    server_lme_fingerprint,
    validate_run_row,
)

E10_PARAPHRASERS = ("P1", "P2")
E10_CONDITIONS = ("para_P1", "para_P2")
E10_CONDITION_BY_MODEL = {"P1": "para_P1", "P2": "para_P2"}
E10_COND_META = {
    "para_P1": ("Paraphrased by P1", "default|P1|S|words|t0.0"),
    "para_P2": ("Paraphrased by P2", "default|P2|S|words|t0.0"),
}
KFR_MAX_DROP_PP = 3.0


def run_e10_determinism(model: str, workers: int = 8, max_num_seqs: int | None = None) -> dict:
    """Run the exact E0 200-pair >= 98% determinism gate for P1 or P2."""
    return run_model_determinism(
        model,
        allowed_models=E10_PARAPHRASERS,
        workers=workers,
        max_num_seqs=max_num_seqs,
        prefix="e10_det",
    )


def run_e10_paraphrase_shard(
    model: str,
    task_name: str,
    *,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    workers: int = 8,
) -> dict:
    """Paraphrase verified E4 Medium summaries for `(task_name, all 6 matrix writers)` using `model`."""
    if model not in E10_PARAPHRASERS:
        raise ValueError(f"Expected paraphraser in {E10_PARAPHRASERS}, got {model!r}")
    if task_name not in config.TASKS:
        raise ValueError(f"Unknown task {task_name!r}")

    e4_summ_path = config.Paths("E4").summaries
    if not e4_summ_path.is_file():
        raise RuntimeError(f"Missing E4 summaries at {e4_summ_path}; complete E4 before running E10 paraphrase")

    cond_name = E10_CONDITION_BY_MODEL[model]
    cond = Condition.make(cond_name, {"transform": model})
    matrix = config.model_group("matrix")
    matrix_set = set(matrix)
    budget_words = config.budget_words(task_name, "medium")

    with default_server_runtime():
        cfg = run.exp_cfg("E10")
        insts = selected_instances(task_name, n_items, split=cfg["split"], source="S")
        keep_ids = {x.instance_id for x in insts}
        # Lock exact E10 manifest matching `idiolects.run --exp E10 --stage read [--limit n_items]`
        protocol.guard("E10", cfg, task_name, insts, n_items)

        sources: dict[tuple[str, str], dict] = {}
        for row in io.read(e4_summ_path):
            if (
                row.get("task") == task_name
                and row.get("condition") == "default|-|S|words|t0.0"
                and row.get("budget") == "medium"
                and row.get("writer") in matrix_set
                and row.get("instance_id") in keep_ids
                and row.get("sample", 0) == 0
                and protocol.matches_versions(row)
            ):
                src_key = (row["instance_id"], row["writer"])
                if src_key in sources:
                    raise RuntimeError(f"Duplicate E4 source summary for {task_name}/{src_key}")
                sources[src_key] = row

        need = len(insts) * len(matrix)
        if len(sources) != need:
            raise RuntimeError(
                f"Incomplete E4 Medium summaries for E10/{task_name}: got {len(sources)}, expected {need}"
            )

        paths = config.Paths("E10")
        lock_dir = paths.dir / "writer_locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        versions = protocol.component_versions(task_name)

        with (lock_dir / f"{task_name}_{model}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            done = run._done_keys(paths.summaries, SUMMARY_KEY)
            jobs = []
            for inst in insts:
                for w in matrix:
                    skey = (cond.summary_condition, task_name, inst.instance_id, w, "medium", 0)
                    if skey not in done:
                        jobs.append(sources[(inst.instance_id, w)])

            llm = LLM()

            def do(src: dict) -> None:
                para_text, _raw_para, _para_first_ok, tr_para = P.paraphrase(
                    llm,
                    model,
                    src["text"],
                    budget_words,
                    unit="words",
                    temperature=0.0,
                    sample=0,
                )
                rec = Summary(
                    exp="E10",
                    condition=cond.summary_condition,
                    task=task_name,
                    instance_id=src["instance_id"],
                    writer=src["writer"],
                    budget="medium",
                    budget_words=budget_words,
                    text=para_text,
                    raw_text=src["text"],
                    n_words=count_words(para_text),
                    # Preserve original writer's first_try_ok per writer.py:172
                    first_try_ok=bool(src.get("first_try_ok", True)),
                    truncated=bool(src.get("truncated")) or bool(tr_para),
                    transform=model,
                    sample=0,
                )
                io.append(paths.summaries, run._stamp_record(rec, versions))

            errs = [e for e in pmap(do, jobs, workers, f"E10 paraphrase {task_name}/{model}") if isinstance(e, Exception)]
            if errs:
                raise RuntimeError(
                    f"{len(errs)} E10 paraphrase jobs failed for {task_name}/{model}; rerun shard to resume"
                ) from errs[0]

    return {
        "exp": "E10",
        "model": model,
        "condition": cond.summary_condition,
        "task": task_name,
        "n_items": len(insts),
        "expected_total": need,
        "newly_written": len(jobs),
        "already_done": need - len(jobs),
    }


def check_e10_kfr_gate(
    *,
    conditions: tuple[str, ...] | list[str] = E10_CONDITIONS,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    max_drop_pp: float = KFR_MAX_DROP_PP,
    results_dir: Path | None = None,
) -> dict:
    """Evaluate prereg_v1.md §2 KFR gate (|KFR_para - KFR_orig| <= 3.0 pp) with exact unique key sets."""
    res = config.RESULTS if results_dir is None else results_dir
    content_path = res / "E9" / "content.jsonl"
    if not content_path.is_file():
        raise RuntimeError(f"Missing E9 content evaluations at {content_path}; run E10 --stage kfr first")
    rows = [r for r in io.read(content_path) if protocol.matches_versions(r)]
    if not rows:
        raise RuntimeError(f"No versioned E9 content rows in {content_path}")

    key_fields = ("condition", "task", "instance_id", "writer", "budget")
    by_key: dict[tuple, dict] = {}
    for r in rows:
        k = tuple(r.get(f) for f in key_fields)
        if k in by_key:
            raise RuntimeError(f"Duplicate E9 content key in {content_path}: {k}")
        by_key[k] = r

    matrix = config.model_group("matrix")
    checks: dict[str, dict] = {}
    failures: list[str] = []
    for t in config.TASKS:
        iids = selected_instance_ids(t, n_items)
        prim_iids = [iid for iid in iids if not (t == "longmemeval" and iid.endswith("_abs"))]
        orig_expected = {("default|-|S|words|t0.0", t, iid, w, "medium") for iid in prim_iids for w in matrix}
        orig_missing = orig_expected - set(by_key)
        if orig_missing:
            raise RuntimeError(
                f"Incomplete E9 original KFR keys for {t}: missing {len(orig_missing)}/{len(orig_expected)}"
            )
        orig_vals = [float(by_key[k]["kfr"]) for k in orig_expected if by_key[k].get("kfr") is not None]
        if not orig_vals:
            raise RuntimeError(f"No non-null E9 original KFR values for {t}")
        orig_kfr = float(sum(orig_vals) / len(orig_vals)) * 100.0
        for cond in conditions:
            _, scond = E10_COND_META[cond]
            para_expected = {(scond, t, iid, w, "medium") for iid in prim_iids for w in matrix}
            para_missing = para_expected - set(by_key)
            if para_missing:
                raise RuntimeError(
                    f"Incomplete E9 paraphrased KFR keys for {t}/{cond}: missing {len(para_missing)}/{len(para_expected)}; "
                    f"run E10 --stage kfr first"
                )
            para_vals = [float(by_key[k]["kfr"]) for k in para_expected if by_key[k].get("kfr") is not None]
            if not para_vals:
                raise RuntimeError(f"No non-null E9 paraphrased KFR values for {t}/{cond}")
            para_kfr = float(sum(para_vals) / len(para_vals)) * 100.0
            diff_pp = para_kfr - orig_kfr
            abs_diff_pp = abs(diff_pp)
            passed = bool(abs_diff_pp <= max_drop_pp + 1e-9)
            key = f"{t}|{cond}"
            checks[key] = {
                "kfr_orig_pct": round(orig_kfr, 2),
                "kfr_para_pct": round(para_kfr, 2),
                "kfr_diff_pp": round(diff_pp, 2),
                "kfr_abs_diff_pp": round(abs_diff_pp, 2),
                "kfr_drop_pp": round(orig_kfr - para_kfr, 2),
                "passed": passed,
            }
            if not passed:
                failures.append(f"{key} (|diff| {abs_diff_pp:.2f} pp > {max_drop_pp:.1f} pp)")
    return {"max_abs_diff_pp": max_drop_pp, "all_passed": len(failures) == 0, "failures": failures, "checks": checks}


def validate_e10_complete(
    *,
    conditions: tuple[str, ...] | list[str] = E10_CONDITIONS,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    results_dir: Path | None = None,
) -> dict:
    """Validate exact versioned, finite, judged E10 runs for `conditions` on `test[:n_items]`."""
    selected = tuple(conditions)
    for c in selected:
        if c not in E10_COND_META:
            raise ValueError(f"Unknown E10 condition {c!r}")
    res = config.RESULTS if results_dir is None else results_dir
    e10_dir = res / "E10"
    runs_path = e10_dir / "runs.jsonl"
    if not runs_path.is_file():
        raise RuntimeError(f"Missing E10 runs at {runs_path}")
    matrix = config.model_group("matrix")
    expected: set[tuple] = set()
    for t in config.TASKS:
        manifest = e10_dir / f"protocol_{t}.json"
        if not manifest.is_file():
            raise RuntimeError(f"Missing E10 protocol manifest {manifest}")
        mdata = json.loads(manifest.read_text())
        if mdata.get("smoke_limit") != n_items:
            raise RuntimeError(
                f"E10 manifest smoke_limit mismatch for {t}: got {mdata.get('smoke_limit')!r}, expected {n_items!r}"
            )
        if mdata.get("component_versions") != protocol.component_versions(t):
            raise RuntimeError(f"Outdated component_versions in {manifest}")
        for iid in selected_instance_ids(t, n_items):
            for cond in selected:
                for w in matrix:
                    for r in matrix:
                        expected.add((cond, t, iid, w, r, "medium", 0))

    lme_fp = server_lme_fingerprint()
    actual_list = []
    for row in io.read(runs_path):
        if row.get("condition") not in selected:
            continue
        ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
        if not ok:
            raise RuntimeError(
                f"Invalid E10 run ({reason}): task={row.get('task')} cond={row.get('condition')} id={row.get('instance_id')}"
            )
        actual_list.append(tuple(row[k] for k in RUN_KEY))
    if len(actual_list) != len(set(actual_list)):
        raise RuntimeError("Duplicate run keys detected in results/E10/runs.jsonl")
    missing = expected - set(actual_list)
    extra = set(actual_list) - expected
    if missing or extra:
        raise RuntimeError(
            f"Incomplete or mismatched E10 runs for {selected}: missing={len(missing)}, unexpected={len(extra)} "
            f"(expected {len(expected)})"
        )
    return {"exp": "E10", "conditions": list(selected), "n_items": n_items, "verified_runs": len(expected)}


def score_e10_paired(
    *,
    conditions: tuple[str, ...] | list[str] = E10_CONDITIONS,
    n_items: int | None = DEFAULT_TIER2_N_ITEMS,
    enforce_kfr_gate: bool = True,
    max_kfr_drop_pp: float = KFR_MAX_DROP_PP,
    results_dir: Path | None = None,
) -> dict:
    """Paired T19 scorer for E10 on `test[:n_items]`: pairs E4 Original on exact same IDs & skips absent arms."""
    selected = tuple(conditions)
    res = config.RESULTS if results_dir is None else results_dir
    prev_res = config.RESULTS
    try:
        config.RESULTS = res
        validate_e10_complete(conditions=selected, n_items=n_items, results_dir=res)
        kfr_report = None
        if enforce_kfr_gate or (res / "E9" / "content.jsonl").is_file():
            kfr_report = check_e10_kfr_gate(
                conditions=selected,
                n_items=n_items,
                max_drop_pp=max_kfr_drop_pp,
                results_dir=res,
            )
            if enforce_kfr_gate and not kfr_report["all_passed"]:
                raise RuntimeError(
                    f"E10 KFR gate FAILED (prereg_v1.md within +/-{max_kfr_drop_pp:.1f} pp): {kfr_report['failures']}"
                )

        M = config.model_group("matrix")
        matrix_set = set(M)
        LBL = config.TASK_LABEL
        lme_fp = server_lme_fingerprint()
        keep_by_task = {t: set(selected_instance_ids(t, n_items)) for t in config.TASKS}

        # Load verified E4 Original runs strictly paired on keep_by_task (exact key set)
        e4_expected = {
            ("default", t, iid, w, r, "medium", 0)
            for t, iids in keep_by_task.items()
            for iid in iids
            for w in M
            for r in M
        }
        e4_rows = []
        e4_keys = []
        for row in io.read(config.Paths("E4").runs):
            t = row.get("task")
            if (
                t in keep_by_task
                and row.get("condition") == "default"
                and row.get("budget") == "medium"
                and row.get("writer") in matrix_set
                and row.get("reader") in matrix_set
                and row.get("sample", 0) == 0
                and row.get("instance_id") in keep_by_task[t]
            ):
                ok, reason = validate_run_row(row, require_judged=True, lme_fp=lme_fp)
                if not ok:
                    raise RuntimeError(f"Invalid paired E4 run ({reason}): {t}/{row.get('instance_id')}")
                e4_rows.append(row)
                e4_keys.append(tuple(row[k] for k in RUN_KEY))
        if len(e4_keys) != len(set(e4_keys)):
            raise RuntimeError("Duplicate E4 run keys in paired subset")
        e4_key_set = set(e4_keys)
        if e4_key_set != e4_expected:
            raise RuntimeError(
                f"Incomplete or mismatched paired E4 Original runs: "
                f"missing={len(e4_expected - e4_key_set)}, extra={len(e4_key_set - e4_expected)}"
            )

        df4_paired = pd.DataFrame(e4_rows)
        df10 = cells.runs("E10")
        e9_path = res / "E9" / "content.jsonl"
        if e9_path.is_file():
            ver_content = [r for r in io.read(e9_path) if protocol.matches_versions(r)]
            content = cells.primary_lme(pd.DataFrame(ver_content)) if ver_content else pd.DataFrame()
        else:
            content = pd.DataFrame()
        attr_path = res / "E11" / "attribution_by_condition.json"
        attr = json.loads(attr_path.read_text()) if attr_path.is_file() else {}

        c = {}
        for t in config.TASKS:
            L = LBL[t]
            base = cells.matrix_stats(cells.sel(df4_paired, t, "default", "medium", exclude_lme_abs=True), M)
            arms = [("default", "Original", df4_paired, "default|-|S|words|t0.0")]
            for cond in selected:
                lab, scond = E10_COND_META[cond]
                arms.append((cond, lab, df10, scond))
            for cond, lab, df, scond in arms:
                st = base if cond == "default" else cells.matrix_stats(
                    cells.sel(df, t, cond, "medium", exclude_lme_abs=True), M
                )
                k = f"{L} | {lab}"
                c[(k, "Mean success, all cells (%)")] = mx.pct(st["S"].mean())
                c[(k, "Diagonal mean (%)")] = mx.pct(st["groups"]["self"])
                c[(k, "Δ_self (pp) [95% CI]")] = mx.pct_ci(st["dself"], st["ci"], signed=True)
                c[(k, "Permutation p")] = mx.pval(st["p"])
                if not content.empty:
                    arm_ids = set(st["insts"])
                    cc = content[
                        (content["task"] == t)
                        & (content["condition"] == scond)
                        & (content["budget"] == "medium")
                        & (content["writer"].isin(M))
                        & (content["instance_id"].isin(arm_ids))
                    ]
                    c[(k, "KFR (%)")] = mx.pct(cc["kfr"].mean()) if len(cc) else ""
                if f"{t}|{scond}" in attr:
                    c[(k, "Writer attribution accuracy (%)")] = mx.pct(attr[f"{t}|{scond}"])
                if cond != "default":
                    c[(k, "Δ_self kept (% of original)")] = f"{100 * st['dself'] / base['dself']:.0f}" if base["dself"] else "—"

        write_cells("T19", c)
        summary = {
            "exp": "E10",
            "conditions_scored": list(selected),
            "n_items": n_items,
            "t19_cells": len(c),
            "kfr_gate": kfr_report,
        }
        (config.Paths("E10").dir / "e10_score_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        return summary
    finally:
        config.RESULTS = prev_res


def main() -> None:
    ap = argparse.ArgumentParser(description="E10 single-model det pre-flight, E4-fed paraphraser, and paired T19 scorer.")
    ap.add_argument("--stage", choices=["det", "paraphrase", "score"], required=True)
    ap.add_argument("--model", choices=list(E10_PARAPHRASERS), default=None)
    ap.add_argument("--task", choices=list(config.TASKS), default=None)
    ap.add_argument("--conditions", nargs="+", choices=list(E10_CONDITIONS), default=list(E10_CONDITIONS))
    ap.add_argument(
        "--n-items",
        default=str(DEFAULT_TIER2_N_ITEMS),
        help=f"Instances per task (default {DEFAULT_TIER2_N_ITEMS} per C10, or 'full' for full splits).",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--no-kfr-gate", action="store_true", help="Do not fail score stage on KFR drop > 3 pp.")
    args = ap.parse_args()

    if args.stage == "det":
        if not args.model:
            ap.error("--stage det requires --model P1|P2")
        print(json.dumps(run_e10_determinism(args.model, workers=args.workers, max_num_seqs=args.max_num_seqs), indent=2))
    elif args.stage == "paraphrase":
        if not args.model or not args.task:
            ap.error("--stage paraphrase requires --model and --task")
        n_items = parse_n_items(args.n_items)
        print(
            json.dumps(
                run_e10_paraphrase_shard(args.model, args.task, n_items=n_items, workers=args.workers),
                indent=2,
            )
        )
    else:
        n_items = parse_n_items(args.n_items)
        print(
            json.dumps(
                score_e10_paired(
                    conditions=args.conditions,
                    n_items=n_items,
                    enforce_kfr_gate=not args.no_kfr_gate,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
