"""Standalone pre-flight helper for E15 (Model-Version Drift, T26):
1. --stage det --model {X2,X3}: runs the exact E0 200-pair determinism gate (>= 98%) for X2/X3
   (which checks.py skipped because X2/X3 are outside matrix M1-M6),
2. --stage seed: copy-seeds verified M1/M3 summaries (900) and M1/M3 x M1/M3 runs (1,800) for
   test[:150] from results/E4/ into results/E15/ (saving 50% writes + 25% reads cleanly).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, protocol, run
from idiolects.llm import Cache, LLM, pmap
from idiolects.schemas import RUN_KEY, SUMMARY_KEY, io
from scripts.tier1_common import default_server_runtime

E15_NEW_MODELS = ("X2", "X3")
E15_REUSED_MODELS = ("M1", "M3")


def run_e15_determinism(model: str, workers: int = 8) -> dict:
    """Run the exact E0 200-pair decoding determinism check for X2 or X3."""
    if model not in E15_NEW_MODELS:
        raise ValueError(f"Expected one of {E15_NEW_MODELS}, got {model!r}")
    out = config.RESULTS / "E0"
    out.mkdir(parents=True, exist_ok=True)
    with default_server_runtime():
        m = config.models()[model]
        rng = random.Random(13)
        prompts = [
            f"Summarize in one sentence: the agent opened drawer {rng.randint(1, 9)} and found a key {i}."
            for i in range(200)
        ]
        archive = os.environ.get("IDIOLECTS_DET_ARCHIVE")
        storage = {"dir": archive, "delete": False} if archive else {}
        with tempfile.TemporaryDirectory(prefix=f"e15_det_{model}_", **storage) as tmpdir:
            c1 = Cache(Path(tmpdir) / f"check_{model}_a.sqlite")
            c2 = Cache(Path(tmpdir) / f"check_{model}_b.sqlite")
            a, b = LLM(cache=c1), LLM(cache=c2)
            o1 = pmap(lambda p: a.chat(model, [{"role": "user", "content": p}], max_tokens=64), prompts, workers)
            o2 = pmap(lambda p: b.chat(model, [{"role": "user", "content": p}], max_tokens=64), prompts, workers)
        errs = [x for x in o1 + o2 if isinstance(x, Exception)]
        if errs:
            raise RuntimeError(f"{model}: failed determinism requests") from errs[0]
        rate = float(np.mean([x == y for x, y in zip(o1, o2)]))
        rec = {
            "model": model,
            "hf_id": m["hf_id"],
            "revision": m["revision"],
            "execution_id": m.get("execution_id"),
            "n_pairs": len(prompts),
            "identical": int(sum(x == y for x, y in zip(o1, o2))),
            "determinism": rate,
            "passed": bool(rate >= 0.98),
            "time": time.time(),
        }
    (out / f"model_{model}_det.json").write_text(json.dumps(rec, indent=2) + "\n")
    if rate < 0.98:
        raise RuntimeError(f"{model}: decoding determinism {rate:.1%} < 98% gate")
    return rec


def seed_e15_from_e4() -> dict:
    """Copy verified M1/M3 summaries (900) and M1/M3 x M1/M3 runs (1,800) for test[:150] from E4."""
    cfg = run.exp_cfg("E15")
    n_per_task = int(cfg["n_per_task"])
    e4_paths = config.Paths("E4")
    e5_paths = config.Paths("E15")
    e5_paths.dir.mkdir(parents=True, exist_ok=True)
    if not e4_paths.summaries.is_file() or not e4_paths.runs.is_file():
        raise RuntimeError("Missing E4 summaries/runs; complete E4 before seeding E15")

    reused = set(E15_REUSED_MODELS)
    keep_ids: dict[str, set[str]] = {}
    with default_server_runtime():
        for t in cfg["tasks"]:
            insts = run.instances(t, cfg["split"], "S", n_per_task)
            if len(insts) != n_per_task:
                raise RuntimeError(f"Expected {n_per_task} test instances for {t}, got {len(insts)}")
            keep_ids[t] = {x.instance_id for x in insts}
            # Lock E15 protocol manifests with server-runtime execution_ids before appending seeded rows.
            protocol.guard("E15", cfg, t, insts, None)

    expected_summs: dict[tuple, dict] = {}
    for row in io.read(e4_paths.summaries):
        t = row.get("task")
        if (
            t in keep_ids
            and row.get("instance_id") in keep_ids[t]
            and row.get("writer") in reused
            and row.get("budget") == "medium"
            and row.get("condition") == "default|-|S|words|t0.0"
            and row.get("sample", 0) == 0
            and protocol.matches_versions(row)
        ):
            k = tuple(row[f] for f in SUMMARY_KEY)
            if k in expected_summs:
                raise RuntimeError(f"Duplicate E4 source summary key for E15 seed: {k}")
            expected_summs[k] = dict(row, exp="E15")

    need_summs = len(cfg["tasks"]) * n_per_task * len(reused)
    if len(expected_summs) != need_summs:
        raise RuntimeError(f"Incomplete E4 M1/M3 summaries for E15 seed: got {len(expected_summs)}, expected {need_summs}")

    expected_runs: dict[tuple, dict] = {}
    for row in io.read(e4_paths.runs):
        t = row.get("task")
        if (
            t in keep_ids
            and row.get("instance_id") in keep_ids[t]
            and row.get("writer") in reused
            and row.get("reader") in reused
            and row.get("budget") == "medium"
            and row.get("condition") == "default"
            and row.get("sample", 0) == 0
            and row.get("success") is not None
            and protocol.matches_versions(row)
        ):
            k = tuple(row[f] for f in RUN_KEY)
            if k in expected_runs:
                raise RuntimeError(f"Duplicate E4 source run key for E15 seed: {k}")
            expected_runs[k] = dict(row, exp="E15")

    need_runs = len(cfg["tasks"]) * n_per_task * len(reused) * len(reused)
    if len(expected_runs) != need_runs:
        raise RuntimeError(f"Incomplete E4 M1/M3 runs for E15 seed: got {len(expected_runs)}, expected {need_runs}")

    with (e5_paths.dir / "seed.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing_s: dict[tuple, dict] = {}
        for r in io.read(e5_paths.summaries):
            k = tuple(r[f] for f in SUMMARY_KEY)
            if k in existing_s:
                raise RuntimeError(f"Duplicate existing E15 summary key: {k}")
            existing_s[k] = r
        added_s = 0
        for k, row in expected_summs.items():
            if k in existing_s:
                if existing_s[k] != row:
                    raise RuntimeError(f"Conflicting E15 seeded summary record for {k}")
                continue
            io.append(e5_paths.summaries, row)
            added_s += 1

        existing_r: dict[tuple, dict] = {}
        for r in io.read(e5_paths.runs):
            k = tuple(r[f] for f in RUN_KEY)
            if k in existing_r:
                raise RuntimeError(f"Duplicate existing E15 run key: {k}")
            existing_r[k] = r
        added_r = 0
        for k, row in expected_runs.items():
            if k in existing_r:
                if existing_r[k] != row:
                    raise RuntimeError(f"Conflicting E15 seeded run record for {k}")
                continue
            io.append(e5_paths.runs, row)
            added_r += 1

    report = {
        "n_per_task": n_per_task,
        "reused_models": list(E15_REUSED_MODELS),
        "summaries_seeded": len(expected_summs),
        "summaries_added": added_s,
        "runs_seeded": len(expected_runs),
        "runs_added": added_r,
    }
    (e5_paths.dir / "seed_manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="E15 pre-flight determinism check and E4 copy-seed helper.")
    ap.add_argument("--stage", choices=["det", "seed"], required=True)
    ap.add_argument("--model", choices=list(E15_NEW_MODELS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "det":
        if not args.model:
            ap.error("--stage det requires --model X2|X3")
        print(json.dumps(run_e15_determinism(args.model, workers=args.workers), indent=2))
    else:
        print(json.dumps(seed_e15_from_e4(), indent=2))


if __name__ == "__main__":
    main()
