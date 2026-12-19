"""Standalone reader-sharded runner for E12 cross-surprisal (T22, T23).

Runs one reader model per single-GPU idle_pool worker (avoiding analyses.py:345's 6-model loop),
executes a fail-fast 5-summary prompt_logprobs smoke check first, and gates --stage score on
E11/modernbert_confusion.json so mediation_input.csv always carries `dist` for glmm.R E12.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, protocol, surprisal
from idiolects.experiments import analyses
from idiolects.llm import LLM, pmap
from idiolects.schemas import io
from scripts.smoke_prompt_logprobs import run_smoke
from scripts.tier1_common import read_jsonl_resilient


def run_e12_reader(reader_id: str, workers: int = 8, skip_smoke: bool = False) -> int:
    matrix = config.model_group("matrix")
    if reader_id not in matrix:
        raise ValueError(f"Unknown matrix reader {reader_id!r}; expected one of {matrix}")
    out = config.RESULTS / "E12" / "xsur.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = out.parent / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"xsur_{reader_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not skip_smoke:
            smoke = run_smoke(reader_id, n=5)
            print(f"[E12 {reader_id}] smoke OK (mean_xsur={smoke['mean_xsur']:.3f})", flush=True)
        llm = LLM()
        sm = [
            r for r in io.read(config.Paths("E4").summaries)
            if r.get("budget") == "medium"
            and r.get("condition") == analyses.SC_DEFAULT
            and r.get("writer") in set(matrix)
            and protocol.matches_versions(r)
        ]
        if not sm:
            raise RuntimeError("No version-verified E4 Medium summaries found for E12")
        done = {
            (r["task"], r["instance_id"], r["writer"], r["reader"])
            for r in read_jsonl_resilient(out)
            if protocol.matches_versions(r)
        }
        jobs = [s for s in sm if (s["task"], s["instance_id"], s["writer"], reader_id) not in done]
        print(f"[E12 {reader_id}] scoring {len(jobs)} summaries (already done: {len(sm) - len(jobs)})", flush=True)
        if not jobs:
            return 0

        def do(s):
            val = surprisal.xsur(llm, reader_id, s["text"])
            io.append(out, {
                "task": s["task"],
                "instance_id": s["instance_id"],
                "writer": s["writer"],
                "reader": reader_id,
                "xsur": val,
                "component_versions": protocol.component_versions(s["task"]),
            })

        analyses._check_pmap(pmap(do, jobs, workers, f"E12 {reader_id}"), f"E12 {reader_id}")
        return len(jobs)


def score_e12_gated() -> None:
    conf_p = config.RESULTS / "E11" / "modernbert_confusion.json"
    if not conf_p.is_file():
        raise RuntimeError(
            f"Refusing to score E12 before E11 ModernBERT completes: missing {conf_p} "
            "(required for `dist` column in mediation_input.csv / glmm.R E12)"
        )
    analyses.E12(stage="score")


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone reader-sharded E12 XSUR runner.")
    ap.add_argument("--stage", choices=["logprobs", "score"], default="logprobs")
    ap.add_argument("--reader", choices=config.model_group("matrix"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args()
    if args.stage == "logprobs":
        if not args.reader:
            ap.error("--stage logprobs requires --reader")
        n = run_e12_reader(args.reader, workers=args.workers, skip_smoke=args.skip_smoke)
        print(json.dumps({"stage": "logprobs", "reader": args.reader, "scored": n}))
    else:
        score_e12_gated()


if __name__ == "__main__":
    main()
