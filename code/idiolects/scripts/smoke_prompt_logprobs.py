"""Pre-flight live vLLM prompt_logprobs smoke test for E12 across M1-M6 (incl. M3 Tekken & M6 Gemma-3)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, protocol, surprisal
from idiolects.llm import Cache, LLM
from idiolects.schemas import io

FALLBACK_SUMMARIES = [
    "Goal: put a clean apple in fridge 1. Checked countertop 1 and found apple 1. Cleaned it at sinkbasin 1. Next: go to fridge 1.",
    "Sub-question 1: Antonio Vivaldi was born in Venice. Already read passage 'Antonio Vivaldi'. Next: search plague occurrences in Venice.",
    "User prefers quiet coffee shops in Seattle and started a new cycling routine on 2023-05-12.",
    "Holding watch 1 from drawer 5. Safe 1 is closed. Need to go to safe 1, open it, and move watch 1 to safe 1.",
    "Passage 'Helvetia, Arizona' states Helvetia is in Pima County. Need city in Pima County and its wettest year.",
]


def _pick_samples(n: int) -> list[dict]:
    samples: list[dict] = []
    for exp_name in ("E4", "E2"):
        p = config.Paths(exp_name).summaries
        if not p.is_file():
            continue
        rows = [
            r for r in io.read(p)
            if r.get("budget") == "medium" and (r.get("text") or "").strip()
            and (exp_name != "E4" or protocol.matches_versions(r))
        ]
        if not rows:
            continue
        for t in config.TASKS:
            for r in rows:
                if r.get("task") == t and len(samples) < n:
                    samples.append({
                        "origin": exp_name,
                        "task": t,
                        "instance_id": r["instance_id"],
                        "writer": r["writer"],
                        "text": r["text"],
                    })
                    break
        for r in rows:
            if len(samples) >= n:
                break
            if not any(s["instance_id"] == r["instance_id"] and s["writer"] == r["writer"] for s in samples):
                samples.append({
                    "origin": exp_name,
                    "task": r["task"],
                    "instance_id": r["instance_id"],
                    "writer": r["writer"],
                    "text": r["text"],
                })
        if samples:
            break
    while len(samples) < n:
        idx = len(samples)
        samples.append({
            "origin": "fallback",
            "task": "synthetic",
            "instance_id": f"smoke-{idx}",
            "writer": "synthetic",
            "text": FALLBACK_SUMMARIES[idx % len(FALLBACK_SUMMARIES)],
        })
    return samples[:n]


def run_smoke(model: str, n: int = 5, llm: LLM | None = None) -> dict:
    if model not in config.models():
        raise ValueError(f"Unknown model {model!r}")
    samples = _pick_samples(n)
    results = []
    if llm is None:
        # Use a fresh temporary SQLite cache so live prompt_logprobs cannot pass from stale cache entries.
        with tempfile.TemporaryDirectory(prefix=f"plp_smoke_{model}_") as tmpdir:
            client = LLM(cache=Cache(Path(tmpdir) / f"smoke_{model}.sqlite"))
            for s in samples:
                val = surprisal.xsur(client, model, s["text"])
                if not (isinstance(val, float) and math.isfinite(val) and val > 0):
                    raise RuntimeError(f"Invalid XSUR value {val!r} for {model} on {s['instance_id']}")
                results.append({
                    "origin": s["origin"],
                    "task": s["task"],
                    "instance_id": s["instance_id"],
                    "writer": s["writer"],
                    "xsur": float(val),
                })
    else:
        for s in samples:
            val = surprisal.xsur(llm, model, s["text"])
            if not (isinstance(val, float) and math.isfinite(val) and val > 0):
                raise RuntimeError(f"Invalid XSUR value {val!r} for {model} on {s['instance_id']}")
            results.append({
                "origin": s["origin"],
                "task": s["task"],
                "instance_id": s["instance_id"],
                "writer": s["writer"],
                "xsur": float(val),
            })
    m = config.models()[model]
    report = {
        "model": model,
        "hf_id": m["hf_id"],
        "revision": m["revision"],
        "execution_id": m.get("execution_id"),
        "n_checked": len(results),
        "all_ok": len(results) == n,
        "mean_xsur": sum(r["xsur"] for r in results) / len(results),
        "results": results,
    }
    out = config.RESULTS / "E12" / f"prompt_logprobs_smoke_{model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="5-summary live vLLM prompt_logprobs smoke test for E12.")
    ap.add_argument("--model", required=True, choices=config.model_group("matrix"))
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    print(json.dumps(run_smoke(args.model, n=args.n), indent=2))


if __name__ == "__main__":
    main()
