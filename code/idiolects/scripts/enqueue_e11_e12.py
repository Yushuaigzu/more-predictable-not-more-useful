"""Generate idle_pool JSON queue specs for E11 (1 raw_gpu ModernBERT) & E12 (6 smoke + 6 reader XSUR)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config
from scripts.tier1_common import (
    OPS_DIR,
    QUEUE_DIR,
    assert_unique_caches,
    model_max_num_seqs,
    ordered_matrix,
    verify_e4_complete,
    verify_release_gates,
    write_specs,
)


def build_e11_specs(priority: int = 48) -> list[dict]:
    specs = [{
        "name": "e11_modernbert",
        "model": "ModernBERT",
        "task": "all",
        "raw_gpu": True,
        "priority": priority,
        "min_gpu_mem_mb": 40000,
        "cmd": [
            "{PROJECT}/environments/e11/bin/python", "-u",
            "scripts/run_e11_modernbert.py",
            "--stage", "modernbert",
            "--model-dir", "{PROJECT}/models/modernbert_base",
        ],
        "env": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        "done_file": "results/E11/modernbert_confusion.json",
        "done_key": "confusion",
    }]
    assert_unique_caches(specs)
    return specs


def build_e12_smoke_specs(priority: int = 47) -> list[dict]:
    roster = config.models()
    specs = []
    for reader in ordered_matrix(roster):
        max_seqs = model_max_num_seqs(reader, roster)
        name = f"e12_plp_smoke_{reader}"
        specs.append({
            "name": name,
            "model": reader,
            "task": "all",
            "priority": priority,
            "dtype": "bfloat16",
            "max_num_seqs": max_seqs,
            "max_num_batched_tokens": 1024,
            "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000,
            "reuse_group": f"e12_xsur_{reader}",
            "cmd": ["$PYTHON", "-u", "scripts/smoke_prompt_logprobs.py", "--model", reader, "--n", "5"],
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E12/{name}.sqlite"},
            "done_file": f"results/E12/prompt_logprobs_smoke_{reader}.json",
            "done_key": "all_ok",
        })
    assert_unique_caches(specs)
    return specs


def build_e12_xsur_specs(priority: int = 49) -> list[dict]:
    roster = config.models()
    specs = []
    for reader in ordered_matrix(roster):
        max_seqs = model_max_num_seqs(reader, roster)
        is_constrained = max_seqs < 8
        name = f"e12_xsur_{reader}"
        specs.append({
            "name": name,
            "model": reader,
            "task": "all",
            "priority": priority + (0 if is_constrained else 1),
            "dtype": "bfloat16",
            "max_num_seqs": max_seqs,
            "max_num_batched_tokens": 1024,
            "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000,
            "reuse_group": f"e12_xsur_{reader}",
            "cmd": [
                "$PYTHON", "-u", "scripts/run_e12_reader.py",
                "--stage", "logprobs", "--reader", reader, "--workers", str(max_seqs),
            ],
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E12/{name}.sqlite"},
        })
    assert_unique_caches(specs)
    return specs


def enqueue_e11_e12(
    *,
    stage: str = "all",
    write: bool = False,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_gates: bool = True,
) -> list[dict]:
    specs: list[dict] = []
    if stage in ("e11", "all"):
        specs.extend(build_e11_specs())
    if stage == "smoke":
        specs.extend(build_e12_smoke_specs())
    if stage in ("e12", "all"):
        specs.extend(build_e12_xsur_specs())
    if not specs:
        raise ValueError(f"Unsupported stage {stage!r}; choose from e11, smoke, e12, all")
    assert_unique_caches(specs)
    if not write:
        return specs
    if check_gates:
        verify_release_gates()
        if stage != "smoke":
            verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir)
    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare or enqueue E11 ModernBERT + E12 XSUR queue specs.")
    ap.add_argument("--stage", choices=["e11", "smoke", "e12", "all"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    args = ap.parse_args()
    do_write = bool(args.write and not args.dry_run)
    specs = enqueue_e11_e12(stage=args.stage, write=do_write, queue_dir=args.queue_dir)
    if do_write:
        print(f"Enqueued {len(specs)} E11/E12 ({args.stage}) jobs into {args.queue_dir}")
    else:
        print(json.dumps({"dry_run": True, "stage": args.stage, "count": len(specs), "names": [s["name"] for s in specs], "sample": specs[0]}, indent=2))


if __name__ == "__main__":
    main()
