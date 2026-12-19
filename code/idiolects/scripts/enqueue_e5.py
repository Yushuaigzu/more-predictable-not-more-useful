"""Generate idle_pool JSON queue specs for Tier-1 E5 Medium-only state probes (72 shards)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config
from scripts.run_e5_medium import E5_TASKS, seed_summaries_from_e4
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


def build_e5_specs(priority: int = 50, tasks: tuple[str, ...] | list[str] | None = None) -> list[dict]:
    roster = config.models()
    writers = config.model_group("matrix")
    selected = tuple(E5_TASKS if tasks is None else tasks)
    for t in selected:
        if t not in E5_TASKS:
            raise ValueError(f"Unsupported E5 task {t!r}; expected subset of {E5_TASKS}")
    specs: list[dict] = []
    for reader in ordered_matrix(roster):
        max_seqs = model_max_num_seqs(reader, roster)
        is_constrained = max_seqs < 8
        for task in selected:
            prio = priority + (0 if is_constrained else 2) + (0 if task == "musique" else 1)
            for writer in writers:
                name = f"e5_probe_{task}_{reader}_w{writer}"
                specs.append({
                    "name": name,
                    "model": reader,
                    "task": task,
                    "priority": prio,
                    "dtype": "bfloat16",
                    "max_num_seqs": max_seqs,
                    "max_num_batched_tokens": 1024,
                    "memory_utilization": 0.85,
                    "min_gpu_mem_mb": 40000,
                    "reuse_group": f"e5_probe_{reader}",
                    "cmd": [
                        "$PYTHON", "-u", "scripts/run_e5_medium.py",
                        "--stage", "read",
                        "--task", task, "--model", reader, "--writer", writer,
                        "--workers", str(max_seqs),
                    ],
                    "env": {
                        "IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E5/{name}.sqlite",
                    },
                })
    assert_unique_caches(specs)
    return specs


def enqueue_e5(
    *,
    write: bool = False,
    auto_seed: bool = True,
    priority: int = 50,
    tasks: tuple[str, ...] | list[str] | None = None,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_gates: bool = True,
) -> list[dict]:
    specs = build_e5_specs(priority=priority, tasks=tasks)
    if not write:
        return specs
    if check_gates:
        verify_release_gates()
        verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir)
    if auto_seed:
        prev = config.RESULTS
        try:
            if results_dir is not None:
                config.RESULTS = results_dir
            seed_summaries_from_e4()
        finally:
            config.RESULTS = prev
    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare or enqueue Tier-1 E5 Medium-only probe queue specs.")
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of alfworld,musique")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--no-auto-seed", action="store_true")
    ap.add_argument("--priority", type=int, default=50)
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    args = ap.parse_args()
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip()) or None
    do_write = bool(args.write and not args.dry_run)
    specs = enqueue_e5(
        write=do_write,
        auto_seed=not args.no_auto_seed,
        priority=args.priority,
        tasks=tasks,
        queue_dir=args.queue_dir,
    )
    if do_write:
        print(f"Enqueued {len(specs)} E5 Medium probe jobs into {args.queue_dir}")
    else:
        print(json.dumps({"dry_run": True, "count": len(specs), "names": [s["name"] for s in specs], "sample": specs[0]}, indent=2))


if __name__ == "__main__":
    main()
