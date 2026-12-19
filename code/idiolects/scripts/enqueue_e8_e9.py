"""Generate idle_pool JSON queue specs for E8 (3 task shards) and E9 (18 task x writer shards + smoke)."""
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
    verify_e4_complete,
    verify_release_gates,
    write_specs,
)


def build_judge_smoke_specs(priority: int = 54) -> list[dict]:
    name = "e9_judge_smoke"
    specs = [{
        "name": name,
        "model": "J",
        "task": "all",
        "priority": priority,
        "dtype": "bfloat16",
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "memory_utilization": 0.85,
        "min_gpu_mem_mb": 40000,
        "reuse_group": "e8_e9_judge",
        "cmd": ["$PYTHON", "-u", "scripts/run_e9_shard.py", "--stage", "smoke", "--limit", "5"],
        "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E9/{name}.sqlite"},
        "done_file": "results/E9/judge_smoke.json",
        "done_key": "all_ok",
    }]
    assert_unique_caches(specs)
    return specs


def build_e8_specs(priority: int = 55, tasks: tuple[str, ...] | list[str] | None = None) -> list[dict]:
    selected = tuple(config.TASKS if tasks is None else tasks)
    specs = []
    for task in selected:
        if task not in config.TASKS:
            raise ValueError(f"Unknown task {task!r}")
        name = f"e8_label_{task}"
        specs.append({
            "name": name,
            "model": "J",
            "task": task,
            "priority": priority,
            "dtype": "bfloat16",
            "max_num_seqs": 8,
            "max_num_batched_tokens": 1024,
            "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000,
            "reuse_group": "e8_e9_judge",
            "cmd": ["$PYTHON", "-u", "scripts/run_e8_shard.py", "--stage", "label", "--task", task, "--workers", "8"],
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E8/{name}.sqlite"},
        })
    assert_unique_caches(specs)
    return specs


def build_e9_specs(priority: int = 56, tasks: tuple[str, ...] | list[str] | None = None) -> list[dict]:
    selected = tuple(config.TASKS if tasks is None else tasks)
    writers = config.model_group("matrix")
    specs = []
    for t_idx, task in enumerate(selected):
        if task not in config.TASKS:
            raise ValueError(f"Unknown task {task!r}")
        for writer in writers:
            name = f"e9_content_{task}_{writer}"
            specs.append({
                "name": name,
                "model": "J",
                "task": task,
                "priority": priority + t_idx,
                "dtype": "bfloat16",
                "max_num_seqs": 8,
                "max_num_batched_tokens": 1024,
                "memory_utilization": 0.85,
                "min_gpu_mem_mb": 40000,
                "reuse_group": "e8_e9_judge",
                "cmd": [
                    "$PYTHON", "-u", "scripts/run_e9_shard.py",
                    "--stage", "content", "--task", task, "--writer", writer, "--exps", "E4", "--workers", "8",
                ],
                "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E9/{name}.sqlite"},
            })
    assert_unique_caches(specs)
    return specs


def verify_e9_judge_smoke_passed(results_dir: Path | None = None) -> None:
    res = config.RESULTS if results_dir is None else results_dir
    smoke_path = res / "E9" / "judge_smoke.json"
    if not smoke_path.is_file():
        raise RuntimeError(
            f"Missing E8/E9 judge smoke report {smoke_path}; run --stage smoke and let e9_judge_smoke finish first"
        )
    data = json.loads(smoke_path.read_text())
    if data.get("all_ok") is not True or int(data.get("n_checked", 0)) < 1:
        raise RuntimeError(f"E8/E9 judge smoke failed or incomplete in {smoke_path}")


def enqueue_e8_e9(
    *,
    stage: str = "all",
    write: bool = False,
    tasks: tuple[str, ...] | list[str] | None = None,
    queue_dir: Path = QUEUE_DIR,
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    check_gates: bool = True,
) -> list[dict]:
    specs: list[dict] = []
    if stage == "smoke":
        specs.extend(build_judge_smoke_specs())
    elif stage == "e8":
        specs.extend(build_e8_specs(tasks=tasks))
    elif stage == "e9":
        specs.extend(build_e9_specs(tasks=tasks))
    elif stage == "all":
        specs.extend(build_e8_specs(tasks=tasks))
        specs.extend(build_e9_specs(tasks=tasks))
    else:
        raise ValueError(f"Unsupported stage {stage!r}; choose from smoke, e8, e9, all")
    assert_unique_caches(specs)
    if not write:
        return specs
    if check_gates:
        verify_release_gates()
        verify_e4_complete(ops_dir=ops_dir, results_dir=results_dir)
        if stage != "smoke":
            verify_e9_judge_smoke_passed(results_dir=results_dir)
    return write_specs(specs, queue_dir=queue_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare or enqueue E8 (3 shards) & E9 (18 shards + smoke) queue specs.")
    ap.add_argument("--stage", choices=["smoke", "e8", "e9", "all"], default="all")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    args = ap.parse_args()
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip()) or None
    do_write = bool(args.write and not args.dry_run)
    specs = enqueue_e8_e9(stage=args.stage, write=do_write, tasks=tasks, queue_dir=args.queue_dir)
    if do_write:
        print(f"Enqueued {len(specs)} E8/E9 ({args.stage}) jobs into {args.queue_dir}")
    else:
        print(json.dumps({"dry_run": True, "stage": args.stage, "count": len(specs), "names": [s["name"] for s in specs], "sample": specs[0]}, indent=2))


if __name__ == "__main__":
    main()
