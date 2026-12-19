"""Generate idle_pool JSON queue specs for E3 (6 readers x None/Full x 3 tasks x test).

Defaults to --dry-run. Refuses to --write into operations/idle_pool/queue/ unless
the `prereg-v1` git tag exists and frozen test splits exist for all three tasks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

from idiolects import config
from idiolects.schemas import io
from scripts.gpu_monitor import write_json

QUEUE_DIR = PROJECT / "operations/idle_pool/queue"
OPS_DIR = PROJECT / "operations/idle_pool"
CONDITIONS = ("none", "full")
BASE_EXECUTION_ID = "vllm-0.10.2_torch-2.8.0_bf16_single_seed13"

# Pinned frozen test split SHA-256 digests (docs/prereg_v1.md §3.2, Decisions C9/C13/C16).
FROZEN_TEST_SHA256: dict[str, str] = {
    "alfworld": "33b45f945ad8519c56775a627be2c97f8ced69c08fe27ff8c3b023fd6ec88a14",
    "musique": "b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7",
    "longmemeval": "36c814a1b52191e3d1aee29768f76d6b393f97132a2f7efccfcabb87d13f6088",
}


def has_git_tag(tag: str, repo_root: Path = PROJECT) -> bool:
    proc = subprocess.run(
        ["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def model_max_num_seqs(model: str, roster: dict | None = None) -> int:
    models = config.models() if roster is None else roster
    return int(models.get(model, {}).get("max_num_seqs", 8))


def build_e3_specs(priority: int = 20, include_judge: bool = False) -> list[dict]:
    roster = config.models()
    readers = config.model_group("matrix")
    specs: list[dict] = []
    # Order batch-constrained readers (M5 max_num_seqs=2, M6 max_num_seqs=4 per C15) first
    # so long-pole models start as soon as GPUs free up.
    ordered_readers = sorted(
        readers,
        key=lambda m: (0 if model_max_num_seqs(m, roster) < 8 else 1, model_max_num_seqs(m, roster), readers.index(m)),
    )
    for reader in ordered_readers:
        max_seqs = model_max_num_seqs(reader, roster)
        is_constrained = max_seqs < 8
        workers = str(max_seqs)
        for task in config.TASKS:
            for cond in CONDITIONS:
                name = f"e3_bounds_{task}_{cond}_{reader}"
                specs.append({
                    "name": name,
                    "model": reader,
                    "task": task,
                    "priority": priority + (0 if is_constrained else 2) + (0 if task == "alfworld" else 1),
                    "dtype": "bfloat16",
                    "max_num_seqs": max_seqs,
                    "max_num_batched_tokens": 1024,
                    "memory_utilization": 0.85,
                    "min_gpu_mem_mb": 40000,
                    "reuse_group": f"e3_bounds_{reader}",
                    "cmd": [
                        "$PYTHON", "-u", "-m", "idiolects.run",
                        "--exp", "E3", "--stage", "read",
                        "--model", reader, "--task", task, "--condition", cond,
                        "--workers", workers, "--defer-judge",
                    ],
                    "env": {
                        "IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E3/{name}.sqlite",
                    },
                })
    if include_judge:
        specs.append({
            "name": "e3_judge_lme",
            "model": "J",
            "task": "longmemeval",
            "priority": priority + 10,
            "dtype": "bfloat16",
            "max_num_seqs": 8,
            "max_num_batched_tokens": 1024,
            "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000,
            "cmd": [
                "$PYTHON", "-u", "-m", "idiolects.run",
                "--exp", "E3", "--stage", "judge", "--workers", "8",
            ],
            "env": {
                "IDIOLECTS_CACHE": "{PROJECT}/cache/E3/e3_judge_lme.sqlite",
            },
        })
    return specs


def e3_lme_reader_job_names() -> list[str]:
    return [f"e3_bounds_longmemeval_{cond}_{m}" for m in config.model_group("matrix") for cond in CONDITIONS]


def verify_lme_readers_done(ops_dir: Path = OPS_DIR) -> None:
    incomplete = []
    for name in e3_lme_reader_job_names():
        st_path = ops_dir / name / "status.json"
        state = json.loads(st_path.read_text()).get("state") if st_path.is_file() else None
        if state != "done":
            incomplete.append(name)
    if incomplete:
        raise RuntimeError(f"Refusing to enqueue e3_judge_lme before all 12 LME E3 reader jobs finish; pending: {incomplete}")


def expected_execution_id(model: str, roster: dict | None = None) -> str:
    max_seqs = model_max_num_seqs(model, roster)
    if max_seqs < 8:
        return f"{BASE_EXECUTION_ID}_maxseq{max_seqs}"
    return BASE_EXECUTION_ID


def verify_server_runtime_synced(repo_root: Path = PROJECT) -> None:
    """Require operations/server-runtime.json with exact execution_id for all 6 matrix models (C15)."""
    rt_path = repo_root / "operations/server-runtime.json"
    if not rt_path.is_file():
        raise RuntimeError(f"Missing required server runtime manifest: {rt_path}")
    rt = json.loads(rt_path.read_text())
    roster = config.models()
    mismatches = []
    for model in config.model_group("matrix"):
        entry = rt.get(model)
        if not isinstance(entry, dict):
            mismatches.append(f"{model}: missing entry in server-runtime.json")
            continue
        eid = str(entry.get("execution_id") or "")
        want = expected_execution_id(model, roster)
        if eid != want:
            mismatches.append(f"{model}: execution_id={eid!r} != expected {want!r}")
    if mismatches:
        raise RuntimeError(
            "Server operations/server-runtime.json is out of sync with configs/models.yaml: "
            + "; ".join(mismatches)
        )


def verify_release_gates(tag: str = "prereg-v1", repo_root: Path = PROJECT) -> None:
    if not has_git_tag(tag, repo_root=repo_root):
        raise RuntimeError(f"Refusing to enqueue E3 before git tag '{tag}' exists")
    problems = []
    for t in config.TASKS:
        path = config.instances_path(t, "test")
        need = int(config.task_cfg(t)["n_test"])
        if not path.is_file():
            problems.append(f"{t}: missing {path}")
            continue
        count = sum(1 for _ in io.read(path))
        if count != need:
            problems.append(f"{t}: {count} != {need} test instances")
        want_sha = FROZEN_TEST_SHA256.get(t)
        if want_sha:
            got_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if got_sha != want_sha:
                problems.append(f"{t}: SHA-256 {got_sha[:12]} != pinned {want_sha[:12]}")
    if problems:
        raise RuntimeError("Invalid frozen test splits: " + "; ".join(problems))
    verify_server_runtime_synced(repo_root=repo_root)


def enqueue_e3(write: bool = False, priority: int = 20, include_judge: bool = False,
               queue_dir: Path = QUEUE_DIR, ops_dir: Path = OPS_DIR, check_gates: bool = True) -> list[dict]:
    specs = build_e3_specs(priority=priority, include_judge=include_judge)
    if not write:
        return specs
    if check_gates:
        verify_release_gates()
        if include_judge:
            verify_lme_readers_done(ops_dir=ops_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        write_json(queue_dir / f"{spec['name']}.json", spec)
    return specs


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare or enqueue E3 bounds queue specs for idle_pool.")
    ap.add_argument("--dry-run", action="store_true", help="Print specs without writing (default behavior)")
    ap.add_argument("--write", action="store_true", help="Write specs to operations/idle_pool/queue/ (requires prereg-v1 + frozen test splits)")
    ap.add_argument("--priority", type=int, default=20)
    ap.add_argument("--include-judge", action="store_true", help="Also enqueue e3_judge_lme (requires all 12 LME reader jobs done)")
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    args = ap.parse_args()
    do_write = bool(args.write and not args.dry_run)
    specs = enqueue_e3(write=do_write, priority=args.priority, include_judge=args.include_judge, queue_dir=args.queue_dir)
    if do_write:
        print(f"Enqueued {len(specs)} E3 jobs into {args.queue_dir}")
    else:
        print(json.dumps({"dry_run": True, "count": len(specs), "names": [s["name"] for s in specs], "sample": specs[0]}, indent=2))


if __name__ == "__main__":
    main()
