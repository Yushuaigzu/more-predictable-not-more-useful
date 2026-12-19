"""Shared helpers and release gates for Tier-1 downstream scripts (E5, E8, E9, E11, E12, E15)."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, protocol
from idiolects.schemas import SUMMARY_KEY, io
from scripts.enqueue_e3 import (
    OPS_DIR,
    QUEUE_DIR,
    model_max_num_seqs as _base_max_num_seqs,
    verify_release_gates,
)
from scripts.enqueue_e4 import build_e4_judge_specs, build_e4_read_specs, build_e4_write_specs
from scripts.gpu_monitor import write_json

SERVER_RUNTIME_PATH = PROJECT / "operations/server-runtime.json"
# Decisions C18 / C18b / C18c: M5 runs strictly serial (max_num_seqs=1), M6 capped at max_num_seqs=2,
# and M4 capped at max_num_seqs=4 for >=98% E0 determinism across all A6000 nodes.
C18_MAX_NUM_SEQS_CAPS: dict[str, int] = {"M4": 4, "M5": 1, "M6": 2, "X2": 1, "X3": 1}

__all__ = [
    "OPS_DIR",
    "PROJECT",
    "QUEUE_DIR",
    "ROOT",
    "SERVER_RUNTIME_PATH",
    "assert_unique_caches",
    "default_server_runtime",
    "model_max_num_seqs",
    "ordered_matrix",
    "pending_jobs",
    "read_jsonl_resilient",
    "verify_e4_complete",
    "verify_release_gates",
    "write_specs",
]


@contextmanager
def default_server_runtime():
    """Default IDIOLECTS_MODEL_RUNTIME to operations/server-runtime.json when unset."""
    prev = os.environ.get("IDIOLECTS_MODEL_RUNTIME")
    if not prev and SERVER_RUNTIME_PATH.is_file():
        os.environ["IDIOLECTS_MODEL_RUNTIME"] = str(SERVER_RUNTIME_PATH)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("IDIOLECTS_MODEL_RUNTIME", None)
        else:
            os.environ["IDIOLECTS_MODEL_RUNTIME"] = prev


def read_jsonl_resilient(path: Path, retries: int = 3, backoff: float = 0.5) -> list[dict]:
    """Read a JSONL file under the same .update.lock + file flock as io.append, retrying transient CephFS JSONDecodeError."""
    p = Path(path)
    if not p.exists():
        return []
    lock_path = Path(str(p) + ".update.lock")
    last_exc: json.JSONDecodeError | None = None
    for attempt in range(max(1, int(retries))):
        try:
            with lock_path.open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_SH)
                return list(io.read(p))
        except json.JSONDecodeError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(backoff * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def model_max_num_seqs(model: str, roster: dict | None = None) -> int:
    """Effective max_num_seqs honoring both models.yaml and C18/C20b caps (M4=4, M5=1, M6=2, X2=1, X3=1)."""
    base = _base_max_num_seqs(model, roster)
    cap = C18_MAX_NUM_SEQS_CAPS.get(model)
    return min(base, cap) if cap is not None else base


def ordered_matrix(roster: dict | None = None) -> list[str]:
    r = config.models() if roster is None else roster
    matrix = config.model_group("matrix")
    return sorted(
        matrix,
        key=lambda m: (0 if model_max_num_seqs(m, r) < 8 else 1, model_max_num_seqs(m, r), matrix.index(m)),
    )


def assert_unique_caches(specs: list[dict]) -> None:
    """Enforce Rule R1: every non-raw_gpu spec must declare a unique IDIOLECTS_CACHE path."""
    seen: dict[str, str] = {}
    for s in specs:
        if s.get("raw_gpu") is True:
            cache = (s.get("env") or {}).get("IDIOLECTS_CACHE")
            if not cache:
                continue
        else:
            cache = (s.get("env") or {}).get("IDIOLECTS_CACHE")
            if not cache:
                raise ValueError(f"Missing IDIOLECTS_CACHE in spec {s['name']} (Rule R1)")
        if cache in seen:
            raise ValueError(f"Duplicate IDIOLECTS_CACHE {cache!r} between {seen[cache]} and {s['name']} (Rule R1)")
        seen[cache] = s["name"]


def pending_jobs(names: list[str], ops_dir: Path = OPS_DIR) -> list[str]:
    pending = []
    for name in names:
        st_path = ops_dir / name / "status.json"
        state = json.loads(st_path.read_text()).get("state") if st_path.is_file() else None
        if state != "done":
            pending.append(name)
    return pending


def verify_e4_complete(
    ops_dir: Path = OPS_DIR,
    results_dir: Path | None = None,
    *,
    check_ops: bool = True,
) -> None:
    """Gate downstream Tier-1 experiments on a complete, version-verified E4 matrix."""
    if check_ops:
        e4_names = (
            [s["name"] for s in build_e4_write_specs()]
            + [s["name"] for s in build_e4_read_specs()]
            + [s["name"] for s in build_e4_judge_specs()]
        )
        pending = pending_jobs(e4_names, ops_dir)
        if pending:
            raise RuntimeError(
                f"Refusing to enqueue before all {len(e4_names)} E4 jobs finish; "
                f"{len(pending)} pending (first 5: {pending[:5]})"
            )
    res_root = config.RESULTS if results_dir is None else results_dir
    prev_results = config.RESULTS
    try:
        config.RESULTS = res_root
        with default_server_runtime():
            protocol.validate_complete("E4")
            summ_path = config.Paths("E4").summaries
            if not summ_path.is_file():
                raise RuntimeError(f"Missing E4 summaries at {summ_path}")
            srows = [r for r in io.read(summ_path) if protocol.matches_versions(r)]
            matrix = config.model_group("matrix")
            expected_summs = set()
            for t in config.TASKS:
                inst_ids = [x["instance_id"] for x in io.read(config.instances_path(t, "test"))]
                for iid in inst_ids:
                    for w in matrix:
                        expected_summs.add(("default|-|S|words|t0.0", t, iid, w, "medium", 0))
            actual_keys = [tuple(r[k] for k in SUMMARY_KEY) for r in srows]
            if len(actual_keys) != len(set(actual_keys)):
                raise RuntimeError("Duplicate summary keys found in results/E4/summaries.jsonl")
            actual_summs = set(actual_keys)
            if actual_summs != expected_summs:
                missing = expected_summs - actual_summs
                extra = actual_summs - expected_summs
                raise RuntimeError(
                    f"Invalid E4 summaries set: missing={len(missing)}, unexpected={len(extra)} "
                    f"(expected {len(expected_summs)})"
                )
    finally:
        config.RESULTS = prev_results


def write_specs(specs: list[dict], queue_dir: Path = QUEUE_DIR) -> list[dict]:
    assert_unique_caches(specs)
    queue_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        write_json(queue_dir / f"{spec['name']}.json", spec)
    return specs
