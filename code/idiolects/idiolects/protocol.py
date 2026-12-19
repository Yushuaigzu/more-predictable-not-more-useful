"""Prevent resuming under changed budgets/prompts and scoring incomplete matrices."""
from dataclasses import asdict
import fcntl
from functools import wraps
import hashlib
import json
import math
from pathlib import Path

from . import config
from .schemas import RUN_KEY, SUMMARY_KEY, io, load_instances


def component_versions(task: str | None = None) -> dict[str, str]:
    """Current scientific component versions embedded in protocol manifests and records.

    `reader_version` governs multi-turn agent readers (C14 fold_system_v1) and is included
    for agent tasks and global queries; single-turn `longmemeval` uses no system message.
    """
    from . import reader, writer
    from .tasks import longmemeval

    wcfg = config.load("tasks").get("writer") or {}
    versions = {
        "full_prefix_version": getattr(reader, "FULL_PREFIX_VERSION", "v1"),
        "writer_version": str(wcfg.get("version") or getattr(writer, "WRITER_VERSION", "v1")),
        "lme_variant": getattr(longmemeval, "LME_VARIANT", "v1"),
    }
    if task != "longmemeval":
        versions["reader_version"] = getattr(reader, "READER_VERSION", "v1")
    return versions


def record_versions(row: dict) -> dict | None:
    """Return the component_versions dict attached to a serialized Summary or Run record."""
    v = row.get("component_versions")
    if isinstance(v, dict):
        return v
    meta = row.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("component_versions"), dict):
        return meta["component_versions"]
    return None


def matches_versions(row: dict, expected: dict[str, str] | None = None) -> bool:
    """True iff `row` carries the exact expected component versions (missing/old -> False)."""
    task = row.get("task")
    got = record_versions(row)
    if not isinstance(got, dict):
        return False
    if expected is None:
        if task == "longmemeval":
            return got in (component_versions("longmemeval"), component_versions())
        return got == component_versions(task)
    if got == expected:
        return True
    # Single-turn LME uses no system message; accept both 3-key LME and 4-key global version dicts.
    if task == "longmemeval" and expected in (component_versions(), component_versions("longmemeval")):
        return got in (component_versions("longmemeval"), component_versions())
    return False


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _manifest_lock(fn):
    @wraps(fn)
    def locked(exp_name, cfg, task, insts, limit=None):
        path = config.Paths(exp_name).dir / f"protocol_{task}.lock"
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return fn(exp_name, cfg, task, insts, limit)
    return locked


@_manifest_lock
def guard(exp_name, cfg, task, insts, limit=None):
    """One manifest per task permits model shards while locking their common inputs."""
    paths = config.Paths(exp_name)
    path = paths.dir / f"protocol_{task}.json"
    versions = component_versions(task)
    if task == "longmemeval":
        bad = [
            x.instance_id for x in insts
            if (x.history or []) and (x.meta.get("bounded_haystack") or {}).get("version") != versions["lme_variant"]
        ]
        if bad:
            raise RuntimeError(
                f"LongMemEval instances for {exp_name} do not match lme_variant={versions['lme_variant']} "
                f"(e.g. {bad[:3]}); rebuild bounded instances before running"
            )
    tc = {k: v for k, v in config.task_cfg(task).items() if k not in {"path", "data_dir", "n_dev", "n_test"}}
    # Source backend details are already tied to the generated instances. An
    # unrelated deployment must not invalidate an otherwise identical shard.
    involved = set(cfg.get("writers", [])) | set(cfg.get("readers", []))
    involved.update(c.transform for c in cfg["conditions"] if c.transform)
    scientific_models = {k: {a: b for a, b in v.items() if a not in {"port", "base_url", "local_path", "api_key_env"}}
                         for k, v in config.models().items() if k in involved}
    record = dict(task=task, task_config=tc, models=scientific_models, seed=config.load("tasks")["seed"],
                  decoding=config.load("tasks")["decoding"], writer=config.load("tasks")["writer"],
                  component_versions=versions,
                  experiment={k: [asdict(x) for x in v] if k == "conditions" else v for k, v in cfg.items()},
                  instance_hash=digest([asdict(x) for x in insts]), smoke_limit=limit,
                  prompts={p.relative_to(config.PROMPTS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(config.PROMPTS.rglob("*")) if p.is_file()})
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise RuntimeError(f"Protocol changed for {exp_name}/{task}. Archive the old result directory before recalibration; do not mix runs.")
    else:
        if any(x["task"] == task for p in [paths.summaries, paths.runs] for x in io.read(p)):
            raise RuntimeError(f"Unversioned existing records for {exp_name}/{task}; audit before adopting them")
        # The advisory lock permits concurrent model shards to adopt one manifest.
        with path.open("x") as f:
            json.dump(record, f, sort_keys=True, indent=2)
            f.write("\n")
    for p in (paths.summaries, paths.runs):
        stale = sum(1 for x in io.read(p) if not matches_versions(x))
        if stale:
            raise RuntimeError(
                f"{p.name} contains {stale} outdated or unversioned records for {exp_name} "
                f"(expected component_versions={versions}); archive the old result directory before rerunning"
            )


def validate_complete(exp, variant=None):
    from .run import exp_cfg, exp_dir_name, instances
    cfg = exp_cfg(exp, variant)
    paths = config.Paths(exp_dir_name(exp, variant))
    expected = set()
    for task in cfg["tasks"]:
        expected_task_versions = component_versions(task)
        manifest = paths.dir / f"protocol_{task}.json"
        if not manifest.exists():
            raise RuntimeError(f"Missing full protocol manifest for {paths.exp}/{task}")
        manifest_data = json.loads(manifest.read_text())
        if manifest_data.get("smoke_limit") is not None:
            raise RuntimeError(f"Missing full protocol manifest for {paths.exp}/{task}")
        if manifest_data.get("component_versions") != expected_task_versions:
            raise RuntimeError(
                f"Outdated or unversioned protocol manifest for {paths.exp}/{task}: "
                f"got {manifest_data.get('component_versions')}, expected {expected_task_versions}"
            )
        for cond in cfg["conditions"]:
            task_insts = instances(task, cfg["split"], cond.source, cfg.get("n_per_task"))
            if task == "longmemeval":
                bad = [
                    x.instance_id for x in task_insts
                    if (x.history or []) and (x.meta.get("bounded_haystack") or {}).get("version") != expected_task_versions["lme_variant"]
                ]
                if bad:
                    raise RuntimeError(
                        f"LongMemEval instances for {paths.exp} do not match lme_variant={expected_task_versions['lme_variant']} (e.g. {bad[:3]})"
                    )
            for inst in task_insts:
                for reader in cfg["readers"]:
                    if cond.bound:
                        expected.add((cond.name, task, inst.instance_id, None, reader, None, 0))
                    else:
                        for writer in cfg["writers"]:
                            for budget in cfg["budgets"]:
                                for sample in range(cond.n_samples):
                                    expected.add((cond.name, task, inst.instance_id, writer, reader, budget, sample))
    if paths.summaries.exists():
        srows = list(io.read(paths.summaries))
        stale_summaries = sum(not matches_versions(s) for s in srows)
        if stale_summaries:
            raise RuntimeError(
                f"{paths.exp} has {stale_summaries} outdated or unversioned summaries "
                f"(expected component_versions={component_versions()})"
            )
        skeys = [tuple(s[k] for k in SUMMARY_KEY) for s in srows]
        if len(skeys) != len(set(skeys)):
            raise RuntimeError(f"Duplicate summaries in {paths.summaries}")
    rows = list(io.read(paths.runs))
    stale_runs = sum(not matches_versions(r) for r in rows)
    if stale_runs:
        raise RuntimeError(
            f"{paths.exp} has {stale_runs} outdated or unversioned runs "
            f"(expected component_versions={component_versions()})"
        )
    keys = [tuple(r[k] for k in RUN_KEY) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"Duplicate reader runs in {paths.runs}")
    actual = set(keys)
    if actual != expected:
        raise RuntimeError(f"Incomplete {paths.exp}: missing {len(expected-actual)} runs; unexpected {len(actual-expected)} runs")
    pending = sum(r["success"] is None or not math.isfinite(r["success"]) for r in rows)
    if pending:
        raise RuntimeError(f"{paths.exp} has {pending} unscored runs; complete the judge stage first")
    from .judge import lme_fingerprint
    if any(r["task"] == "longmemeval" and r.get("meta", {}).get("judge") != lme_fingerprint() for r in rows):
        raise RuntimeError(f"{paths.exp} has outdated or unversioned LME labels; rerun the judge stage")
    return len(rows)
