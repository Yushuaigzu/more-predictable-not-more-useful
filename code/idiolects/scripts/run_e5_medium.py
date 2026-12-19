"""Tier-1 standalone runner for E5 Medium-only state probes (T10, T11).

Avoids editing frozen `idiolects/` code at `prereg-v1` while:
1. Copy-seeding verified ALFWorld + MuSiQue Medium summaries from E4 into results/E5/summaries.jsonl
   (zero duplicate writer LLM calls),
2. Running Medium-only state-probe shards by (task, reader, writer) with per-shard fcntl locks,
   versioned manifests, and fail-fast pmap error checks,
3. Validating exact Medium completeness (25,200 runs = (300 ALF + 400 MSQ) x 36) and calling cells.E5().
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, protocol, reader, run, tasks
from idiolects.conditions import Condition
from idiolects.experiments import cells
from idiolects.llm import LLM, pmap
from idiolects.schemas import RUN_KEY, SUMMARY_KEY, io
from scripts.tier1_common import default_server_runtime

E5_TASKS = ("alfworld", "musique")
E5_BUDGET = "medium"
E5_CONDITION = Condition.make("probe", {"probe": True})


def _guard_e5_medium(task: str, insts: list) -> dict:
    """Lock a Medium-only E5 protocol manifest without conflicting with full 3-budget E5."""
    paths = config.Paths("E5")
    paths.dir.mkdir(parents=True, exist_ok=True)
    lock_path = paths.dir / f"protocol_medium_{task}.lock"
    manifest_path = paths.dir / f"protocol_medium_{task}.json"
    versions = protocol.component_versions(task)
    matrix = config.model_group("matrix")
    tc = {k: v for k, v in config.task_cfg(task).items() if k not in {"path", "data_dir", "n_dev", "n_test"}}
    with default_server_runtime():
        scientific_models = {
            k: {a: b for a, b in v.items() if a not in {"port", "base_url", "local_path", "api_key_env"}}
            for k, v in config.models().items()
            if k in set(matrix)
        }
    record = dict(
        exp="E5_medium",
        task=task,
        budgets=[E5_BUDGET],
        condition=asdict(E5_CONDITION),
        writers=matrix,
        readers=matrix,
        task_config=tc,
        models=scientific_models,
        seed=config.load("tasks")["seed"],
        decoding=config.load("tasks")["decoding"],
        writer=config.load("tasks")["writer"],
        component_versions=versions,
        instance_hash=protocol.digest([asdict(x) for x in insts]),
        prompts={
            p.relative_to(config.PROMPTS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(config.PROMPTS.rglob("*"))
            if p.is_file()
        },
    )
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != record:
                raise RuntimeError(f"Protocol changed for E5_medium/{task}; archive results/E5 before rerunning")
        else:
            with manifest_path.open("x") as f:
                json.dump(record, f, sort_keys=True, indent=2)
                f.write("\n")
        for p in (paths.summaries, paths.runs):
            stale = sum(1 for x in io.read(p) if x.get("task") == task and not protocol.matches_versions(x))
            if stale:
                raise RuntimeError(f"results/E5/{p.name} has {stale} stale/unversioned rows for {task}")
    return record


def seed_summaries_from_e4() -> dict:
    """Copy verified ALFWorld + MuSiQue Medium summaries from E4 into results/E5/summaries.jsonl."""
    with default_server_runtime():
        e4_summ = config.Paths("E4").summaries
        if not e4_summ.is_file():
            raise RuntimeError(f"Missing E4 summaries at {e4_summ}; complete E4 write first")
        e5_paths = config.Paths("E5")
        e5_paths.dir.mkdir(parents=True, exist_ok=True)
        matrix = set(config.model_group("matrix"))
        expected: dict[tuple, dict] = {}
        for t in E5_TASKS:
            inst_ids = {x.instance_id for x in run.instances(t, "test", "S")}
            for r in io.read(e4_summ):
                if (
                    r.get("task") == t
                    and r.get("budget") == E5_BUDGET
                    and r.get("condition") == E5_CONDITION.summary_condition
                    and r.get("writer") in matrix
                    and r.get("instance_id") in inst_ids
                    and r.get("sample", 0) == 0
                    and protocol.matches_versions(r)
                ):
                    key = tuple(r[k] for k in SUMMARY_KEY)
                    if key in expected:
                        raise RuntimeError(f"Duplicate E4 summary key {key}")
                    copied = dict(r, exp="E5")
                    expected[key] = copied
            need = len(inst_ids) * len(matrix)
            got = sum(1 for k in expected if k[1] == t)
            if got != need:
                raise RuntimeError(f"Incomplete E4 Medium summaries for {t}: got {got}, expected {need}")

    with (e5_paths.dir / "seed.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = {}
        for row in io.read(e5_paths.summaries):
            if not protocol.matches_versions(row):
                raise RuntimeError("results/E5/summaries.jsonl contains stale/unversioned records")
            k = tuple(row[f] for f in SUMMARY_KEY)
            if k in existing:
                raise RuntimeError(f"Duplicate existing E5 summary key {k}")
            existing[k] = row
        added = 0
        for k, row in expected.items():
            if k in existing:
                if existing[k].get("text") != row.get("text"):
                    raise RuntimeError(f"Conflicting E5 summary text for {k}")
                continue
            io.append(e5_paths.summaries, row)
            added += 1
    report = {"seeded_total": len(expected), "added": added, "already_present": len(expected) - added}
    (e5_paths.dir / "seed_manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def run_probe_shard(task_name: str, reader_id: str, writer_id: str, workers: int) -> int:
    if task_name not in E5_TASKS:
        raise ValueError(f"Unsupported E5 task {task_name!r}; expected one of {E5_TASKS}")
    matrix = config.model_group("matrix")
    if reader_id not in matrix or writer_id not in matrix:
        raise ValueError(f"Unknown matrix model(s): reader={reader_id}, writer={writer_id}")
    insts = run.instances(task_name, "test", "S")
    _guard_e5_medium(task_name, insts)
    paths = config.Paths("E5")
    lock_dir = paths.dir / "reader_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{task_name}_{reader_id}_{E5_CONDITION.name}_{writer_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summ = run._summary_index(paths)
        done = run._done_keys(paths.runs, RUN_KEY)
        t = tasks.get(task_name)
        jobs = []
        for inst in insts:
            rkey = (E5_CONDITION.name, task_name, inst.instance_id, writer_id, reader_id, E5_BUDGET, 0)
            if rkey in done:
                continue
            skey = (E5_CONDITION.summary_condition, task_name, inst.instance_id, writer_id, E5_BUDGET, 0)
            text = summ.get(skey)
            if text is None:
                raise RuntimeError(f"Missing E5 summary for {skey}; run --stage seed first")
            jobs.append((inst, text))
        print(f"[E5 medium] {task_name} {writer_id}->{reader_id}: {len(jobs)} probe runs", flush=True)
        if not jobs:
            return 0
        llm = LLM()
        versions = protocol.component_versions(task_name)

        def do(item):
            inst, text = item
            rec = reader.probe(llm, t, inst, reader_id, text, E5_CONDITION, exp="E5", writer=writer_id, budget=E5_BUDGET)
            io.append(paths.runs, run._stamp_record(rec, versions))

        errs = [e for e in pmap(do, jobs, workers, f"E5 {task_name} {writer_id}->{reader_id}") if isinstance(e, Exception)]
        if errs:
            raise RuntimeError(f"[E5] {len(errs)} probe runs failed (first: {errs[0]!r})") from errs[0]
        return len(jobs)


def validate_e5_medium_complete() -> int:
    paths = config.Paths("E5")
    matrix = config.model_group("matrix")
    expected = set()
    for t in E5_TASKS:
        manifest = paths.dir / f"protocol_medium_{t}.json"
        if not manifest.is_file():
            raise RuntimeError(f"Missing E5 Medium protocol manifest {manifest}")
        mdata = json.loads(manifest.read_text())
        if mdata.get("component_versions") != protocol.component_versions(t):
            raise RuntimeError(f"Outdated E5 Medium protocol manifest for {t}")
        for inst in run.instances(t, "test", "S"):
            for w in matrix:
                for r in matrix:
                    expected.add((E5_CONDITION.name, t, inst.instance_id, w, r, E5_BUDGET, 0))
    rows = list(io.read(paths.runs))
    stale = sum(not protocol.matches_versions(r) for r in rows)
    if stale:
        raise RuntimeError(f"E5 has {stale} stale/unversioned runs")
    med_rows = [r for r in rows if r.get("budget") == E5_BUDGET]
    keys = [tuple(r[k] for k in RUN_KEY) for r in med_rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate E5 Medium runs in results/E5/runs.jsonl")
    actual = set(keys)
    if actual != expected:
        raise RuntimeError(
            f"Incomplete E5 Medium: missing {len(expected - actual)}, unexpected {len(actual - expected)}"
        )
    bad = sum(r["success"] is None for r in med_rows)
    if bad:
        raise RuntimeError(f"E5 Medium has {bad} unscored probe runs")
    return len(med_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone E5 Medium-only probe runner.")
    ap.add_argument("--stage", choices=["seed", "read", "score"], required=True)
    ap.add_argument("--task", choices=list(E5_TASKS))
    ap.add_argument("--model", help="Reader model ID (read stage)")
    ap.add_argument("--writer", help="Writer model ID (read stage)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "seed":
        print(json.dumps(seed_summaries_from_e4(), indent=2))
    elif args.stage == "read":
        if not (args.task and args.model and args.writer):
            ap.error("--stage read requires --task, --model, and --writer")
        run_probe_shard(args.task, args.model, args.writer, args.workers)
    else:
        n = validate_e5_medium_complete()
        cells.E5()
        print(f"[E5 medium] validated {n} probe runs and wrote T10/T11.")


if __name__ == "__main__":
    main()
