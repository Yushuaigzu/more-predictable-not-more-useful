"""CPU seeding, M2 source workers and the X1 determinism gate for E16.

Source workers checkpoint disjoint, deterministic candidate streams. finalize-source
publishes only complete test_srcM2 splits. All commands default to dry-run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
from itertools import chain
import json
from pathlib import Path
import random
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, protocol, run, tasks
from idiolects.agent import run_react
from idiolects.conditions import Condition
from idiolects.llm import LLM
from idiolects.schemas import RUN_KEY, SUMMARY_KEY, io, load_instances
from idiolects.tasks import alfworld
from scripts.gpu_monitor import write_json
from scripts.run_musique_train_expansion import TRAIN_REL, norm_question
from scripts.tier2_common import (
    add_dry_run_flags, default_server_runtime, run_model_determinism,
    selected_instances, server_lme_fingerprint, validate_run_row,
)

VARIANTS = ("R2", "R4", "R5", "R6", "R7")
AGENT_TASKS = ("alfworld", "musique")
LME = "longmemeval"
SOURCE_SHARDS = 12
DEFAULT_SUMMARY = Condition().summary_condition


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def task_list(selected=None):
    names = tuple(config.TASKS if selected is None else selected)
    if not names or len(set(names)) != len(names) or set(names) - set(config.TASKS):
        raise ValueError(f"Expected distinct E16 tasks, got {names}")
    return names


def task_limit(variant, task, n):
    """New shards use --limit n. An existing native manifest may use n_per_task."""
    path = config.RESULTS / f"E16_{variant}" / f"protocol_{task}.json"
    if path.exists():
        limit = json.loads(path.read_text())["smoke_limit"]
        if limit not in (None, n):
            raise RuntimeError(f"Unexpected E16 cohort limit {limit} in {path}")
        return limit
    return n


def cohort(cfg, selected, source):
    cohorts = {}
    for t in selected:
        # instances_path creates directories even on reads. A preview must be read-only.
        if not (config.DATA / "instances" / t).is_dir():
            raise FileNotFoundError(f"Missing {t} instances under {config.DATA}")
        split = cfg["split"]
        file_split = split if source == "S" or t == LME else f"{split}_src{source}"
        if not config.instances_path(t, file_split).is_file():
            raise FileNotFoundError(f"Missing {t}/{file_split}.jsonl")
        insts = selected_instances(t, cfg["n_per_task"], split, source)
        if len({i.instance_id for i in insts}) != len(insts):
            raise RuntimeError(f"Duplicate {source} instance IDs in {t}/{split}")
        cohorts[t] = insts
    return cohorts


def matrix_keys(cohorts, condition, writers, readers=None, *, samples=1):
    base = ((condition, t, inst.instance_id, w) for t, items in cohorts.items() for inst in items for w in writers)
    if readers is None:
        return {(*key, "medium", s) for key in base for s in range(samples)}
    return {(*key, r, "medium", s) for key in base for r in readers for s in range(samples)}


def checked_rows(path, fields, expected, *, strict_tasks=(), judged=True, scores_only=False):
    """Select exact keys, rejecting duplicates, stale versions and invalid labels."""
    found = {}
    fp = server_lme_fingerprint() if fields == RUN_KEY and judged else None
    for row in io.read(path):
        key = tuple(row[k] for k in fields)
        if key not in expected:
            if strict_tasks is True or row["task"] in strict_tasks:
                raise RuntimeError(f"Unexpected key in {path}: {key}")
            continue
        if key in found:
            raise RuntimeError(f"Duplicate key in {path}: {key}")
        if fields == RUN_KEY:
            ok, reason = validate_run_row(row, require_judged=judged, lme_fp=fp)
        else:
            ok, reason = protocol.matches_versions(row) and isinstance(row.get("text"), str), "invalid summary"
        if not ok:
            raise RuntimeError(f"{reason} in {path}: {key}")
        found[key] = row["success"] if scores_only else row
    if len(found) != len(expected):
        raise RuntimeError(f"Incomplete {path}: missing {len(expected) - len(found)}/{len(expected)} keys")
    return found


def _merge_seed(path, fields, rows):
    # Share the native append/judge lock so a concurrent append survives replacement.
    with locked(Path(str(path) + ".update.lock")):
        missing = rows.copy()
        seen = set()
        for row in io.read(path):
            key = tuple(row[k] for k in fields)
            if key in seen or (key in rows and row != rows[key]):
                raise RuntimeError(f"Duplicate or conflicting seed key in {path}: {key}")
            seen.add(key)
            missing.pop(key, None)
        if missing:
            io._replace(path, chain(io.read(path), missing.values()))
        return len(missing)


def seed_e16_from_e4(variant, tasks=None, *, write=False):
    """R6 reuses the 6×6 block, R5 all summaries, and R2 only source-independent LME."""
    selected = task_list(tasks)
    if variant == "R2":
        selected = (LME,)
    elif variant not in ("R5", "R6"):
        raise ValueError(f"{variant} has no E4 seed")
    cfg = run.exp_cfg("E16", variant)
    exp = f"E16_{variant}"
    cond, = cfg["conditions"]
    matrix = config.model_group("matrix")
    cohorts = cohort(cfg, selected, "S")
    root = config.RESULTS / exp
    seed = []
    with default_server_runtime():
        for filename, fields, src_cond, dst_cond, readers in (
            ("summaries.jsonl", SUMMARY_KEY, DEFAULT_SUMMARY, cond.summary_condition, None),
            ("runs.jsonl", RUN_KEY, "default", cond.name, matrix),
        ):
            if fields == RUN_KEY and variant == "R5":
                continue
            expected = matrix_keys(cohorts, src_cond, matrix, readers)
            rows = checked_rows(config.RESULTS / "E4" / filename, fields, expected)
            # Native run.stage_write/read stamp exp="E16"; the variant is in the directory/manifest.
            restamped = {(dst_cond, *k[1:]): dict(r, exp="E16", condition=dst_cond) for k, r in rows.items()}
            seed.append((root / filename, fields, restamped))
        report = {"exp": exp, "tasks": list(selected), "n_per_task": cfg["n_per_task"],
                  "summaries_seeded": len(seed[0][2]), "runs_seeded": len(seed[1][2]) if len(seed) == 2 else 0}
        if write:
            with locked(root / "seed.lock"):
                for t, insts in cohorts.items():
                    protocol.guard(exp, cfg, t, insts, task_limit(variant, t, cfg["n_per_task"]))
                manifest = dict(report, seeded_from="E4")
                for path, fields, rows in seed:
                    report[path.stem + "_added"] = _merge_seed(path, fields, rows)
                if variant == "R2":
                    path = root / "lme_seed.json"
                    if not path.exists() or json.loads(path.read_text()) != manifest:
                        write_json(path, manifest)
    return report


def _game_key(path):
    # The mounted ALFWorld root can differ across machines.
    return str(path).split("json_2.1.1/")[-1]


def _pilot(task):
    path = config.DATA / "instances" / task.name / "dev.jsonl"
    dev = load_instances(path)
    if len(dev) != task.cfg["n_dev"] or len({i.instance_id for i in dev}) != len(dev):
        raise RuntimeError(f"Missing or incomplete frozen pilot in {path}")
    return dev


def _train_candidates(task):
    path = config.data_path(TRAIN_REL)
    if path.is_file():
        return task.load_raw_from(path)
    with zipfile.ZipFile(path.parent / "official_data.zip") as archive:
        member, = (f for f in archive.namelist() if Path(f).name == path.name)
        with archive.open(member) as stream:
            return [r for r in map(json.loads, stream) if r.get("answerable", True)
                    and len(r["question_decomposition"]) in task.cfg["hops"]]


def _source_candidates(task, pilot):
    rng = random.Random(config.load("tasks")["seed"])
    if task.name == "alfworld":
        excluded = {_game_key(i.meta["gamefile"]) for i in pilot}
        files = sorted(g for g in task.gamefiles() if _game_key(g) not in excluded)
        train = [g for g in files if "/train/" in g]
        rng.shuffle(train)
        return {g: g for g in [*(g for g in files if "/train/" not in g), *train]}

    seen_ids = {i.meta["raw"]["id"] for i in pilot}
    seen_questions = {norm_question(i.meta["raw"]["question"]) for i in pilot}
    pool = {}
    for split, rows in (("dev", task.load_raw()), ("train", _train_candidates(task))):
        rng.shuffle(rows)
        for row in rows:
            q = norm_question(row["question"])
            if row["id"] in seen_ids or q in seen_questions:
                continue
            seen_ids.add(row["id"])
            seen_questions.add(q)
            pool[row["id"]] = (split, row)
    return pool


def _solve(task, llm, candidate):
    if task.name == "musique":
        split, row = candidate
        ex, golds, statement, ep, env = task.source_episode(llm, row, "M2")
        reason, inst = task.evaluate_episode(ex, golds, statement, ep, env, source_split=split)
        return reason, ep, [inst] if inst is not None else []
    cfg = task.cfg
    env = alfworld.TWEnv(candidate, max_steps=cfg["source_max_steps"] + 5)
    try:
        statement = alfworld.task_statement_of(env.initial_obs)
        ep = run_react(llm, "M2", task.source_system(), statement, env, cfg["source_max_steps"])
    finally:
        env.close()
    if not ep.won or ep.parse_failures or len(ep.steps) < cfg["min_episode_steps"]:
        return "ineligible", ep, []
    return "eligible", ep, alfworld._cut_instances(cfg, candidate, statement, ep)


def _source_dir(task):
    return config.RESULTS / "E16_R2" / "source" / task


def _source_protocol(task, pilot, shards):
    return {"model": "M2", "source_protocol": task.source_protocol("M2"), "task": task.name,
            "pilot": protocol.digest([asdict(i) for i in pilot]), "shards": shards,
            "seed": config.load("tasks")["seed"], "n": run.exp_cfg("E16", "R2")["n_per_task"]}


def source_shard(task_name, index=0, shards=SOURCE_SHARDS, workers=4):
    """Consume each shard in candidate order. Persist successes and failures across retries."""
    if task_name not in AGENT_TASKS:
        raise ValueError(f"No source agent for {task_name}")
    task = tasks.get(task_name)
    shards = 1 if task_name == "alfworld" else shards
    pilot = _pilot(task)
    plan = _source_protocol(task, pilot, shards)
    n = plan["n"]
    if not 0 <= index < shards <= n or workers < 1 or (task_name == "alfworld" and n % 2):
        raise ValueError(f"Invalid {task_name} source parameters: {index=}, {shards=}, {workers=}, {n=}")
    candidates = _source_candidates(task, pilot)
    ordered = list(candidates)
    # Pin content as well as candidate order. Stream digests to bound peak memory.
    digest = hashlib.sha256()
    for cid, candidate in candidates.items():
        digest.update(protocol.digest((cid, candidate)).encode())
    plan["candidates_hash"] = digest.hexdigest()
    root = _source_dir(task_name)
    with locked(root / "plan.lock"):
        path = root / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise RuntimeError(f"{task_name} source plan changed since workers started")
        if not path.exists():
            write_json(path, plan)

    target = n // 2 if task_name == "alfworld" else n // shards + int(index < n % shards)
    path = root / f"shard_{index:02d}.jsonl"
    signature = protocol.digest(plan)
    with locked(path.with_suffix(".lock")):
        ranks = list(range(index, len(ordered), shards))
        got = processed = 0
        for rec in io.read(path):
            if (processed >= len(ranks) or rec["rank"] != ranks[processed]
                    or rec["candidate"] != ordered[rec["rank"]] or rec["protocol"] != signature):
                raise RuntimeError(f"Invalid source checkpoint in {path}")
            processed += 1
            got += int(bool(rec["instances"]))
        if got < target:
            llm = LLM()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while got < target and processed < len(ranks):
                    batch = ranks[processed:processed + min(workers, target - got)]
                    for rank, (reason, ep, items) in zip(batch, pool.map(
                        lambda r: _solve(task, llm, candidates[ordered[r]]), batch
                    )):
                        for inst in items:
                            inst.split = "test"
                            inst.meta.update(source="M2", source_protocol=plan["source_protocol"])
                        io.append(path, {"rank": rank, "candidate": ordered[rank], "protocol": signature,
                                         "reason": reason, "episode": asdict(ep),
                                         "instances": [asdict(i) for i in items]})
                        processed += 1
                        got += int(bool(items))
        if got != target:
            raise RuntimeError(f"{task_name} shard {index}: {got}/{target} eligible M2 episodes")
        report = {"index": index, "protocol": signature, "processed": processed, "eligible": got}
        write_json(path.with_suffix(".done.json"), report)
        return report


def finalize_source(selected=None, *, write=False):
    """Verify every checkpoint and publish each immutable split by atomic replacement."""
    names = [t for t in task_list(selected) if t in AGENT_TASKS]
    if not names:
        raise ValueError("finalize-source requires an agent task")
    ready = {}
    for name in names:
        root = _source_dir(name)
        plan = json.loads((root / "plan.json").read_text())
        task = tasks.get(name)
        pilot = _pilot(task)
        current = _source_protocol(task, pilot, plan["shards"])
        if any(plan[k] != v for k, v in current.items()):
            raise RuntimeError(f"Stale {name} source plan")
        signature = protocol.digest(plan)
        by_rank = {}
        for index in range(plan["shards"]):
            path = root / f"shard_{index:02d}.jsonl"
            done = json.loads(path.with_suffix(".done.json").read_text())
            processed = eligible = 0
            for rec in io.read(path):
                rank = index + processed * plan["shards"]
                if rec["rank"] != rank or rec["protocol"] != signature:
                    raise RuntimeError(f"Invalid {name} shard {index} checkpoint")
                processed += 1
                if rec["instances"]:
                    if not rec["episode"]["won"] or rec["episode"]["parse_failures"] or rec["reason"] != "eligible":
                        raise RuntimeError(f"Ineligible episode in {path}")
                    by_rank[rank] = rec["instances"]
                    eligible += 1
            if done != dict(index=index, protocol=signature, processed=processed, eligible=eligible):
                raise RuntimeError(f"Incomplete {name} shard {index}")
        rows = [row for rank in sorted(by_rank) for row in by_rank[rank]]
        ids = {r["instance_id"] for r in rows}
        if len(rows) != plan["n"] or len(ids) != len(rows) or ids.intersection(i.instance_id for i in pilot):
            raise RuntimeError(f"Invalid {name} source cohort size, duplicate ID or pilot overlap")
        if any(r["task"] != name or r["split"] != "test" or r["meta"].get("source") != "M2"
               or r["meta"].get("source_protocol") != plan["source_protocol"] for r in rows):
            raise RuntimeError(f"Wrong source provenance in {name}")
        if name == "alfworld":
            cuts = defaultdict(list)
            for r in rows:
                cuts[_game_key(r["meta"]["gamefile"])].append(r["meta"]["cut"])
            if (any(sorted(c) != ["early", "late"] for c in cuts.values())
                    or set(cuts).intersection(_game_key(i.meta["gamefile"]) for i in pilot)):
                raise RuntimeError("Invalid ALFWorld cut pair or pilot game overlap")
        else:
            questions = {norm_question(r["meta"]["raw"]["question"]) for r in rows}
            if (len(questions) != len(rows) or questions.intersection(norm_question(i.meta["raw"]["question"]) for i in pilot)
                    or any(r["meta"]["hops"] not in (3, 4) or r["meta"]["source_split"] not in ("dev", "train") for r in rows)):
                raise RuntimeError("Invalid MuSiQue source split, hop count or duplicate/pilot question")
        ready[name] = rows

    def check_existing(path, rows):
        if path.exists() and list(io.read(path)) != rows:
            raise RuntimeError(f"Existing frozen split conflicts with M2 source: {path}")

    paths = {t: config.DATA / "instances" / t / "test_srcM2.jsonl" for t in ready}
    for t, rows in ready.items():
        check_existing(paths[t], rows)
    if write:
        for t, rows in ready.items():
            with locked(_source_dir(t) / "publish.lock"):
                check_existing(paths[t], rows)
                if not paths[t].exists():
                    io.write_all(paths[t], rows)
    return {t: {"instances": len(rows), "path": str(paths[t])} for t, rows in ready.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("det", "seed", "source", "finalize-source"))
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--tasks", "--task", nargs="+", choices=config.TASKS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--source-shards", type=int, default=SOURCE_SHARDS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--x1-max-seqs", type=int, default=4)
    add_dry_run_flags(ap)
    a = ap.parse_args()
    variant = a.variant or ("R2" if "source" in a.stage else "R6")
    if (a.stage in ("source", "finalize-source") and variant != "R2") or (a.stage == "det" and variant != "R6"):
        ap.error(f"{a.stage} is unavailable for {variant}")
    if a.stage == "source" and (len(a.tasks or []) != 1 or a.tasks[0] not in AGENT_TASKS):
        ap.error("A source worker requires --task alfworld or --task musique")
    with default_server_runtime():
        if a.stage == "seed":
            result = seed_e16_from_e4(variant, a.tasks, write=a.write)
        elif a.stage == "finalize-source":
            result = finalize_source(a.tasks, write=a.write)
        elif not a.write:
            result = {"tasks": a.tasks, "shard": a.shard, "workers": a.workers}
        elif a.stage == "source":
            result = source_shard(a.tasks[0], a.shard, a.source_shards, a.workers)
        else:
            result = run_model_determinism("X1", allowed_models=("X1",), workers=a.workers,
                                           max_num_seqs=a.x1_max_seqs, prefix="e16_r6_det")
    print(json.dumps({"mode": "write" if a.write else "dry-run", "variant": variant,
                      "stage": a.stage, **result}, indent=2))


if __name__ == "__main__":
    main()
