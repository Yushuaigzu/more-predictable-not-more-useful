"""MuSiQue-Ans train-split E1 expansion (Decision D2, 2026-12-05).

Samples official MuSiQue-Ans train-split 3/4-hop answerable candidates in a single
deterministic seed-13 shuffle order using the exact same source model S (Phi-4),
revised source prompt, BM25 top-2 environment, and eligibility rules as E1 dev.

Keeps the frozen 60-instance dev split untouched and records `source_split` provenance
(`dev` vs `train`) on every eligible instance. Builds a reserve test pool targeting
400 test instances total (92 reserved from official dev + >=308 from train); extra
eligible instances are held in reserve in fixed order until final pre-registered `n`
is chosen.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import sys
import time
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

from scripts.gpu_monitor import write_json
from idiolects import config, tasks
from idiolects.agent import Episode, Step
from idiolects.llm import LLM
from idiolects.schemas import Instance, io, load_instances

TRAIN_REL = "data/raw/musique/musique_ans_v1.0_train.jsonl"
AREA = config.RESULTS / "E1/musique_source_train"
DEV_AREA = config.RESULTS / "E1/musique_source_v2"
PLAN = AREA / "plan.json"
EPISODES = AREA / "source_episodes_train_S.jsonl"
QUEUE_DIR = PROJECT / "operations/idle_pool/queue"
DEFAULT_CANDIDATES = 3000
DEFAULT_SHARDS = 30
TARGET_TEST_CAPACITY = 400


def norm_question(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def shard_path(index: int) -> Path:
    return AREA / "shards" / f"{index:02d}.json"


def shard_slice(ordered_ids: list[str], index: int, n_shards: int) -> list[str]:
    """Contiguous partition in fixed shuffled order so prefix aggregation is exact."""
    total = len(ordered_ids)
    start = (index * total) // n_shards
    end = ((index + 1) * total) // n_shards
    return ordered_ids[start:end]


def ensure_train_extracted(train_path: Path) -> Path:
    if train_path.is_file():
        return train_path
    archive_path = train_path.parent / "official_data.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing {train_path} and {archive_path}; run scripts/download_data.py musique")
    lock_path = train_path.with_suffix(".extract.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not train_path.is_file():
            with zipfile.ZipFile(archive_path) as zf:
                member = next(n for n in zf.namelist() if n.endswith(train_path.name))
                tmp = train_path.with_suffix(train_path.suffix + f".{os.getpid()}.tmp")
                tmp.write_bytes(zf.read(member))
                tmp.replace(train_path)
    return train_path


def load_train_rows(task, train_path: Path | None = None, dev_path: Path | None = None) -> list[dict]:
    tpath = ensure_train_extracted(train_path or config.data_path(TRAIN_REL))
    dpath = dev_path or config.data_path(task.cfg["path"])
    if not dpath.is_file():
        raise FileNotFoundError(f"Missing official dev file {dpath}; refusing to skip dev-overlap filtering")
    dev_rows = task.load_raw_from(dpath)
    dev_ids = {r["id"] for r in dev_rows}
    dev_qs = {norm_question(r["question"]) for r in dev_rows}
    rows = task.load_raw_from(tpath)
    return [r for r in rows if r["id"] not in dev_ids and norm_question(r["question"]) not in dev_qs]


def verify_pinned_inputs(task, plan: dict, train_path: Path | None = None) -> Path:
    if task.source_protocol("S") != plan["protocol"]:
        raise RuntimeError("Source protocol changed since plan was pinned")
    dev_plan_path = DEV_AREA / "plan.json"
    if dev_plan_path.is_file():
        dev_plan = read_json(dev_plan_path)
        if dev_plan.get("protocol") != plan["protocol"]:
            raise RuntimeError("Train expansion protocol does not match pinned dev protocol")
    if not plan.get("dataset_sha256"):
        raise RuntimeError("Pinned plan is missing dataset_sha256")
    tpath = ensure_train_extracted(train_path or config.data_path(plan.get("dataset_path", TRAIN_REL)))
    actual_sha = hashlib.sha256(tpath.read_bytes()).hexdigest()
    if actual_sha != plan["dataset_sha256"]:
        raise RuntimeError(f"Train dataset SHA-256 mismatch: expected {plan['dataset_sha256']}, got {actual_sha}")
    return tpath


def make_plan(task, candidates: int = DEFAULT_CANDIDATES, shards: int = DEFAULT_SHARDS,
              train_path: Path | None = None, dev_path: Path | None = None,
              require_execution_id: bool = True) -> dict:
    tpath = ensure_train_extracted(train_path or config.data_path(TRAIN_REL))
    rows = load_train_rows(task, tpath, dev_path)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs found in MuSiQue train candidates")
    if candidates > len(ids) or shards < 1 or shards > candidates:
        raise ValueError(f"Invalid candidates={candidates} or shards={shards} for pool size {len(ids)}")
    seed = config.load("tasks")["seed"]
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    selected = shuffled[:candidates]
    by_id = {r["id"]: len(r["question_decomposition"]) for r in rows}
    hop_counts = Counter(str(by_id[i]) for i in selected)
    model = config.models()["S"]
    execution_id = model.get("execution_id")
    if require_execution_id and not execution_id:
        raise RuntimeError("IDIOLECTS_MODEL_RUNTIME must pin S execution_id before preparing train plan")
    plan = dict(
        source_split="official_train",
        dataset_path=TRAIN_REL,
        dataset_sha256=hashlib.sha256(tpath.read_bytes()).hexdigest(),
        model=model["hf_id"],
        revision=model["revision"],
        execution_id=execution_id,
        protocol=task.source_protocol("S"),
        seed=seed,
        top_k=task.cfg["top_k"],
        max_actions=task.cfg["source_max_steps"],
        prompt=task.source_system(),
        total_eligible_pool_candidates=len(ids),
        candidates=len(selected),
        slice_start=0,
        slice_end=len(selected),
        shards=shards,
        shard_partition="contiguous",
        target_test_capacity=TARGET_TEST_CAPACITY,
        selected_by_hops=dict(sorted(hop_counts.items())),
        full_shuffle_sha256=hashlib.sha256("\n".join(shuffled).encode("utf-8")).hexdigest(),
        ordered_ids=selected,
    )
    dev_plan_path = DEV_AREA / "plan.json"
    if dev_plan_path.is_file() and read_json(dev_plan_path).get("protocol") != plan["protocol"]:
        raise RuntimeError("Train plan protocol disagrees with pinned official dev protocol")
    return plan


def prepare(candidates: int = DEFAULT_CANDIDATES, shards: int = DEFAULT_SHARDS) -> dict:
    AREA.mkdir(parents=True, exist_ok=True)
    (AREA / "shards").mkdir(exist_ok=True)
    actual = make_plan(tasks.get("musique"), candidates=candidates, shards=shards)
    if PLAN.exists() and read_json(PLAN) != actual:
        raise RuntimeError("Pinned train expansion plan differs from current inputs")
    write_json(PLAN, actual)
    print(f"Pinned {actual['candidates']} MuSiQue train candidates across {actual['shards']} contiguous shards, "
          f"hops={actual['selected_by_hops']}, protocol={actual['protocol']}")
    return actual


def load_train_cache(protocol_hash: str) -> dict[str, Episode]:
    out: dict[str, Episode] = {}
    for row in io.read(EPISODES):
        if row.get("protocol_hash") != protocol_hash:
            continue
        steps = [Step(**s) for s in row["steps"]]
        out[row["instance_id"]] = Episode(steps, row["won"], row["answer"], row.get("parse_failures", 0))
    return out


def record_train_episode(instance_id: str, ep: Episode, plan: dict) -> None:
    row = dict(
        task="musique",
        source_split="train",
        source="S",
        model_revision=plan["revision"],
        execution_id=plan["execution_id"],
        protocol_hash=plan["protocol"],
        instance_id=instance_id,
        won=ep.won,
        answer=ep.answer,
        parse_failures=ep.parse_failures,
        steps=[dataclasses.asdict(s) for s in ep.steps],
    )
    io.append(EPISODES, row)


def source_shard(index: int, workers: int = 8) -> dict:
    task = tasks.get("musique")
    plan = read_json(PLAN)
    if not 0 <= index < plan["shards"]:
        raise RuntimeError(f"Invalid shard index {index}")
    tpath = verify_pinned_inputs(task, plan)
    ids = shard_slice(plan["ordered_ids"], index, plan["shards"])
    raw = {r["id"]: r for r in load_train_rows(task, train_path=tpath)}
    target = shard_path(index)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX)
        cache = load_train_cache(plan["protocol"])
        processed = set(ids) & cache.keys()
        won = sum(int(cache[i].won) for i in processed)

        def checkpoint() -> dict:
            state = dict(
                index=index,
                source_split="train",
                protocol=plan["protocol"],
                total=len(ids),
                completed=len(processed),
                exact_match=won,
                done=len(processed) == len(ids),
                host=socket.gethostname(),
                checked_at=time.time(),
            )
            write_json(target, state)
            return state

        state = checkpoint()
        missing = [i for i in ids if i not in processed]
        if missing:
            llm = LLM()

            def sample(cid: str):
                return task.source_episode(llm, raw[cid], "S")[3]

            errors = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(sample, cid): cid for cid in missing}
                for future in as_completed(futures):
                    cid = futures[future]
                    try:
                        ep = future.result()
                    except Exception as error:
                        errors.append((cid, repr(error)))
                        continue
                    record_train_episode(cid, ep, plan)
                    processed.add(cid)
                    won += int(ep.won)
                    state = checkpoint()
            if errors:
                raise RuntimeError(f"{len(errors)} train source episodes need retry; first: {errors[0]}")
        print(f"Train shard {index:02d}: {len(processed)}/{len(ids)} complete (EM={won})", flush=True)
        write_status(plan)
        return state


def summarize_shards(plan: dict) -> dict:
    states = [read_json(shard_path(i)) for i in range(plan["shards"]) if shard_path(i).is_file()]
    for s in states:
        expected_len = len(shard_slice(plan["ordered_ids"], s["index"], plan["shards"]))
        if s["protocol"] != plan["protocol"] or s["total"] != expected_len:
            raise RuntimeError(f"Incompatible shard checkpoint {s['index']}")
    return dict(
        source_split="train",
        candidates=len(plan["ordered_ids"]),
        completed=sum(s["completed"] for s in states),
        exact_match=sum(s["exact_match"] for s in states),
        finished_shards=sum(int(s["done"]) for s in states),
        total_shards=plan["shards"],
        protocol=plan["protocol"],
    )


def write_status(plan: dict) -> dict:
    AREA.mkdir(parents=True, exist_ok=True)
    with (AREA / "status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        st = dict(**summarize_shards(plan), checked_at=time.time())
        write_json(AREA / "status.json", st)
        return st


def aggregate() -> dict:
    """Offline replay of the contiguous gap-free train prefix + combined dev/train reserve pool."""
    task = tasks.get("musique")
    plan = read_json(PLAN)
    tpath = verify_pinned_inputs(task, plan)
    progress = summarize_shards(plan)

    # Require frozen dev split so pilot items can never leak into the test reserve pool.
    dev_inst_path = config.instances_path("musique", "dev")
    if not dev_inst_path.is_file():
        raise FileNotFoundError(f"Missing frozen dev split {dev_inst_path}; refusing to build test reserve pool")
    dev_frozen = load_instances(dev_inst_path)
    if len(dev_frozen) != task.cfg["n_dev"]:
        raise RuntimeError(f"Expected {task.cfg['n_dev']} frozen dev instances, found {len(dev_frozen)}")

    cache = load_train_cache(plan["protocol"])
    raw = {r["id"]: r for r in load_train_rows(task, train_path=tpath)}
    replay = LLM(offline=True)

    # Determine the longest gap-free completed prefix and reconcile against contiguous finished shards.
    ordered = plan["ordered_ids"]
    contiguous_end = 0
    while contiguous_end < len(ordered) and ordered[contiguous_end] in cache:
        contiguous_end += 1
    total_cached = sum(1 for cid in ordered if cid in cache)
    has_gaps = total_cached > contiguous_end

    contiguous_finished_shards = 0
    for i in range(plan["shards"]):
        sp = shard_path(i)
        if not sp.is_file():
            break
        s = read_json(sp)
        s_ids = shard_slice(ordered, i, plan["shards"])
        if s.get("protocol") != plan["protocol"] or not s.get("done") or s.get("completed") != len(s_ids):
            break
        if any(cid not in cache for cid in s_ids):
            raise RuntimeError(f"Shard {i:02d} checkpoint claims done but episodes are missing from {EPISODES}")
        if sum(int(cache[cid].won) for cid in s_ids) != s.get("exact_match"):
            raise RuntimeError(f"Shard {i:02d} exact_match disagrees with saved episodes")
        contiguous_finished_shards += 1

    # Cap publication strictly at the reconciled contiguous finished shards so unfinished shards never leak into reserve outputs.
    verified_prefix_end = sum(len(shard_slice(ordered, i, plan["shards"])) for i in range(contiguous_finished_shards))
    assert verified_prefix_end <= contiguous_end

    selection = Counter()
    train_eligible: list[Instance] = []
    wins = 0
    for cid in ordered[:verified_prefix_end]:
        ep = cache[cid]
        wins += int(ep.won)
        ex, golds, ts, ep_out, env = task.source_episode(replay, raw[cid], "S", cached=ep)
        reason, inst = task.evaluate_episode(ex, golds, ts, ep_out, env, source_split="train")
        selection[reason] += 1
        if inst is not None:
            train_eligible.append(inst)
    if replay.calls:
        raise RuntimeError("Offline aggregation unexpectedly attempted live LLM calls")

    io.write_all(AREA / "eligible_train.jsonl", train_eligible)

    # Combine with reserved dev-eligible instances (official dev eligible minus frozen dev)
    dev_frozen_ids = {x.instance_id for x in dev_frozen}
    dev_frozen_qs = {norm_question(x.meta["raw"]["question"]) for x in dev_frozen}
    dev_elig_path = DEV_AREA / "eligible.jsonl"
    if not dev_elig_path.is_file():
        raise FileNotFoundError(f"Missing dev eligible pool {dev_elig_path}")
    dev_all_eligible = load_instances(dev_elig_path)

    combined: list[Instance] = []
    seen_ids = set(dev_frozen_ids)
    seen_qs = set(dev_frozen_qs)
    dev_reserved_count = 0
    for inst in dev_all_eligible:
        q = norm_question(inst.meta["raw"]["question"])
        if inst.instance_id in seen_ids or q in seen_qs:
            continue
        inst.meta["source_split"] = "dev"
        seen_ids.add(inst.instance_id)
        seen_qs.add(q)
        combined.append(inst)
        dev_reserved_count += 1

    train_added_count = 0
    for inst in train_eligible:
        q = norm_question(inst.meta["raw"]["question"])
        if inst.instance_id in seen_ids or q in seen_qs:
            continue
        inst.meta["source_split"] = "train"
        seen_ids.add(inst.instance_id)
        seen_qs.add(q)
        combined.append(inst)
        train_added_count += 1

    # Hard leakage assertion: zero overlap with frozen dev IDs or normalized questions.
    if any(x.instance_id in dev_frozen_ids or norm_question(x.meta["raw"]["question"]) in dev_frozen_qs for x in combined):
        raise RuntimeError("Leakage check failed: frozen dev item appeared in test reserve pool")

    io.write_all(AREA / "test_reserve_pool.jsonl", combined)
    prefix_complete_to_shard = contiguous_finished_shards > 0 and verified_prefix_end > 0
    summary = dict(
        **progress,
        evaluated=total_cached,
        contiguous_prefix_completed=contiguous_end,
        verified_prefix_completed=verified_prefix_end,
        contiguous_finished_shards=contiguous_finished_shards,
        has_gaps=has_gaps,
        train_exact_match=wins,
        train_eligible=len(train_eligible),
        train_unique_added=train_added_count,
        train_exclusions=dict(selection),
        train_eligible_by_hops=dict(Counter(str(x.meta["hops"]) for x in train_eligible)),
        dev_frozen=len(dev_frozen),
        dev_reserved_eligible=dev_reserved_count,
        combined_test_reserve=len(combined),
        combined_by_split=dict(Counter(x.meta["source_split"] for x in combined)),
        combined_by_hops=dict(Counter(str(x.meta["hops"]) for x in combined)),
        target_test_capacity=plan["target_test_capacity"],
        ready_for_400_test=prefix_complete_to_shard and len(combined) >= plan["target_test_capacity"],
        ready_for_300_test=prefix_complete_to_shard and len(combined) >= 300,
        checked_at=time.time(),
    )
    write_json(AREA / "summary.json", summary)
    return summary


def enqueue(priority: int = 15, queue_dir: Path | None = None) -> list[str]:
    plan = read_json(PLAN)
    qdir = queue_dir or QUEUE_DIR
    qdir.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(plan["shards"]):
        name = f"E1_musique_train_{i:02d}"
        spec = {
            "name": name,
            "model": "S",
            "task": "musique",
            "priority": priority,
            "dtype": "half",
            "max_num_seqs": 8,
            "max_num_batched_tokens": 1024,
            "memory_utilization": 0.85,
            "min_gpu_mem_mb": 40000,
            "reuse_group": "E1_musique_train",
            "cmd": ["$PYTHON", "-u", "scripts/run_musique_train_expansion.py", "--shard", str(i)],
            "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/musique_source_train/shard_{i:02d}.sqlite"},
            "done_file": f"results/E1/musique_source_train/shards/{i:02d}.json",
            "done_key": "done",
            "done_protocol": plan["protocol"],
        }
        write_json(qdir / f"{name}.json", spec)
        names.append(name)
    print(f"Enqueued {len(names)} jobs ({names[0]} .. {names[-1]}) in {qdir}")
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description="MuSiQue-Ans train-split E1 expansion (Decision D2).")
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--enqueue", action="store_true")
    modes.add_argument("--shard", type=int)
    modes.add_argument("--aggregate", action="store_true")
    ap.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    ap.add_argument("--shards", type=int, default=DEFAULT_SHARDS)
    ap.add_argument("--priority", type=int, default=15)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.prepare:
        prepare(candidates=args.candidates, shards=args.shards)
    elif args.enqueue:
        enqueue(priority=args.priority)
    elif args.shard is not None:
        source_shard(args.shard, workers=args.workers)
    else:
        print(json.dumps(aggregate(), indent=2))


if __name__ == "__main__":
    main()
