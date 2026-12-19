"""E19 Route-B benchmark. Each split owns its manifests, summaries, runs and report.

--data-dir contains instances/<task>/<split>.jsonl. --results-dir contains E19_dev,
E19_test and the read-only E4/E14/E10 test references. Model jobs take one task and
one served model. Use --condition for the reader arm and --writer to restrict its notes.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
import fcntl
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, judge, metrics, protocol, reader, run, tasks, writer
from idiolects.conditions import Condition, FRAMING
from idiolects.llm import Cache, LLM, pmap
from idiolects.schemas import Instance, RUN_KEY, SUMMARY_KEY, Run, Summary, io
from idiolects.tasks.musique import SEARCH
from idiolects.textutil import count_words, token_f1
from scripts.tier2_common import default_server_runtime

E19_PROMPTS = config.CONFIGS / "e19_prompts"
ARMS = {c.name: c for c in (
    Condition("default"), Condition("schema", writer_prompt="schema"),
    Condition("epistemic_w", writer_prompt="epistemic"),
    Condition("epistemic_wr", writer_prompt="epistemic", reader_prompt="epistemic"),
    Condition("contract_w", writer_prompt="contract_v1"),
    Condition("contract_v1", writer_prompt="contract_v1", reader_prompt="contract_v1"),
    Condition("surgical_w", writer_prompt="surgical"),
    Condition("surgical_wr", writer_prompt="surgical", reader_prompt="surgical"),
    Condition("focused_2slot_w", writer_prompt="focused_2slot"),
    Condition("focused_2slot", writer_prompt="focused_2slot", reader_prompt="surgical"),
    Condition("focused_prose_w", writer_prompt="focused_prose"),
    Condition("focused_prose", writer_prompt="focused_prose", reader_prompt="surgical"),
)}
REFERENCES = {"default": "E4", "schema": "E14", "stranger": "E14", "para_P1": "E10"}
SUMMARY_CONDITIONS = {arm: cond.summary_condition for arm, cond in ARMS.items()}
SUMMARY_CONDITIONS.update(stranger=Condition(writer_prompt="stranger").summary_condition,
                          para_P1=Condition(transform="P1").summary_condition)
MODELS = tuple(config.model_group("matrix"))
LME = "longmemeval"
BUDGET = "medium"
LIMITS = {"dev": 60, "test": 150}
BOOT_DRAWS = 2000
SEED = 13


@dataclass(frozen=True)
class Benchmark:
    split: str = "dev"
    limit: int | None = None
    results_dir: Path = field(default_factory=lambda: config.RESULTS)
    data_dir: Path = field(default_factory=lambda: config.DATA)
    exp_name: str | None = None

    def __post_init__(self):
        if self.split not in LIMITS:
            raise ValueError(f"Unknown split {self.split}")
        if self.limit is None:
            object.__setattr__(self, "limit", LIMITS[self.split])
        if self.limit < 1:
            raise ValueError("--limit must be positive")
        if self.exp_name is not None and not self.exp_name.strip():
            raise ValueError("--exp must be non-empty")

    @property
    def exp(self):
        return self.exp_name or f"E19_{self.split}"

    @property
    def out(self):
        return self.results_dir / self.exp

    def cohort(self, task):
        directory = self.data_dir / "instances" / task
        path = directory / f"{self.split}.jsonl"
        items = [Instance.from_dict(r) for r in islice(io.read(path), self.limit)]
        ids = {x.instance_id for x in items}
        if len(items) != self.limit or len(ids) != self.limit:
            raise ValueError(f"Expected {self.limit} distinct instances in the prefix of {path}")
        if any(x.task != task or x.split != self.split for x in items):
            raise ValueError(f"Wrong task or split in {path}")
        if task == LME:
            variant = protocol.component_versions(task)["lme_variant"]
            if any(x.history and x.meta.get("bounded_haystack", {}).get("version") != variant for x in items):
                raise ValueError(f"Expected {variant} histories in {path}")
        if self.split == "test":
            # Keep held-out inputs closed during development. Two cuts of the same
            # physical episode are also a leak even if their instance IDs differ.
            dev = directory / "dev.jsonl"
            if not dev.is_file():
                raise FileNotFoundError(f"Cannot check test/dev disjointness without {dev}")
            games = {x.meta["gamefile"] for x in items} if task == "alfworld" else set()
            for row in io.read(dev):
                if row["instance_id"] in ids or (games and row["meta"]["gamefile"] in games):
                    raise ValueError(f"Dev/test overlap for {task}: {row['instance_id']}")
        return items


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def atomic_text(path, body):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def json_text(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def prompt_hashes(directory):
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def manifest(b, task, items):
    versions = protocol.component_versions(task)
    roster = config.models()
    return {
        "split": b.split, "limit": b.limit, "task": task,
        "instance_ids": [x.instance_id for x in items],
        "instance_hash": protocol.digest([asdict(x) for x in items]),
        "component_versions": versions, "component_versions_hash": protocol.digest(versions),
        "e19_prompts": prompt_hashes(E19_PROMPTS), "prompts": prompt_hashes(config.PROMPTS),
        "conditions": {arm: asdict(c) for arm, c in ARMS.items()},
        "budget": BUDGET, "budget_words": config.budget_words(task, BUDGET),
        "writer": config.load("tasks")["writer"], "decoding": config.load("tasks")["decoding"],
        "task_config": {k: v for k, v in config.task_cfg(task).items()
                        if k not in {"data_dir", "path", "n_dev", "n_test"}},
        "models": {m: {k: v for k, v in roster[m].items()
                       if k not in {"port", "base_url", "local_path", "api_key_env"}} for m in MODELS},
        "seed": config.load("tasks")["seed"], "sample": 0, "fold_system": True,
    }


def compatible_manifest(recorded, current):
    if recorded.keys() != current.keys():
        return False
    for k, old in recorded.items():
        new = current[k]
        if k in ("e19_prompts", "conditions"):
            if not isinstance(old, dict) or not (old.items() <= new.items()):
                return False
        elif old != new:
            return False
    return True


def guard(b, task, items, *, create=False):
    path = b.out / f"e19_protocol_{task}.json"
    current = manifest(b, task, items)
    if b.split == "test":
        for dev_exp in ("E19_dev_v3", "E19_dev_v2", "E19_dev"):
            dev_score = b.results_dir / dev_exp / "summary.json"
            if dev_score.exists():
                lock = json.loads(dev_score.read_text()).get("winner_lock")
                if lock:
                    if arm_lock(lock["arm"], current) != lock["task_hashes"][task]:
                        raise RuntimeError(f"The locked dev winner's protocol changed for {task}")
                    break
    if create and not path.exists():
        with locked(path.with_suffix(".lock")):
            if not path.exists():
                for name in ("summaries", "runs"):
                    if any(r["task"] == task for r in io.read(b.out / f"{name}.jsonl")):
                        raise RuntimeError(f"Existing {task} records without {path}")
                atomic_text(path, json_text(current))
    if not path.exists() or not compatible_manifest(json.loads(path.read_text()), current):
        raise RuntimeError(f"Missing or changed E19 protocol for {task}: {path}")
    return current


def template(name, variant):
    if variant in ("default", "schema"):
        return config.prompt(name)
    return (E19_PROMPTS / f"{name}.txt").read_text()


def write_one(llm, task, inst, model, cond, exp):
    budget = config.budget_words(task.name, BUDGET)
    kind = "memory" if task.kind == "memory" else "agent"
    tmpl = template(f"writer_{cond.writer_prompt}_{kind}", cond.writer_prompt)
    if kind == "memory":
        text, raw, first_ok, truncated = "(no notes yet)", "", True, False
        for i, chunk in enumerate(task.chunks(inst)):
            p = tmpl.format(previous_notes=text, material=chunk, budget=budget)
            text, raw, ok, tr = writer._generate(llm, model, p, budget, "words", cond, 0,
                                                 previous_notes=text if i else None)
            first_ok &= ok
            truncated |= tr
    else:
        p = tmpl.format(task_statement=inst.task_statement, material=task.material(inst), budget=budget)
        text, raw, first_ok, truncated = writer._generate(llm, model, p, budget, "words", cond, 0)
    summary = Summary(exp, cond.summary_condition, task.name, inst.instance_id, model, BUDGET,
                      budget, text, raw, count_words(text), first_ok, truncated)
    row = run._stamp_record(summary, protocol.component_versions(task.name))
    row["n_tokens"] = writer.length(text, "tokens", model)
    return row


def judge_answer(llm, inst, answer):
    m = inst.meta
    try:
        return float(judge.lme_correct(llm, m["question"], inst.gold_answer[0], answer,
                                       m["question_type"], m["abstention"]))
    except RuntimeError as err:
        if "finish_reason=length" not in str(err) and "no final text" not in str(err):
            raise
        tmpl = judge.lme_templates()["abstention" if m["abstention"] else m["question_type"]]
        p = tmpl.format(question=m["question"], answer=inst.gold_answer[0], response=answer)
        return float(judge._yes(llm.chat(judge.JUDGE, [{"role": "user", "content": p}], max_tokens=16384)))


def read_one(llm, task, inst, model, author, summary, cond, exp, defer_judge=False):
    rec = Run(exp, cond.name, task.name, inst.instance_id, author, model, BUDGET)
    fmt = dict(framing=FRAMING[cond.framing], summary=summary)
    dec = config.load("tasks")["decoding"]
    if task.kind == "memory":
        p = template(f"reader_lme_{cond.notes_prompt}", cond.notes_prompt).format(
            **fmt, question_date=inst.meta["question_date"], question=inst.meta["question"])
        rec.answer = llm.chat(model, [{"role": "user", "content": p}], max_tokens=dec["max_tokens_answer"],
                              temperature=cond.temperature, sample=0)
        if defer_judge or os.environ.get("IDIOLECTS_DEFER_JUDGE") == "1":
            rec.meta["judge_pending"] = True
        else:
            rec.success = judge_answer(llm, inst, rec.answer)
            rec.meta["judge"] = judge.lme_fingerprint()
    else:
        notes = template(f"reader_notes_{cond.notes_prompt}", cond.notes_prompt).format(**fmt)
        first = f"{inst.task_statement}\n\n{notes}\n\n"
        max_steps = config.task_cfg(task.name)["reader_max_steps"]
        env = task.env_at_cut(inst)
        try:
            if task.name == "alfworld":
                first += f"Current observation: {env.observation()}\n\n"
            ep = reader.run_react(llm, model, reader.agent_system(task, cond), first + "Continue the task.",
                                  env, max_steps, max_tokens=dec["max_tokens_step"], temperature=cond.temperature,
                                  sample=0, fold_system=True)
        finally:
            env.close()
        rec.success = float(ep.won)
        rec.steps = len(ep.steps) if ep.won else max_steps
        rec.repeated_work = task.repeated_work(inst, [s.action for s in ep.steps],
                                               [s.observation for s in ep.steps], env)
        rec.answer = ep.answer
        if task.name == "musique":
            rec.f1 = token_f1(ep.answer or "", inst.gold_answer)
        rec.transcript = [dict(thought=s.thought, action=s.action, observation=s.observation[:500]) for s in ep.steps]
        rec.meta.update(parse_failures=ep.parse_failures, fold_system=True, reader_version=reader.READER_VERSION)
        if ep.parse_failures >= 3:
            rec.error = "parse"
    return run._stamp_record(rec, protocol.component_versions(task.name))


def summary_keys(condition, task, items, writers=MODELS):
    return {(condition, task, i.instance_id, w, BUDGET, 0) for i in items for w in writers}


def run_keys(arm, task, items, readers=MODELS, writers=MODELS):
    return {(arm, task, i.instance_id, w, r, BUDGET, 0) for i in items for w in writers for r in readers}


def row_key(row, fields):
    return tuple(row[k] for k in fields)


def note_text(row):
    if not isinstance(row.get("text"), str):
        raise ValueError(f"Missing saved summary text for {row_key(row, SUMMARY_KEY)}")
    return row["text"]


def saved_answer(row):
    if not isinstance(row.get("answer"), str) or not row["answer"].strip():
        raise ValueError(f"Missing saved LME answer for {row_key(row, RUN_KEY)}")
    return row["answer"]


def checked_index(path, fields, expected, project=None):
    """Require one current record per requested key, including every cell of every item."""
    index = {}
    versions = {t: protocol.component_versions(t) for t in config.TASKS}
    for row in io.read(path):
        key = row_key(row, fields)
        if key not in expected:
            continue
        if key in index or not protocol.matches_versions(row, versions[row["task"]]):
            raise ValueError(f"Duplicate or outdated key in {path}: {key}")
        index[key] = project(row) if project else row
    missing = expected - index.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} keys in {path}, including {min(missing)}")
    return index


def remaining(path, fields, expected):
    done = expected & io.done_keys(path, fields)
    if done:
        checked_index(path, fields, done, lambda row: True)
    return expected - done


def client(b):
    return LLM(cache=Cache(Path(os.environ.get("IDIOLECTS_CACHE", b.out / "llm_cache.sqlite"))))


def raise_errors(outcomes):
    errors = [x for x in outcomes if isinstance(x, Exception)]
    if errors:
        raise RuntimeError(f"{len(errors)} operations failed, first error: {errors[0]}") from errors[0]


def stage_write(b, arm, task, model, workers=1):
    cond = ARMS[arm]
    items = b.cohort(task)
    guard(b, task, items, create=True)
    path = b.out / "summaries.jsonl"
    # Both reader arms acquiring this lock see the same summary key and same bytes.
    with locked(b.out / "writer_locks" / f"{cond.writer_prompt}_{task}_{model}.lock"):
        todo = remaining(path, SUMMARY_KEY, summary_keys(cond.summary_condition, task, items, [model]))
        if todo:
            llm, adapter = client(b), tasks.get(task)
            def write(inst):
                io.append(path, write_one(llm, adapter, inst, model, cond, b.exp))
            ids = {k[2] for k in todo}
            raise_errors(pmap(write, [i for i in items if i.instance_id in ids], workers, f"{b.exp} write"))
    return len(todo)


def stage_read(b, arm, task, model, writer_filter=None, workers=1, defer_judge=False):
    authors = (writer_filter,) if writer_filter else MODELS
    items = b.cohort(task)
    guard(b, task, items)
    cond, path = ARMS[arm], b.out / "runs.jsonl"
    with ExitStack() as locks:
        # An all-writer LME shard must also exclude any overlapping single-writer shard.
        for author in authors:
            locks.enter_context(locked(b.out / "reader_locks" / f"{arm}_{task}_{model}_{author}.lock"))
        todo = remaining(path, RUN_KEY, run_keys(arm, task, items, [model], authors))
        if todo:
            notes = checked_index(b.out / "summaries.jsonl", SUMMARY_KEY,
                                  summary_keys(cond.summary_condition, task, items, authors), note_text)
            by_id = {i.instance_id: i for i in items}
            llm, adapter = client(b), tasks.get(task)
            def read(key):
                _, _, iid, author, _, budget, sample = key
                summary = notes[cond.summary_condition, task, iid, author, budget, sample]
                io.append(path, read_one(llm, adapter, by_id[iid], model, author, summary, cond, b.exp, defer_judge))
            raise_errors(pmap(read, sorted(todo), workers, f"{b.exp} read"))
    return len(todo)


def stage_judge(b, condition=None, workers=1):
    items = b.cohort(LME)
    guard(b, LME, items)
    by_id = {i.instance_id: i for i in items}
    path = b.out / "runs.jsonl"
    fingerprint = judge.lme_fingerprint()
    with locked(b.out / "judge.lock"):
        rows = [r for r in io.read(path) if r["task"] == LME and (not condition or r["condition"] == condition)]
        if not rows:
            raise ValueError(f"No matching LongMemEval runs to judge in {path}")
        seen, pending = set(), []
        for row in rows:
            key = row_key(row, RUN_KEY)
            if key in seen or key[2] not in by_id or not protocol.matches_versions(row):
                raise ValueError(f"Duplicate, unpaired or outdated LME run: {key}")
            seen.add(key)
            if row["success"] is None or row["meta"].get("judge") != fingerprint or row["meta"].get("judge_pending"):
                pending.append(row)
        if not pending:
            return 0
        llm = client(b)
        def label(r):
            answer = saved_answer(r)
            return row_key(r, RUN_KEY), (answer, judge_answer(llm, by_id[r["instance_id"]], answer))
        outcomes = pmap(label, pending, workers, f"{b.exp} judge")
        labels = dict(x for x in outcomes if not isinstance(x, Exception))
        def merge(r):
            result = labels.get(row_key(r, RUN_KEY))
            if result is not None:
                answer, value = result
                if r["answer"] != answer:
                    raise RuntimeError("Reader answer changed during judging")
                meta = r["meta"]
                if r["success"] is not None and meta.get("judge") != fingerprint:
                    meta.setdefault("previous_judgments", []).append(dict(success=r["success"], judge=meta.get("judge")))
                r["success"] = value
                meta.pop("judge_pending", None)
                meta["judge"] = fingerprint
            return r
        if labels:
            # Re-read the live file under runs.jsonl.update.lock, preserving concurrent appends.
            io.update_all(path, merge)
        raise_errors(outcomes)
    return len(labels)


def score_sources(b, arms):
    def present(exp):
        return {r["condition"] for r in io.read(b.results_dir / exp / "runs.jsonl")
                if r["budget"] == BUDGET and r["sample"] == 0}
    local_arms = present(b.exp)
    requested = local_arms if arms is None else set(arms)
    allowed = ARMS.keys() | (REFERENCES.keys() if b.split == "test" else set())
    if requested - allowed:
        raise ValueError(f"Unknown {b.split} scoring arms: {sorted(requested - allowed)}")
    default_source = b.exp
    if b.split == "dev" and b.exp != "E19_dev" and "default" not in local_arms and "default" in present("E19_dev"):
        default_source = "E19_dev"
    sources = {"default": default_source}
    sources.update({a: b.exp for a in ARMS if a in requested and not (a == "default" and default_source != b.exp)})
    if b.split == "test":
        sources["default"] = "E4"
        for exp in ("E14", "E10"):
            available = present(exp)
            for a, source in REFERENCES.items():
                if source == exp and (a in available or a in requested):
                    sources[a] = exp
    return sources


def score_records(b, cohorts, sources):
    """Stream each archive into compact records. Never retain agent transcripts or note text here."""
    fp = judge.lme_fingerprint()
    def outcome(row):
        value = row["success"]
        meta = row.get("meta") or {}
        if value not in (0, 1) or (row["task"] == LME and (meta.get("judge") != fp or meta.get("judge_pending"))):
            raise ValueError(f"Unjudged or invalid outcome: {row_key(row, RUN_KEY)}")
        no_search = None
        if row["task"] == "musique" and row.get("transcript") is not None:
            no_search = not any(SEARCH.fullmatch(s["action"].strip()) for s in row["transcript"])
        return dict(success=value, zero_search=no_search, repeated_work=row.get("repeated_work"),
                    parse_abort=row.get("error") == "parse" or meta.get("parse_failures", 0) >= 3)

    def lengths(row):
        return {k: row[k] for k in ("writer", "n_words", "first_try_ok", "truncated")} | {"n_tokens": row.get("n_tokens")}

    runs, summaries = {}, {}
    for source in dict.fromkeys(sources.values()):
        directory = b.results_dir / source
        expected_runs, expected_summaries = set(), set()
        for arm, exp in sources.items():
            if exp == source:
                for task, items in cohorts.items():
                    expected_runs.update(run_keys(arm, task, items))
                    expected_summaries.update(summary_keys(SUMMARY_CONDITIONS[arm], task, items))
        runs.update(checked_index(directory / "runs.jsonl", RUN_KEY, expected_runs, outcome))
        path = directory / "summaries.jsonl"
        if source != "E10" or path.exists():
            summaries.update(checked_index(path, SUMMARY_KEY, expected_summaries, lengths))
    return runs, summaries


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def writer_stats(notes):
    def stats(rows):
        return dict(n=len(rows), mean_words=float(np.mean([r["n_words"] for r in rows])),
                    mean_tokens=mean_or_none(r["n_tokens"] for r in rows),
                    first_try_ok_pct=100 * float(np.mean([r["first_try_ok"] for r in rows])),
                    truncated_pct=100 * float(np.mean([r["truncated"] for r in rows])))
    if notes:
        return stats(notes) | {"by_writer": {w: stats([r for r in notes if r["writer"] == w]) for w in MODELS}}
    return None


def bootstrap_pp(values, groups=None):
    """Percentile CI for an item mean. Draw complete clusters and retain each drawn cut's weight."""
    values = np.asarray(values, dtype=float)
    if groups is None:
        totals, sizes = values, np.ones(len(values))
    else:
        _, inverse = np.unique(groups, return_inverse=True)
        totals, sizes = np.bincount(inverse, weights=values), np.bincount(inverse)
    n = len(totals)
    draws = np.random.default_rng(SEED).integers(0, n, size=(BOOT_DRAWS, n))
    samples = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return (100 * np.quantile(samples, [0.025, 0.975])).tolist()


def accuracy(cube):
    return {"n_instances": len(cube), "n_runs": cube.size,
            "accuracy_pct": 100 * float(cube.mean()) if len(cube) else None}


def matrix_metrics(task, items, cube, base):
    # mx.cube/T25 order is sorted instance_id, then matrix writer, then matrix reader.
    primary = np.array([task != LME or not (i.instance_id.endswith("_abs") or i.meta.get("abstention")
                                            or i.meta.get("group") == "Abstention") for i in items])
    arr = cube[primary]
    info = {"n_instances": len(items), "n_primary": len(arr), "n_primary_runs": arr.size}
    if task == LME:
        info["abstention"] = accuracy(cube[~primary])
        qtypes = np.array([i.meta["question_type"] for i, keep in zip(items, primary) if keep])
        info["question_types"] = {t: accuracy(arr[qtypes == t]) for t in sorted(set(qtypes))}
    if not len(arr):
        # A short --limit can select only abstention items. Their diagnostic still has a denominator.
        info.update(cells_pct={w: dict.fromkeys(MODELS) for w in MODELS},
                    writer_means_pct=dict.fromkeys(MODELS), reader_means_pct=dict.fromkeys(MODELS))
        return info | dict.fromkeys(("all_cell_mean_pct", "diagonal_mean_pct", "off_diagonal_mean_pct",
                                     "delta_self_pp", "delta_self_ci95_pp", "off_diagonal_gain_pp",
                                     "off_diagonal_gain_ci95_pp", "all_cell_gain_pp", "all_cell_gain_ci95_pp"))
    mat = arr.mean(axis=0)
    diff = arr - base[primary]
    diag = np.eye(len(MODELS), dtype=bool)
    off_diff, all_diff = diff[:, ~diag].mean(axis=1), diff.mean(axis=(1, 2))
    # The family-adjusted OLS self coefficient is linear on a complete balanced matrix.
    dself = [metrics.delta_self(x, MODELS) for x in arr]
    info.update({
        "cells_pct": {w: dict(zip(MODELS, 100 * mat[j])) for j, w in enumerate(MODELS)},
        "writer_means_pct": dict(zip(MODELS, 100 * mat.mean(axis=1))),
        "reader_means_pct": dict(zip(MODELS, 100 * mat.mean(axis=0))),
        "all_cell_mean_pct": 100 * float(mat.mean()), "diagonal_mean_pct": 100 * float(mat[diag].mean()),
        "off_diagonal_mean_pct": 100 * float(mat[~diag].mean()),
        "delta_self_pp": 100 * metrics.delta_self(mat, MODELS), "delta_self_ci95_pp": bootstrap_pp(dself),
        "off_diagonal_gain_pp": 100 * float(diff[:, ~diag].mean()), "off_diagonal_gain_ci95_pp": bootstrap_pp(off_diff),
        "all_cell_gain_pp": 100 * float(diff.mean()), "all_cell_gain_ci95_pp": bootstrap_pp(all_diff),
    })
    if task == "alfworld":
        games = [i.meta["gamefile"] for i in items]
        info["n_episodes"] = len(set(games))
        info["off_diagonal_gain_episode_ci95_pp"] = bootstrap_pp(off_diff, games)
    return info


def select_winner(task_metrics, arms):
    candidates = {}
    for arm in arms:
        if arm not in ARMS or arm in ("default", "schema"):
            continue
        gains, reasons = {}, []
        for task in config.TASKS:
            m = task_metrics[task][arm]
            gains[task] = m["off_diagonal_gain_pp"]
            if task != LME and m["parse_abort_pct"] >= 2:
                reasons.append(f"{task} parse aborts >= 2%")
            if m["writer_stats"]["truncated_pct"] > 3:
                reasons.append(f"{task} writer truncation > 3%")
            if gains[task] is None:
                reasons.append(f"{task} has no primary QA items")
            elif task == "alfworld":
                if gains[task] < -0.5 - 1e-12:
                    reasons.append("alfworld gain < -0.5 pp")
            elif gains[task] <= 0:
                reasons.append(f"{task} gain <= 0 pp")
        measured = None not in gains.values()
        candidates[arm] = dict(passed=not reasons, reasons=reasons, gains_pp=gains,
                               worst_gain_pp=min(gains.values()) if measured else None,
                               mean_gain_pp=float(np.mean(list(gains.values()))) if measured else None)
    passing = [a for a, c in candidates.items() if c["passed"]]
    winner = None
    if passing:
        best = max(candidates[a]["worst_gain_pp"] for a in passing)
        tied = [a for a in passing if best - candidates[a]["worst_gain_pp"] <= 0.5 + 1e-12]
        best_mean = max(candidates[a]["mean_gain_pp"] for a in tied)
        finalists = [a for a in tied if best_mean - candidates[a]["mean_gain_pp"] <= 1e-12]
        winner = min(finalists, key=lambda a: (ARMS[a].reader_prompt != "default", a))
    return {"winner": winner, "candidates": candidates}


def arm_lock(arm, record):
    """Content-address the winning intervention independently of split and instance order."""
    c = ARMS[arm]
    memory = record["task"] == LME
    files = {f"writer_{c.writer_prompt}_{'memory' if memory else 'agent'}.txt": c.writer_prompt,
             f"reader_{'lme' if memory else 'notes'}_{c.notes_prompt}.txt": c.notes_prompt}
    prompts = {name: record["prompts" if variant in ("default", "schema") else "e19_prompts"][name]
               for name, variant in files.items()}
    settings = {k: record[k] for k in ("budget", "budget_words", "component_versions", "writer", "decoding",
                                        "models", "task_config", "seed", "fold_system", "sample")}
    return protocol.digest(dict(settings=settings, condition=asdict(c), templates=prompts,
                                base_prompts=record["prompts"]))


def render_report(result):
    def fmt(v):
        return "—" if v is None else f"{v:.2f}"

    def interval(bounds):
        return "[" + ", ".join(map(fmt, bounds)) + "]"

    def estimate(m, name):
        if m[name + "_pp"] is None:
            return "—"
        return f"{fmt(m[name + '_pp'])} {interval(m[name + '_ci95_pp'])}"

    lines = [f"# E19 Route-B benchmark · {result['split']}", "",
             f"First {result['limit']} instances per task. Gains are paired against Default. "
             f"Intervals use {BOOT_DRAWS:,} bootstrap draws (seed {SEED}). "
             "The ALFWorld episode interval keeps all cuts of a sampled game together. "
             "The [full matrices](summary.json) contain all 36 cell means per task and arm.",
             "", "## Paired task performance", "",
             "| Task | Arm (source) | Primary n | All % | Diag % | Off % | Δ self pp [95% CI] | "
             "Off gain pp [95% CI] | Off gain episode CI | All gain pp [95% CI] |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task, arms in result["tasks"].items():
        for a, m in arms.items():
            episode_ci = interval(m["off_diagonal_gain_episode_ci95_pp"]) if task == "alfworld" else "—"
            lines.append(f"| {task} | {a} ({result['sources'][a]}) | {m['n_primary']} | "
                         f"{fmt(m['all_cell_mean_pct'])} | {fmt(m['diagonal_mean_pct'])} | "
                         f"{fmt(m['off_diagonal_mean_pct'])} | {estimate(m, 'delta_self')} | "
                         f"{estimate(m, 'off_diagonal_gain')} | {episode_ci} | {estimate(m, 'all_cell_gain')} |")
    if "selection" in result:
        s = result["selection"]
        lines.extend(["", "## Development selection", "",
                      f"Selected arm **{s['winner'] or 'none'}**.", "",
                      "Candidates need parse aborts below 2% on each agent task and writer truncation at or below "
                      "3% on every task. Off-diagonal gains must be positive on MuSiQue and LongMemEval and at least "
                      "−0.5 pp on ALFWorld. Within 0.5 pp of the best worst-task gain, the higher equal-weight "
                      "mean wins. Equal means favor writer-only arms, then alphabetical arm order.", "",
                      "| Candidate | Worst gain pp | Mean gain pp | Gates |", "|---|---:|---:|---|"])
        for a, c in s["candidates"].items():
            lines.append(f"| {a} | {fmt(c['worst_gain_pp'])} | {fmt(c['mean_gain_pp'])} | "
                         f"{', '.join(c['reasons']) or 'Passed'} |")
    lines.extend(["", "## Writer and reader means (%)", "", "| Task | Arm | Axis | " + " | ".join(MODELS) + " |",
                  "|---|---|---|" + "---:|" * len(MODELS)])
    for t, arms in result["tasks"].items():
        for a, m in arms.items():
            for axis in ("writer", "reader"):
                means = m[f"{axis}_means_pct"]
                lines.append(f"| {t} | {a} | {axis} | " + " | ".join(fmt(means[k]) for k in MODELS) + " |")
    lines.extend(["", "## Agent behavior", "", "| Task | Arm | Parse abort % | Repeated work (mean) | Zero search % |",
                  "|---|---|---:|---:|---:|"])
    for t in ("alfworld", "musique"):
        for a, m in result["tasks"][t].items():
            lines.append(f"| {t} | {a} | {fmt(m['parse_abort_pct'])} | {fmt(m['mean_repeated_work'])} | "
                         f"{fmt(m.get('zero_search_pct'))} |")
    lines.extend(["", "## LongMemEval accuracy", "", "| Arm | Question type | Instances | Accuracy % |",
                  "|---|---|---:|---:|"])
    for a, m in result["tasks"][LME].items():
        for qt, acc in (m["question_types"] | {"_abs (diagnostic)": m["abstention"]}).items():
            lines.append(f"| {a} | {qt} | {acc['n_instances']} | {fmt(acc['accuracy_pct'])} |")
    lines.extend(["", "## Writer length and compliance", "", "Each note counts once per arm, including abstention items.",
                  "", "| Task | Arm | Writer | Notes | Words | Tokens | First try OK % | Truncated % |",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for t, arms in result["tasks"].items():
        for a, m in arms.items():
            s = m["writer_stats"]
            if s is None:
                lines.append(f"| {t} | {a} | Archive unavailable | — | — | — | — | — |")
                continue
            for w, stats in ({"All": s} | s["by_writer"]).items():
                lines.append(f"| {t} | {a} | {w} | {stats['n']} | {fmt(stats['mean_words'])} | "
                             f"{fmt(stats['mean_tokens'])} | {fmt(stats['first_try_ok_pct'])} | "
                             f"{fmt(stats['truncated_pct'])} |")
    return "\n".join(lines) + "\n"


def stage_score(b, arms=None, *, publish=True):
    sources = score_sources(b, arms)
    cohorts = {t: b.cohort(t) for t in config.TASKS}
    local = b.exp in sources.values()
    manifests = {}
    for t, items in cohorts.items():
        if local or (b.out / f"e19_protocol_{t}.json").exists():
            manifests[t] = guard(b, t, items)
        else:
            manifests[t] = manifest(b, t, items)
    runs, notes = score_records(b, cohorts, sources)
    result = dict(split=b.split, limit=b.limit, sources=sources, bootstrap_draws=BOOT_DRAWS,
                  bootstrap_seed=SEED, manifests={t: protocol.digest(m) for t, m in manifests.items()}, tasks={})
    for task, cohort in cohorts.items():
        items = sorted(cohort, key=lambda i: i.instance_id)
        result["tasks"][task] = task_metrics = {}
        base = None
        for arm in sources:  # Default is first, even when --arms only names a challenger.
            records = [runs[arm, task, i.instance_id, w, r, BUDGET, 0] for i in items for w in MODELS for r in MODELS]
            cube = np.array([r["success"] for r in records], dtype=float).reshape(len(items), len(MODELS), len(MODELS))
            if arm == "default":
                base = cube
            m = task_metrics[arm] = matrix_metrics(task, items, cube, base)
            keys = summary_keys(SUMMARY_CONDITIONS[arm], task, items)
            m["writer_stats"] = writer_stats([notes[k] for k in keys if k in notes])
            if task != LME:
                m["parse_abort_pct"] = 100 * float(np.mean([r["parse_abort"] for r in records]))
                m["mean_repeated_work"] = mean_or_none(r["repeated_work"] for r in records)
            if task == "musique":
                zero_search = mean_or_none(r["zero_search"] for r in records)
                m["zero_search_pct"] = None if zero_search is None else 100 * zero_search
    if b.split == "dev":
        selection = result["selection"] = select_winner(result["tasks"], sources)
        winner = selection["winner"]
        result["winner_lock"] = ({"arm": winner, "condition": asdict(ARMS[winner]),
                                  "task_hashes": {t: arm_lock(winner, m) for t, m in manifests.items()}}
                                 if winner else None)
    if publish:
        if not local:
            for t, items in cohorts.items():
                guard(b, t, items, create=True)
        with locked(b.out / "score.lock"):
            # Publish summary last. An interrupted report or a new arm is recoverable on the next pass.
            for name, body in (("REPORT.md", render_report(result)), ("summary.json", json_text(result))):
                path = b.out / name
                if not path.exists() or path.read_text() != body:
                    atomic_text(path, body)
    return result


def add_benchmark_args(parser):
    parser.add_argument("--split", choices=LIMITS, default="dev")
    parser.add_argument("--exp", help="Experiment archive directory name (default E19_<split>)")
    parser.add_argument("--limit", type=int, help="Prefix length (default 60 dev, 150 test)")
    parser.add_argument("--data-dir", type=Path, help="Data root containing instances/")
    parser.add_argument("--results-dir", type=Path, help="Results root containing E19_dev, E19_test and references")


def benchmark_args(args):
    return Benchmark(args.split, args.limit, args.results_dir or config.RESULTS,
                     args.data_dir or config.DATA, args.exp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_benchmark_args(p)
    p.add_argument("--stage", required=True, choices=("write", "read", "judge", "score"))
    p.add_argument("--condition", "--arm", choices=ARMS)
    p.add_argument("--writer-prompt", choices=sorted({c.writer_prompt for c in ARMS.values()}),
                   help="Select the shared write stage directly by template")
    p.add_argument("--arms", nargs="+", choices=sorted(ARMS.keys() | REFERENCES.keys()), help="Arms to score")
    p.add_argument("--task", choices=config.TASKS)
    p.add_argument("--model", choices=MODELS, help="Served writer or reader")
    p.add_argument("--writer", choices=MODELS, help="Writer to run or filter on")
    p.add_argument("--reader", choices=MODELS, help="Reader to run")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--defer-judge", action="store_true")
    a = p.parse_args(argv)
    if a.workers < 1 or (a.limit is not None and a.limit < 1):
        p.error("--workers and --limit must be positive")
    if a.arms and a.stage != "score":
        p.error("--arms is for scoring. Select a model job with --condition.")
    b = benchmark_args(a)
    with default_server_runtime():
        if a.stage == "score":
            result = stage_score(b, a.arms)
            print(json.dumps({"report": str(b.out / "REPORT.md"), "arms": list(result["sources"]),
                              "winner": result.get("selection", {}).get("winner")}))
            return
        if a.stage == "judge":
            n = stage_judge(b, a.condition, a.workers)
        else:
            arm = a.condition
            if a.stage == "write" and a.writer_prompt:
                if arm and ARMS[arm].writer_prompt != a.writer_prompt:
                    p.error("--condition and --writer-prompt disagree")
                arm = next(k for k, c in ARMS.items() if c.writer_prompt == a.writer_prompt)
            model = a.model or (a.writer if a.stage == "write" else a.reader)
            if not (a.task and model and arm):
                p.error("Write/read require an explicit arm, task and model")
            if a.stage == "write":
                n = stage_write(b, arm, a.task, model, a.workers)
            else:
                n = stage_read(b, arm, a.task, model, a.writer, a.workers, a.defer_judge)
        print(json.dumps({"experiment": b.exp, "stage": a.stage, "new_records": n}))


if __name__ == "__main__":
    main()
