"""Entry point.  python -m idiolects.run --exp E4 --stage write|read|score [--task T] [--variant R2]

Matrix experiments (E2-E5, E7, E10, E14-E17) share one pipeline:
  write  -> results/<exp>/summaries.jsonl   (one per task x instance x writer x budget x condition x sample)
  read   -> results/<exp>/runs.jsonl        (one per summary x reader; or reader-only bounds)
  score  -> results/cells/<TableID>.csv     (+ results/<exp>/glmm_input.csv for the R scripts)
Every stage resumes: finished keys are skipped. All model calls are cached.
Non-matrix experiments: E0 (checks), E1 (build), E6/E8/E9/E11/E12/E13 (analysis; see `--stage`).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import random
import os
from collections import defaultdict

from . import config, tasks
from . import writer as W
from .conditions import Condition
from .llm import LLM, pmap
from .schemas import RUN_KEY, SUMMARY_KEY, Instance, Run, Summary, io, load_instances


# ---- instances ---------------------------------------------------------------------------------
def instances(task: str, split: str, source: str = "S", n: int | None = None) -> list[Instance]:
    name = split if (source == "S" or task == "longmemeval") else f"{split}_src{source}"
    insts = load_instances(config.instances_path(task, name))
    if not insts:
        raise SystemExit(f"No instances for {task}/{name}. Run E1 first.")
    return insts[:n] if n else insts


def split_instances(insts, n_dev: int, n_test: int, seed: int = 13):
    """Keep episode cuts together; stratify both LME splits by question category."""
    if len(insts) < n_dev + n_test:
        raise ValueError(f"Only {len(insts)} usable instances, need {n_dev + n_test}")
    rng = random.Random(seed)
    if insts and insts[0].task == "longmemeval":
        strata = defaultdict(list)
        for x in sorted(insts, key=lambda x: x.instance_id):
            strata[x.meta["group"]].append(x)
        for group in sorted(strata):
            rng.shuffle(strata[group])
        def take(n):
            total = sum(len(v) for v in strata.values())
            quotas = {g: n * len(v) / total for g, v in strata.items()}
            counts = {g: int(q) for g, q in quotas.items()}
            for g in sorted(quotas, key=lambda g: (-(quotas[g] - counts[g]), g))[:n - sum(counts.values())]:
                counts[g] += 1
            result = []
            for g in sorted(strata):
                result += strata[g][:counts[g]]
                strata[g] = strata[g][counts[g]:]
            rng.shuffle(result)
            return result
        return take(n_dev), take(n_test)
    groups = defaultdict(list)
    for it in insts:
        groups[it.meta.get("gamefile", it.instance_id)].append(it)
    keys = sorted(groups)
    rng.shuffle(keys)
    dev, test = [], []
    for k in keys:
        if len(dev) < n_dev:
            dev += groups[k]
        elif len(test) < n_test:
            test += groups[k]
    if len(dev) != n_dev or len(test) != n_test:
        raise ValueError("Requested split sizes would separate cuts of the same episode")
    return dev, test


def build_instances(task_name: str, source: str = "S") -> None:
    """E1: run the source agent and split by episode group into dev / test."""
    if (task_name == "musique" and source == "S"
            and (config.RESULTS / "E1/musique_source_v2/plan.json").is_file()):
        from scripts.run_musique_resample import watch
        # Join the existing exhaustive run. A normal E1 invocation must not publish
        # the first 360 successes while the remaining candidates are outstanding.
        result = watch(wait_for_owner=True)
        if result["test_frozen"] < config.task_cfg(task_name)["n_test"]:
            raise ValueError(f"Uniform MuSiQue rerun yielded {result['unique_questions']} distinct eligible questions")
        return
    llm = LLM()
    t = tasks.get(task_name)
    insts = t.build(llm, source=source)
    save_instances(task_name, source, insts, t.source_log)


def save_instances(task_name, source, insts, source_log):
    """Publish a verified collection with the existing disjoint, seeded split."""
    cfg = config.task_cfg(task_name)
    dev, test = split_instances(insts, cfg["n_dev"], cfg["n_test"], config.load("tasks")["seed"])
    suffix = "" if source == "S" else f"_src{source}"
    old_dev = load_instances(config.instances_path(task_name, "dev" + suffix))
    if old_dev:
        old_ids = {x.instance_id for x in old_dev}
        lookup = {x.instance_id: x for x in insts}
        if not old_ids <= lookup.keys():
            raise RuntimeError("Previously frozen pilot instances are missing; do not silently redraw the pilot")
        if old_ids != {x.instance_id for x in dev}:
            dev = [lookup[x.instance_id] for x in old_dev]
            dev_groups = {x.meta.get("gamefile", x.instance_id) for x in dev}
            candidates = [x for x in insts if x.meta.get("gamefile", x.instance_id) not in dev_groups]
            _, test = split_instances(candidates, 0, cfg["n_test"], config.load("tasks")["seed"])
    for split, xs in [("dev", dev), ("test", test)]:
        for x in xs:
            x.split = split
        io.write_all(config.instances_path(task_name, split + suffix), xs)
    save_source_log(task_name, source, source_log)
    print(f"{task_name}: {len(test)} test, {len(dev)} dev instances "
          f"(needed {cfg['n_test']}, {cfg['n_dev']}); source episodes run: {len(source_log)}")


def save_source_log(task_name, source, source_log):
    suffix = "" if source == "S" else f"_src{source}"
    path = config.RESULTS / "E1" / f"source_log_{task_name}{suffix}.jsonl"
    io.write_all(path, ({"id": candidate, "won": won, "steps": steps}
                        for candidate, won, steps in source_log))


# ---- experiment config -------------------------------------------------------------------------
def exp_cfg(exp: str, variant: str | None = None) -> dict:
    cfg = dict(config.load("experiments")[exp])
    if variant:
        cfg.update(cfg["variants"][variant])
    cfg["writers"] = config.model_group(cfg.get("writers", []))
    cfg["readers"] = config.model_group(cfg.get("readers", []))
    cfg["conditions"] = [Condition.make(k, v) for k, v in cfg["conditions"].items()]
    cfg["tasks"] = cfg.get("tasks", config.TASKS)
    return cfg


def exp_dir_name(exp: str, variant: str | None) -> str:
    return f"{exp}_{variant}" if variant else exp


def _guard_task(exp, variant, cfg, task, limit):
    from .protocol import guard
    inputs = []
    for source in sorted({c.source for c in cfg["conditions"]}):
        inputs.extend(instances(task, cfg["split"], source, limit or cfg.get("n_per_task")))
    guard(exp_dir_name(exp, variant), cfg, task, inputs, limit)


# ---- stages ------------------------------------------------------------------------------------
def stage_write(exp: str, variant: str | None, only_task: str | None, workers: int,
                only_model: str | None = None, only_condition: str | None = None, limit: int | None = None) -> None:
    cfg = exp_cfg(exp, variant)
    root = config.Paths(exp_dir_name(exp, variant)).dir / "writer_locks"
    root.mkdir(parents=True, exist_ok=True)
    for task in cfg["tasks"]:
        if only_task and task != only_task:
            continue
        for model in cfg["writers"]:
            if only_model and model != only_model:
                continue
            with (root / f"{task}_{model}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                _write_records(exp, variant, task, workers, model, only_condition, limit)


def _done_keys(path, fields: tuple[str, ...], versions: dict[str, str] | None = None) -> set[tuple]:
    """Return keys of records matching current component_versions; older/unversioned rows are treated as not-done."""
    from .protocol import matches_versions

    return {tuple(d.get(k) for k in fields) for d in io.read(path) if matches_versions(d, versions)}


def _stamp_record(rec, versions: dict[str, str]) -> dict:
    d = asdict(rec) if hasattr(rec, "__dataclass_fields__") else dict(rec)
    d["component_versions"] = dict(versions)
    if isinstance(d.get("meta"), dict):
        d["meta"] = dict(d["meta"], component_versions=dict(versions))
    return d


def _write_records(exp: str, variant: str | None, only_task: str | None, workers: int,
                   only_model: str | None, only_condition: str | None, limit: int | None) -> None:
    from .protocol import component_versions

    cfg = exp_cfg(exp, variant)
    paths = config.Paths(exp_dir_name(exp, variant))
    done = _done_keys(paths.summaries, SUMMARY_KEY)
    llm = LLM()
    jobs = []
    for tname in cfg["tasks"]:
        if only_task and tname != only_task:
            continue
        _guard_task(exp, variant, cfg, tname, limit)
        t = tasks.get(tname)
        for cond in cfg["conditions"]:
            if only_condition and cond.name != only_condition:
                continue
            if cond.bound:
                continue
            for inst in instances(tname, cfg["split"], cond.source, limit or cfg.get("n_per_task")):
                for b in cfg["budgets"]:
                    for w in cfg["writers"]:
                        if only_model and w != only_model:
                            continue
                        for s in range(cond.n_samples):
                            if (cond.summary_condition, tname, inst.instance_id, w, b, s) not in done:
                                jobs.append((t, inst, w, b, cond, s))
    # de-duplicate conditions that share summaries
    uniq = {}
    for j in jobs:
        uniq.setdefault((j[4].summary_condition, j[0].name, j[1].instance_id, j[2], j[3], j[5]), j)
    print(f"[{exp}] write: {len(uniq)} summaries to produce")

    def do(j):
        t, inst, w, b, cond, s = j
        summ = W.write(llm, t, inst, w, b, cond, exp, sample=s)
        io.append(paths.summaries, _stamp_record(summ, component_versions(t.name)))

    errs = [e for e in pmap(do, list(uniq.values()), workers, f"{exp} write") if isinstance(e, Exception)]
    print(f"[{exp}] write done; errors: {len(errs)}" + (f" (first: {errs[0]!r})" if errs else ""))
    if errs:
        raise RuntimeError(f"{len(errs)} summary jobs failed; rerun this shard to resume") from errs[0]


def _summary_index(paths, versions: dict[str, str] | None = None) -> dict:
    from .protocol import matches_versions

    return {(d["condition"], d["task"], d["instance_id"], d["writer"], d["budget"], d["sample"]): d["text"]
            for d in io.read(paths.summaries) if matches_versions(d, versions)}


def stage_read(exp: str, variant: str | None, only_task: str | None, workers: int,
               only_model: str | None = None, only_condition: str | None = None, limit: int | None = None,
               only_writer: str | None = None) -> None:
    cfg = exp_cfg(exp, variant)
    if only_writer and only_writer not in cfg["writers"]:
        raise ValueError(f"Unknown writer for {exp}: {only_writer}")
    root = config.Paths(exp_dir_name(exp, variant)).dir / "reader_locks"
    root.mkdir(parents=True, exist_ok=True)
    for task in cfg["tasks"]:
        if only_task and task != only_task:
            continue
        for model in cfg["readers"]:
            if only_model and model != only_model:
                continue
            for condition in cfg["conditions"]:
                if only_condition and condition.name != only_condition:
                    continue
                if only_writer and condition.bound:
                    continue
                writers = [None] if condition.bound else ([only_writer] if only_writer else cfg["writers"])
                for writer in writers:
                    suffix = f"_{writer}" if writer else ""
                    with (root / f"{task}_{model}_{condition.name}{suffix}.lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        _read_records(exp, variant, task, workers, model, condition.name, limit, writer)


def _read_records(exp: str, variant: str | None, only_task: str | None, workers: int,
               only_model: str | None = None, only_condition: str | None = None, limit: int | None = None,
               only_writer: str | None = None) -> None:
    from . import reader
    from .protocol import component_versions

    cfg = exp_cfg(exp, variant)
    paths = config.Paths(exp_dir_name(exp, variant))
    needs_notes = any(not c.bound and (not only_condition or only_condition == c.name) for c in cfg["conditions"])
    summ = _summary_index(paths) if needs_notes else {}
    done = _done_keys(paths.runs, RUN_KEY)
    llm = LLM()
    jobs = []
    for tname in cfg["tasks"]:
        if only_task and tname != only_task:
            continue
        _guard_task(exp, variant, cfg, tname, limit)
        t = tasks.get(tname)
        for cond in cfg["conditions"]:
            if only_condition and cond.name != only_condition:
                continue
            insts = instances(tname, cfg["split"], cond.source, limit or cfg.get("n_per_task"))
            for inst in insts:
                for r in cfg["readers"]:
                    if only_model and r != only_model:
                        continue
                    if cond.bound:
                        if (cond.name, tname, inst.instance_id, None, r, None, 0) not in done:
                            jobs.append((t, inst, None, r, None, cond, 0, None))
                        continue
                    for b in cfg["budgets"]:
                        for w in ([only_writer] if only_writer else cfg["writers"]):
                            for s in range(cond.n_samples):
                                if (cond.name, tname, inst.instance_id, w, r, b, s) in done:
                                    continue
                                text = summ.get((cond.summary_condition, tname, inst.instance_id, w, b, s))
                                if text is None:
                                    raise RuntimeError(f"Missing summary: {tname}/{inst.instance_id}/{w}/{b}; finish write first")
                                jobs.append((t, inst, w, r, b, cond, s, text))
    print(f"[{exp}] read: {len(jobs)} reader runs")

    def do(j):
        t, inst, w, r, b, cond, s, text = j
        if cond.probe:
            run = reader.probe(llm, t, inst, r, text, cond, exp=exp, writer=w, budget=b)
        else:
            run = reader.read(llm, t, inst, r, text, cond, exp=exp, writer=w, budget=b, sample=s)
        io.append(paths.runs, _stamp_record(run, component_versions(t.name)))

    errs = [e for e in pmap(do, jobs, workers, f"{exp} read") if isinstance(e, Exception)]
    print(f"[{exp}] read done; errors: {len(errs)}" + (f" (first: {errs[0]!r})" if errs else ""))
    if errs:
        raise RuntimeError(f"{len(errs)} reader jobs failed; rerun this shard to resume") from errs[0]


def stage_judge(exp: str, variant: str | None, workers: int):
    """Score saved LME responses after reader servers have been released."""
    directory = config.Paths(exp_dir_name(exp, variant)).dir
    with (directory / "judge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _judge_saved(exp, variant, workers)


def _judge_saved(exp: str, variant: str | None, workers: int):
    from . import judge
    cfg = exp_cfg(exp, variant)
    path = config.Paths(exp_dir_name(exp, variant)).runs
    records = list(io.read(path))
    if not records:
        raise RuntimeError(f"No reader runs for {exp}")
    im = {}
    for cond in cfg["conditions"]:
        im.update({x.instance_id: x for x in instances("longmemeval", cfg["split"], cond.source)})
    llm = LLM()
    fingerprint = judge.lme_fingerprint()
    def score(r):
        inst = im[r["instance_id"]]
        m = inst.meta
        value = float(judge.lme_correct(llm, m["question"], inst.gold_answer[0], r["answer"],
                                        m["question_type"], m["abstention"]))
        return tuple(r[k] for k in RUN_KEY), (r["answer"], value)
    pending = [r for r in records if r["task"] == "longmemeval" and
               (r["success"] is None or r.get("meta", {}).get("judge") != fingerprint)]
    outcomes = pmap(score, pending, workers, f"{exp} judge")
    errors = [e for e in outcomes if isinstance(e, Exception)]
    labels = dict(item for item in outcomes if not isinstance(item, Exception))
    def merge(r):
        label = labels.get(tuple(r[k] for k in RUN_KEY))
        if label is None:
            return r
        answer, value = label
        if r["answer"] != answer:
            raise RuntimeError("Reader answer changed during judging")
        meta = r.setdefault("meta", {})
        if r["success"] is not None and meta.get("judge") != fingerprint:
            meta.setdefault("previous_judgments", []).append(dict(success=r["success"], judge=meta.get("judge")))
        r["success"] = value
        meta.pop("judge_pending", None)
        meta["judge"] = fingerprint
        return r
    if labels:
        io.update_all(path, merge)
    if errors:
        raise RuntimeError(f"{len(errors)} judge jobs failed") from errors[0]
    print(f"[{exp}] judged {len(pending)} saved responses")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--task", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--source", default="S")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--model", help="Run only this writer (write) or reader (read)")
    ap.add_argument("--writer", help="E2 read: consume summaries from this writer")
    ap.add_argument("--condition", help="Run only this named condition")
    ap.add_argument("--limit", type=int, help="Smoke-test subset; use a separate IDIOLECTS_RESULTS directory")
    ap.add_argument("--defer-judge", action="store_true", help="Save LME answers; score later with --stage judge")
    a = ap.parse_args()
    if a.writer and a.condition in ("none", "full"):
        ap.error("--writer cannot be combined with none/full bound conditions")
    if a.defer_judge:
        os.environ["IDIOLECTS_DEFER_JUDGE"] = "1"

    if a.exp == "E0":
        from .experiments import checks
        checks.run(a.stage, a.model)
        return
    if a.exp == "E1":
        for t in ([a.task] if a.task else config.TASKS):
            build_instances(t, a.source)
        from .experiments import cells
        cells.E1(only_task=a.task)
        return
    if a.exp in {"E6", "E8", "E9", "E11", "E12"}:
        from .experiments import analyses
        getattr(analyses, a.exp)(a.stage, a.workers)
        return

    stages = ["write", "read", "score"] if a.stage == "all" else [a.stage]
    if a.exp == "E3":
        stages = [s for s in stages if s != "write"]
    for st in stages:
        if st == "write":
            stage_write(a.exp, a.variant, a.task, a.workers, a.model, a.condition, a.limit)
        elif st == "read":
            stage_read(a.exp, a.variant, a.task, a.workers, a.model, a.condition, a.limit, a.writer)
        elif st == "judge":
            stage_judge(a.exp, a.variant, a.workers)
        elif st == "score":
            from .experiments import cells
            from .protocol import validate_complete
            directory = config.Paths(exp_dir_name(a.exp, a.variant)).dir
            with (directory / "score.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                validate_complete(a.exp, a.variant)
                getattr(cells, a.exp)(a.variant)


if __name__ == "__main__":
    main()
