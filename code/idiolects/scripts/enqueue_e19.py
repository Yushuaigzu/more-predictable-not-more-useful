"""Plan or submit E19 idle_pool jobs. Dry-run is the default.

'all' previews the full GPU plan. With --write it submits writers and advances ready
dependents. 'advance --watch' polls those dependencies through final CPU scoring.
Test submissions always require an explicit --arms list.
"""
from __future__ import annotations

import argparse
from functools import cache
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_e19_protocol as e19
from scripts.tier2_common import (LME_WRITER_SHARDED_READERS, OPS_DIR, add_dry_run_flags,
                                  assert_unique_caches, default_server_runtime, model_max_num_seqs, write_specs)

DEV_ARMS = ("default", "epistemic_w", "epistemic_wr", "contract_v1")
STAGES = ("write", "read", "judge", "score", "advance", "all")


class QueuePlan:
    def __init__(self, benchmark, arms=None, priority=70):
        self.b = b = benchmark
        if b.split == "test" and not arms:
            raise ValueError("--split test requires an explicit --arms lock")
        self.arms = tuple(dict.fromkeys(DEV_ARMS if arms is None else arms))
        if not self.arms or set(self.arms) - e19.ARMS.keys():
            raise ValueError(f"Unknown or empty E19 arms: {self.arms}")
        reuse_default = (b.split == "dev" and b.exp != "E19_dev"
                         and (b.results_dir / "E19_dev" / "runs.jsonl").is_file())
        local = [a for a in self.arms
                 if (b.split == "dev" and not (reuse_default and a == "default"))
                 or (b.split != "dev" and a not in ("default", "schema"))]
        self.writes, self.reads, self.judges = {}, {}, {}
        roster = e19.config.models()

        def spec(stage, suffix, task, model, args):
            name = f"{b.exp.lower()}_{stage}_{suffix}"
            seqs = model_max_num_seqs(model, roster)
            cmd = ["$PYTHON", "-u", "scripts/run_e19_protocol.py", "--stage", stage, "--split", b.split,
                   "--limit", str(b.limit), "--workers", str(seqs), *args]
            if b.exp != f"E19_{b.split}":
                cmd += ["--exp", b.exp]
            if b.data_dir != e19.config.DATA:
                cmd += ["--data-dir", str(b.data_dir.resolve())]
            if b.results_dir != e19.config.RESULTS:
                cmd += ["--results-dir", str(b.results_dir.resolve())]
            if stage == "judge":
                job_priority = max(60, priority - 8)
            elif stage == "write":
                job_priority = priority + (0 if seqs < 8 else 1)
            else:
                task_offset = {"longmemeval": 2, "musique": 4, "alfworld": 6}[task]
                job_priority = priority + task_offset + (0 if seqs < 8 else 1)
            return dict(name=name, task=task, model=model, cmd=cmd,
                        priority=job_priority,
                        dtype="bfloat16", max_num_seqs=seqs, max_num_batched_tokens=1024,
                        memory_utilization=0.85, min_gpu_mem_mb=40000, reuse_group=f"{b.exp.lower()}_{model}",
                        env={"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/{b.exp}/{name}.sqlite"})

        for arm in local:
            prompt = e19.ARMS[arm].writer_prompt
            for task in e19.config.TASKS:
                if (prompt, task) not in self.writes:
                    self.writes[prompt, task] = [
                        spec("write", f"{prompt}_{task}_{w}", task, w,
                             ["--writer-prompt", prompt, "--model", w, "--task", task]) for w in e19.MODELS]
                jobs = self.reads[arm, task] = []
                for reader in e19.MODELS:
                    sharded = task != e19.LME or reader in LME_WRITER_SHARDED_READERS
                    for w in (e19.MODELS if sharded else (None,)):
                        suffix = f"{arm}_{task}_{reader}" + (f"_w{w}" if w else "")
                        args = ["--condition", arm, "--model", reader, "--task", task]
                        if w:
                            args += ["--writer", w]
                        if task == e19.LME:
                            args += ["--defer-judge"]
                        jobs.append(spec("read", suffix, task, reader, args))
            self.judges[arm] = spec("judge", f"lme_{arm}", e19.LME, e19.judge.JUDGE, ["--condition", arm])
        assert_unique_caches(self.specs("all"))

    def specs(self, stage):
        writes = [s for group in self.writes.values() for s in group]
        reads = [s for group in self.reads.values() for s in group]
        judges = list(self.judges.values())
        return {"write": writes, "read": reads, "judge": judges, "all": writes + reads + judges}[stage]


def publish_new(specs, queue):
    """Expose complete JSON atomically without overwriting an existing submission."""
    queue.mkdir(parents=True, exist_ok=True)
    added = []
    with tempfile.TemporaryDirectory(dir=queue, prefix=".e19-") as tmp:
        write_specs(specs, Path(tmp))
        for s in specs:
            filename = s["name"] + ".json"
            try:
                os.link(Path(tmp) / filename, queue / filename)
            except FileExistsError:
                continue
            added.append(s)
    return added


def enqueue(plan, stage, *, write=False, ops_dir=OPS_DIR, queue_dir=None):
    b = plan.b
    ops = Path(ops_dir)
    queue = Path(queue_dir) if queue_dir else ops / "queue"
    report = {"stage": stage, "mode": "write" if write else "dry-run", "specs": [], "errors": [], "complete": False}
    if not write and stage in ("all", "write", "read", "judge"):
        report["specs"] = plan.specs(stage)
        return report

    @cache
    def state(name):
        p = ops / name / "status.json"
        return json.loads(p.read_text())["state"] if p.is_file() else None

    def done(jobs):
        return all(state(s["name"]) == "done" for s in jobs)

    def missing(s):
        p = queue / (s["name"] + ".json")
        if p.is_file():
            if json.loads(p.read_text()).get("cmd") != s["cmd"]:
                raise ValueError(f"Conflicting command for existing queue identity {p}")
            return False
        return state(s["name"]) is None

    def submit(jobs, verify=None):
        new = [s for s in jobs if missing(s)]
        if new:
            if verify:
                verify()
            report["specs"].extend(publish_new(new, queue) if write else new)

    @cache
    def cohort(task):
        items = b.cohort(task)
        e19.guard(b, task, items)
        return items

    @cache
    def verify_summaries(prompt_condition, task):
        keys = e19.summary_keys(prompt_condition, task, cohort(task))
        e19.checked_index(b.out / "summaries.jsonl", e19.SUMMARY_KEY, keys, e19.note_text)

    def verify_answers(arm):
        keys = e19.run_keys(arm, e19.LME, cohort(e19.LME))
        e19.checked_index(b.out / "runs.jsonl", e19.RUN_KEY, keys, e19.saved_answer)

    def score():
        result = e19.stage_score(b, plan.arms, publish=write)
        report.update(complete=True, scored_arms=list(result["sources"]),
                      winner=result.get("selection", {}).get("winner"))

    if stage in ("write", "all"):
        submit(plan.specs("write"))
    if stage == "score":
        score()
        return report
    advancing = stage in ("all", "advance")
    if advancing or stage == "read":
        for (arm, task), jobs in plan.reads.items():
            cond = e19.ARMS[arm]
            if not advancing or done(plan.writes[cond.writer_prompt, task]):
                try:
                    submit(jobs, lambda sc=cond.summary_condition, t=task: verify_summaries(sc, t))
                except (ValueError, RuntimeError, OSError) as err:
                    report["errors"].append(f"read {arm}/{task}: {err}")
    if advancing or stage == "judge":
        for arm, job in plan.judges.items():
            if not advancing or done(plan.reads[arm, e19.LME]):
                try:
                    submit([job], lambda a=arm: verify_answers(a))
                except (ValueError, RuntimeError, OSError) as err:
                    report["errors"].append(f"judge {arm}: {err}")
    if advancing and not report["errors"] and done(plan.specs("read")) and done(plan.specs("judge")):
        try:
            score()
        except (ValueError, RuntimeError, OSError) as err:
            report["errors"].append(f"score: {err}")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    e19.add_benchmark_args(p)
    add_dry_run_flags(p)
    p.add_argument("--stage", choices=STAGES, default="write")
    p.add_argument("--arms", nargs="+", choices=e19.ARMS)
    p.add_argument("--priority", type=int, default=70)
    p.add_argument("--ops-dir", type=Path, default=OPS_DIR)
    p.add_argument("--queue-dir", type=Path, help="Default OPS_DIR/queue")
    p.add_argument("--watch", action="store_true", help="Poll advance until the requested arms score")
    p.add_argument("--interval", type=float, default=60, help="Seconds between advance passes")
    a = p.parse_args(argv)
    if a.split == "test" and not a.arms:
        p.error("--split test requires an explicit --arms lock")
    if a.watch and (a.stage != "advance" or a.interval <= 0):
        p.error("--watch requires --stage advance and a positive --interval")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    with default_server_runtime():
        plan = QueuePlan(e19.benchmark_args(a), a.arms, a.priority)
        while True:
            report = enqueue(plan, a.stage, write=a.write, ops_dir=a.ops_dir, queue_dir=a.queue_dir)
            print(json.dumps(report), flush=True)
            if not a.watch or report["complete"]:
                return int(bool(report["errors"]))
            time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
