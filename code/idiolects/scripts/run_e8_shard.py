"""Standalone task-sharded runner for E8 failure-cause attribution (T16)."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, judge, protocol
from idiolects.experiments import analyses
from idiolects.llm import LLM, pmap
from idiolects.schemas import io, load_instances
from scripts.tier1_common import read_jsonl_resilient


E8_FALLBACK_MAX_TOKENS = (16384,)


def _parse_err_label(text: str) -> str:
    out = (text or "").strip().lower()
    for lab in judge.ERR_LABELS:
        if lab in out:
            return lab
    return "other"


def _label_with_retry(
    llm: LLM, ts: str, key_facts: list[str], summary: str, transcript: str
) -> tuple[str, int | None]:
    """Call judge.error_label (default _MAXTOK=8192); on finish_reason=length retry at 16384 tokens (C23)."""
    try:
        return judge.error_label(llm, ts, key_facts, summary, transcript), None
    except RuntimeError as exc:
        msg = str(exc)
        if "finish_reason=length" not in msg and "no final text" not in msg:
            raise
    prompt = config.prompt("judge_error").format(
        task_statement=ts,
        key_facts="\n".join(f"- {f}" for f in key_facts),
        summary=summary,
        transcript=transcript,
    )
    last_exc: Exception | None = None
    for max_tok in E8_FALLBACK_MAX_TOKENS:
        try:
            out = llm.chat(judge.JUDGE, [{"role": "user", "content": prompt}], max_tokens=max_tok)
            return _parse_err_label(out), max_tok
        except RuntimeError as exc:
            msg = str(exc)
            if "finish_reason=length" not in msg and "no final text" not in msg:
                raise
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def run_e8_task_shard(task_name: str, workers: int = 8) -> int:
    if task_name not in config.TASKS:
        raise ValueError(f"Unknown task {task_name!r}; expected one of {config.TASKS}")
    out = config.RESULTS / "E8" / "errors.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = out.parent / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"label_{task_name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        df = analyses.runs("E4")
        df = df[(df.condition == "default") & (df.budget == "medium") & (df.task == task_name)]
        summ = {
            (d["task"], d["instance_id"], d["writer"]): d["text"]
            for d in io.read(config.Paths("E4").summaries)
            if d.get("task") == task_name
            and d.get("budget") == "medium"
            and d.get("condition") == analyses.SC_DEFAULT
            and protocol.matches_versions(d)
        }
        insts = {x.instance_id: x for x in load_instances(config.instances_path(task_name, "test"))}
        done = {
            (r["task"], r["instance_id"], r["writer"], r["reader"])
            for r in read_jsonl_resilient(out)
            if protocol.matches_versions(r)
        }
        fails = df[df.success == 0]
        jobs = [r for r in fails.itertuples() if (r.task, r.instance_id, r.writer, r.reader) not in done]
        print(f"[E8 {task_name}] labeling {len(jobs)} failed runs (already done: {len(fails) - len(jobs)})", flush=True)
        if not jobs:
            return 0
        llm = LLM()

        def do(r):
            inst = insts[r.instance_id]
            if r.task == "longmemeval":
                tr = f"Question: {inst.meta['question']}\nAnswer given: {r.answer}\nCorrect answer: {inst.gold_answer[0]}"
                ts = "Answer the user's question from memory notes."
            else:
                tr = "\n".join(f"Action: {s['action']} | Observation: {s['observation'][:200]}" for s in (r.transcript or []))
                ts = inst.task_statement
            s_text = summ[(r.task, r.instance_id, r.writer)]
            lab, retry_max_tok = _label_with_retry(llm, ts, inst.key_facts, s_text, tr)
            rec = {
                "task": r.task,
                "instance_id": r.instance_id,
                "writer": r.writer,
                "reader": r.reader,
                "label": lab,
                "transcript": tr,
                "summary": s_text,
                "component_versions": protocol.component_versions(r.task),
            }
            if retry_max_tok is not None:
                rec["meta"] = {"e8_max_tokens_retry": retry_max_tok}
            io.append(out, rec)

        analyses._check_pmap(pmap(do, jobs, workers, f"E8 {task_name}"), f"E8 {task_name}")
        return len(jobs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone task-sharded E8 failure attribution runner.")
    ap.add_argument("--stage", choices=["label", "score"], default="label")
    ap.add_argument("--task", choices=list(config.TASKS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "label":
        if not args.task:
            ap.error("--stage label requires --task")
        n = run_e8_task_shard(args.task, workers=args.workers)
        print(json.dumps({"stage": "label", "task": args.task, "labeled": n}))
    else:
        analyses.E8(stage="score", workers=args.workers)


if __name__ == "__main__":
    main()
