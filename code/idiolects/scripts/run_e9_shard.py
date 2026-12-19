"""Standalone (task, writer)-sharded runner and J smoke test for E9 KFR/HALL (T17, T18)."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
from pathlib import Path
import random
import sys
import threading

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, judge, protocol, tasks
from idiolects.experiments import analyses
from idiolects.llm import LLM, pmap
from idiolects.schemas import io, load_instances
from scripts.tier1_common import read_jsonl_resilient

E9_DEFAULT_EXPS = ("E4", "E7", "E10", "E14")
E9_FALLBACK_MAX_TOKENS = (16384,)


def _is_judge_no_text(exc: Exception) -> bool:
    msg = str(exc)
    return "finish_reason=length" in msg or "finish_reason=stop" in msg or "no final text" in msg


def _is_retryable_yesno_error(exc: Exception) -> bool:
    return _is_judge_no_text(exc) or (
        isinstance(exc, ValueError) and "no yes/no label" in str(exc).lower()
    )


def _safe_retry_max_tokens(prompt: str, target: int) -> int:
    # Conservative cap against J's 32768 max_context (~3 chars/token + 512 headroom).
    return max(8192, min(target, 32768 - len(prompt) // 3 - 512))


def _fact_in_text_with_retry(llm: LLM, fact: str, text: str) -> tuple[bool | None, int | None, str | None]:
    try:
        return judge.fact_in_text(llm, fact, text), None, None
    except (RuntimeError, ValueError) as exc:
        if not _is_retryable_yesno_error(exc):
            raise
    prompt = config.prompt("judge_fact").format(fact=fact, text=text)
    last_exc: Exception | None = None
    eff_tok = E9_FALLBACK_MAX_TOKENS[-1]
    for max_tok in E9_FALLBACK_MAX_TOKENS:
        eff_tok = _safe_retry_max_tokens(prompt, max_tok)
        try:
            return judge._yes(llm.chat(judge.JUDGE, [{"role": "user", "content": prompt}], max_tokens=eff_tok)), eff_tok, None
        except (RuntimeError, ValueError) as exc:
            if not _is_retryable_yesno_error(exc):
                raise
            last_exc = exc
    return None, eff_tok, str(last_exc)


def _claims_with_retry(llm: LLM, text: str) -> tuple[list[str] | None, int | None, str | None]:
    try:
        return judge.claims(llm, text), None, None
    except RuntimeError as exc:
        if not _is_judge_no_text(exc):
            raise
    prompt = config.prompt("judge_claims").format(text=text)
    last_exc: Exception | None = None
    eff_tok = E9_FALLBACK_MAX_TOKENS[-1]
    for max_tok in E9_FALLBACK_MAX_TOKENS:
        eff_tok = _safe_retry_max_tokens(prompt, max_tok)
        try:
            out = llm.chat(judge.JUDGE, [{"role": "user", "content": prompt}], max_tokens=eff_tok)
            parsed = [line.strip()[2:].strip() for line in out.splitlines() if line.strip().startswith("- ") and line.strip()[2:].strip()]
            return parsed, eff_tok, None
        except RuntimeError as exc:
            if not _is_judge_no_text(exc):
                raise
            last_exc = exc
    return None, eff_tok, str(last_exc)


def _supported_with_retry(llm: LLM, claim: str, source: str) -> tuple[bool | None, int | None, str | None]:
    try:
        return judge.supported(llm, claim, source), None, None
    except (RuntimeError, ValueError) as exc:
        if not _is_retryable_yesno_error(exc):
            raise
    prompt = config.prompt("judge_support").format(claim=claim, source=source)
    last_exc: Exception | None = None
    eff_tok = E9_FALLBACK_MAX_TOKENS[-1]
    for max_tok in E9_FALLBACK_MAX_TOKENS:
        eff_tok = _safe_retry_max_tokens(prompt, max_tok)
        try:
            return judge._yes(llm.chat(judge.JUDGE, [{"role": "user", "content": prompt}], max_tokens=eff_tok)), eff_tok, None
        except (RuntimeError, ValueError) as exc:
            if not _is_retryable_yesno_error(exc):
                raise
            last_exc = exc
    return None, eff_tok, str(last_exc)


def run_judge_smoke(limit: int = 5) -> dict:
    """Smoke-test J (gpt-oss-20b) on judge_{fact,claims,support,error} across E4 summaries."""
    llm = LLM()
    insts = {t: {x.instance_id: x for x in load_instances(config.instances_path(t, "test"))} for t in config.TASKS}
    summs = [
        s for s in io.read(config.Paths("E4").summaries)
        if s.get("budget") == "medium"
        and s.get("condition") == analyses.SC_DEFAULT
        and protocol.matches_versions(s)
        and s.get("task") in insts
        and s.get("instance_id") in insts[s["task"]]
        and insts[s["task"]][s["instance_id"]].key_facts
    ]
    # Pick deterministic sample covering all 3 tasks when available.
    picked = []
    for t in config.TASKS:
        picked.extend([s for s in summs if s["task"] == t][: max(1, (limit + 2) // 3)])
    picked = picked[:limit]
    if not picked:
        raise RuntimeError("No eligible E4 summaries found for E9/E8 judge smoke test")

    records = []
    for s in picked:
        inst = insts[s["task"]][s["instance_id"]]
        hit = judge.fact_in_text(llm, inst.key_facts[0], s["text"])
        cl = judge.claims(llm, s["text"])
        if s["text"].strip() and not cl:
            raise RuntimeError(f"judge.claims returned 0 claims on non-empty summary {s['task']}/{s['instance_id']}/{s['writer']}")
        if cl:
            if s["task"] == "longmemeval":
                docs, bm = analyses._session_bm25(inst)
                src = "\n\n".join(docs[i] for i in bm.top(cl[0], 3))
            else:
                src = tasks.get(s["task"]).material(inst)
            sup = judge.supported(llm, cl[0], src)
        else:
            sup = None
        err_lab = judge.error_label(
            llm,
            inst.task_statement or "Answer the user's question from memory notes.",
            inst.key_facts,
            s["text"],
            "Action: look | Observation: Nothing happens.",
        )
        records.append({
            "task": s["task"],
            "instance_id": s["instance_id"],
            "writer": s["writer"],
            "fact_hit_0": bool(hit),
            "n_claims": len(cl),
            "claim_0_supported": None if sup is None else bool(sup),
            "error_label": err_lab,
        })
    report = {"n_checked": len(records), "all_ok": True, "records": records}
    out = config.RESULTS / "E9" / "judge_smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_e9_shard(
    task_name: str,
    writer_id: str,
    workers: int = 8,
    exps: tuple[str, ...] | list[str] | None = None,
) -> int:
    if task_name not in config.TASKS:
        raise ValueError(f"Unknown task {task_name!r}; expected one of {config.TASKS}")
    matrix = config.model_group("matrix")
    if writer_id not in matrix:
        raise ValueError(f"Unknown writer {writer_id!r}; expected one of {matrix}")
    selected_exps = tuple(E9_DEFAULT_EXPS if exps is None else exps)
    for exp_name in selected_exps:
        if exp_name not in E9_DEFAULT_EXPS:
            raise ValueError(f"Unknown E9 source exp {exp_name!r}; expected subset of {E9_DEFAULT_EXPS}")
    out = config.RESULTS / "E9" / "content.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = out.parent / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        for exp_name in sorted(set(selected_exps)):
            lock = stack.enter_context((lock_dir / f"content_{exp_name}_{task_name}_{writer_id}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        insts = {x.instance_id: x for x in load_instances(config.instances_path(task_name, "test"))}
        existing_rows = [r for r in read_jsonl_resilient(out) if protocol.matches_versions(r)]
        done = {
            (r["condition"], r["task"], r["instance_id"], r["writer"], r["budget"])
            for r in existing_rows
        }
        prior_unparseable = sum(
            1 for r in existing_rows
            if r.get("task") == task_name
            and r.get("writer") == writer_id
            and (r.get("meta") or {}).get("e9_judge_unparseable")
        )
        sm = []
        for exp_name in selected_exps:
            p = config.Paths(exp_name).summaries
            if p.exists():
                for s in read_jsonl_resilient(p):
                    if (
                        s.get("task") == task_name
                        and s.get("writer") == writer_id
                        and s.get("instance_id") in insts
                        and protocol.matches_versions(s)
                    ):
                        sm.append(s)
        uniq = {}
        for s in sm:
            key = (s["condition"], s["task"], s["instance_id"], s["writer"], s["budget"])
            if key not in done:
                uniq.setdefault(key, s)
        jobs = list(uniq.values())
        print(f"[E9 {task_name}/{writer_id} exps={','.join(selected_exps)}] content checks for {len(jobs)} summaries", flush=True)
        if not jobs:
            return 0
        llm = LLM()
        task_obj = tasks.get(task_name)
        total_shard_items = len({(s["condition"], s["task"], s["instance_id"], s["writer"], s["budget"]) for s in sm})
        unparseable_cap = max(5, int(math.ceil(0.01 * total_shard_items)))
        unparseable_lock = threading.Lock()
        unparseable_items = {"n": prior_unparseable}

        def do(s):
            inst = insts[s["instance_id"]]
            retry_toks: list[int] = []
            unparseable: list[dict] = []
            hits: list[bool | None] = []
            for fi, f in enumerate(inst.key_facts):
                h, rt, err = _fact_in_text_with_retry(llm, f, s["text"])
                hits.append(h)
                if rt is not None:
                    retry_toks.append(rt)
                if err is not None:
                    unparseable.append({"call": "fact_in_text", "index": fi, "error": err})
            cl, rt, err = _claims_with_retry(llm, s["text"])
            if rt is not None:
                retry_toks.append(rt)
            if err is not None:
                unparseable.append({"call": "claims", "error": err})
            sup: list[bool | None] = []
            if cl:
                if task_name == "longmemeval":
                    docs, bm = analyses._session_bm25(inst)
                    for ci, c in enumerate(cl):
                        ok, rt, err = _supported_with_retry(llm, c, "\n\n".join(docs[i] for i in bm.top(c, 3)))
                        sup.append(ok)
                        if rt is not None:
                            retry_toks.append(rt)
                        if err is not None:
                            unparseable.append({"call": "supported", "index": ci, "error": err})
                else:
                    src = task_obj.material(inst)
                    for ci, c in enumerate(cl):
                        ok, rt, err = _supported_with_retry(llm, c, src)
                        sup.append(ok)
                        if rt is not None:
                            retry_toks.append(rt)
                        if err is not None:
                            unparseable.append({"call": "supported", "index": ci, "error": err})
            if unparseable:
                with unparseable_lock:
                    unparseable_items["n"] += 1
                    cur_bad = unparseable_items["n"]
                if cur_bad > unparseable_cap:
                    raise RuntimeError(
                        f"[E9 {task_name}/{writer_id}] unparseable judge items ({cur_bad}) exceeded safety cap "
                        f"{unparseable_cap} (max(5, 1% of {total_shard_items})); aborting shard"
                    )
            valid_hits = [h for h in hits if h is not None]
            valid_sup = [v for v in sup if v is not None]
            if s["text"].strip():
                hall = float(1 - np.mean(valid_sup)) if (cl is not None and valid_sup) else None
            else:
                hall = 0.0
            rec = {
                "condition": s["condition"],
                "task": s["task"],
                "instance_id": s["instance_id"],
                "writer": s["writer"],
                "budget": s["budget"],
                "fact_hits": hits,
                "kfr": float(np.mean(valid_hits)) if valid_hits else None,
                "n_claims": len(cl) if cl is not None else 0,
                "hall": hall,
                "component_versions": protocol.component_versions(s["task"]),
            }
            meta = {}
            if retry_toks:
                meta["e9_max_tokens_retry"] = max(retry_toks)
                meta["e9_retry_calls"] = len(retry_toks)
            if unparseable:
                meta["e9_judge_unparseable"] = unparseable
            if meta:
                rec["meta"] = meta
            io.append(out, rec)

        analyses._check_pmap(pmap(do, jobs, workers, f"E9 {task_name}/{writer_id}"), f"E9 {task_name}/{writer_id}")
        return len(jobs)


def export_blinded_sheet_if_missing() -> None:
    """Create blinded human_facts.csv + human_facts_key.csv once all E4 Medium content checks finish."""
    out = config.RESULTS / "E9" / "content.jsonl"
    todo = config.RESULTS / "E9" / "human_facts.csv"
    key_path = config.RESULTS / "E9" / "human_facts_key.csv"
    if todo.exists():
        return
    if not out.is_file():
        raise RuntimeError(f"Missing E9 content checks at {out}; run --stage content before --stage score")
    matrix = set(config.model_group("matrix"))
    insts = {t: {x.instance_id: x for x in load_instances(config.instances_path(t, "test"))} for t in config.TASKS}
    sm_idx = {
        (s["task"], s["instance_id"], s["writer"]): s["text"]
        for s in io.read(config.Paths("E4").summaries)
        if s.get("condition") == analyses.SC_DEFAULT
        and s.get("budget") == "medium"
        and s.get("writer") in matrix
        and s.get("task") in insts
        and s.get("instance_id") in insts[s["task"]]
        and protocol.matches_versions(s)
    }
    expected = {(t, iid, w) for t, imap in insts.items() for iid in imap for w in matrix}
    if set(sm_idx) != expected:
        raise RuntimeError(f"Incomplete E4 Medium summaries for E9 export: got {len(sm_idx)}/{len(expected)}")
    cont = [
        d for d in io.read(out)
        if d.get("condition") == analyses.SC_DEFAULT
        and d.get("budget") == "medium"
        and (d.get("task"), d.get("instance_id"), d.get("writer")) in expected
        and protocol.matches_versions(d)
    ]
    actual = {(d["task"], d["instance_id"], d["writer"]) for d in cont}
    missing = expected - actual
    if missing:
        raise RuntimeError(
            f"Refusing to export blinded E9 sheet before content checks finish: {len(missing)}/{len(expected)} missing"
        )
    eligible = [
        d for d in cont
        if insts[d["task"]][d["instance_id"]].key_facts
        and any(h is not None for h in (d.get("fact_hits") or []))
    ]
    rng = random.Random(13)
    key_rows, sheet_rows = [], []
    for idx, d in enumerate(rng.sample(eligible, min(100, len(eligible)))):
        inst = insts[d["task"]][d["instance_id"]]
        valid_idx = [j for j, h in enumerate(d["fact_hits"]) if h is not None]
        i = rng.choice(valid_idx)
        item_id = f"kfr-{idx:03d}"
        key_rows.append({
            "item_id": item_id,
            "task": d["task"],
            "instance_id": d["instance_id"],
            "writer": d["writer"],
            "fact_index": i,
            "judge": int(d["fact_hits"][i]),
        })
        sheet_rows.append({
            "item_id": item_id,
            "fact": inst.key_facts[i],
            "summary": sm_idx[(d["task"], d["instance_id"], d["writer"])],
            "human": "",
        })
    if sheet_rows:
        pd.DataFrame(key_rows).to_csv(key_path, index=False)
        pd.DataFrame(sheet_rows).to_csv(todo, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone (task, writer)-sharded E9 content-control runner.")
    ap.add_argument("--stage", choices=["smoke", "content", "score"], default="content")
    ap.add_argument("--task", choices=list(config.TASKS))
    ap.add_argument("--writer", help="Writer model ID (content stage)")
    ap.add_argument("--exps", default=",".join(E9_DEFAULT_EXPS), help="Comma-separated source exps (default: E4,E7,E10,E14)")
    ap.add_argument("--limit", type=int, default=5, help="Sample size for --stage smoke")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "smoke":
        print(json.dumps(run_judge_smoke(limit=args.limit), indent=2))
    elif args.stage == "content":
        if not (args.task and args.writer):
            ap.error("--stage content requires --task and --writer")
        exps = tuple(e.strip() for e in args.exps.split(",") if e.strip())
        n = run_e9_shard(args.task, args.writer, workers=args.workers, exps=exps)
        print(json.dumps({"stage": "content", "task": args.task, "writer": args.writer, "exps": list(exps), "checked": n}))
    else:
        export_blinded_sheet_if_missing()
        analyses.E9(stage="score", workers=args.workers)


if __name__ == "__main__":
    main()
