"""Gate first. The repeat passes are independent live API calls, never a cache lookup."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

from idiolects import config, judge
from scoring_common import (ROOT, OUT, REPORTS, SEED, atom, dump, file_sha, line, locked,
                         require, server_only, sha, utc)
from scoring_log import redact
from . import HF_ID, REVISION
from .materials import questions, targets, distinct, render, control, protocol


def client():
    from openai import OpenAI
    m = config.models()["J2"]
    require(m["hf_id"] == HF_ID and m["revision"] == REVISION and
            config.load("models")["host"] == "localhost" and "base_url" not in m, "Unpinned judge")
    api = OpenAI(base_url=f"http://localhost:{m['port']}/v1", api_key="EMPTY", max_retries=0, timeout=600)
    require([m.id for m in api.models.list().data] == [HF_ID], "Unexpected served model")
    return api


def call(api, prompt):
    """Keep the exact returned string. A second failure is never translated to a label."""
    attempts = []
    for _ in range(2):
        try:
            result = api.chat.completions.create(model=HF_ID, messages=[dict(role="user", content=prompt)],
                        max_tokens=16, temperature=0.0, seed=13, top_p=1.0)
            raw = result.choices[0].message.content
            try:
                label = int(judge._yes(raw))
            except (TypeError, ValueError) as exc:
                attempts.append(dict(raw_output=raw, error=redact(str(exc))))
                continue
            return dict(raw_output=raw, label=label, failed_attempts=attempts)
        except Exception as exc:
            attempts.append(dict(error=redact(type(exc).__name__ + " " + str(exc))[:400]))
    return dict(raw_output=None, label=None, error=attempts[-1]["error"], failed_attempts=attempts)


def judge_pair(api, q, pair):
    prompt = render(q, pair)
    return dict(instance_id=pair.iid, answer_sha256=pair.key[1], prompt_sha256=sha(prompt),
                **call(api, prompt))


def evaluate(records):
    require(set(records) == {"gold", "swapped", "repeat_a", "repeat_b"}, "Wrong control groups")
    require([len(records[k]) for k in ("gold", "swapped", "repeat_a", "repeat_b")] == [100, 100, 200, 200],
            "Incomplete gate")
    yes = sum(r["label"] == 1 for r in records["gold"])
    no = sum(r["label"] == 0 for r in records["swapped"])
    repeats = list(zip(records["repeat_a"], records["repeat_b"], strict=True))
    require(all(a["prompt_sha256"] == b["prompt_sha256"] for a,b in repeats), "Mismatched repeat")
    agrees = [a["label"] is not None and a["label"] == b["label"] for a,b in repeats]
    allrows = [row for group in records.values() for row in group]
    invalid = sum(row["label"] is None for row in allrows)
    for r in allrows:
        if r["label"] is not None:
            require(type(r["label"]) is int and int(judge._yes(r["raw_output"])) == r["label"],
                    "Parsed and stored labels differ")
    return dict(gold_yes=yes, gold_n=100, swapped_no=no, swapped_n=100,
                repeat_matches=sum(agrees), repeat_n=200, valid=600-invalid, total=600,
                retries=sum(bool(r["failed_attempts"]) for r in allrows), missing=invalid,
                first_50_same_labels=sum(agrees[:50]),
                first_50_same_strings=sum(a["raw_output"] is not None and a["raw_output"] == b["raw_output"]
                                          for a,b in repeats[:50]),
                passed=yes >= 95 and no >= 95 and sum(agrees) >= 196 and invalid == 0)


def run_gate(api, q, unique, workers, attempt):
    start = utc()
    groups, donors = control(q, unique)
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group, pairs in groups.items():
            # Complete one pass before dispatching the next. No API response caching.
            results[group] = list(pool.map(lambda pair: judge_pair(api, q, pair), pairs))
            print(utc(), "gate", group, len(results[group]), flush=True)
    gate = dict(model=HF_ID, revision=REVISION, seed=SEED, temperature=0, max_tokens=16,
                start=start, end=utc(), attempt=attempt, swapped_donors=donors,
                sample_sha256=file_sha(REPORTS / "A3_sample.json"),
                thresholds=dict(gold_yes=95, swapped_no=95, repeat_matches=196, valid=600),
                **evaluate(results), records=results)
    dump(REPORTS / f"A3_gate_attempt_{attempt}.json", gate)
    dump(OUT / "A3_gate.json", gate)
    return gate


def validate_result(row, pair, q):
    require((row["instance_id"], row["answer_sha256"]) == pair.key and
            row["prompt_sha256"] == sha(render(q, pair)), "Wrong pair in resume file")
    if row["label"] is None:
        require(row["error"] and len(row["failed_attempts"]) == 2, "Invalid failure record")
    else:
        require(type(row["label"]) is int and int(judge._yes(row["raw_output"])) == row["label"],
                "Wrong stored label")


def checkpoint(stream, pairs, q):
    """Keep every committed pair, discard only an incomplete final write."""
    stream.seek(0)
    results = {}
    while True:
        pos = stream.tell()
        buf = stream.readline()
        if not buf:
            break
        if not buf.endswith(b"\n"):
            stream.truncate(pos)
            os.fsync(stream.fileno())
            break
        require(len(results) < len(pairs), "Unexpected extra record")
        pair = pairs[len(results)]
        row = json.loads(buf)
        validate_result(row, pair, q)
        results[pair.key] = row
    stream.seek(0, os.SEEK_END)
    return results


def expand(data, results):
    for t in data:
        r = results[t.pair.key]
        if r["label"] is None:
            yield False, dict(stage="A3", **t.fields(), error=r["error"], attempts=r["failed_attempts"])
        else:
            yield True, dict(**t.fields(), label=r["label"], raw_output=r["raw_output"])


def run_labels(api, q, data, pairs, workers):
    require(json.loads((OUT / "A3_gate.json").read_bytes())["passed"], "Gate did not pass")
    path = ROOT / "work/A3_pairs.jsonl"
    with locked(path) as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        results = checkpoint(stream, pairs, q)
        done = len(results)
        start = time.monotonic()
        print(utc(), "committed pairs", done, "remaining", len(pairs)-done, flush=True)
        for i in range(done, len(pairs), workers*4):
            batch = pairs[i:i+workers*4]
            fn = lambda pair: judge_pair(api, q, pair)
            for pair, row in zip(batch, pool.map(fn, batch), strict=True):
                validate_result(row, pair, q)
                stream.write(line(row))
                stream.flush()
                results[pair.key] = row
                n = len(results) - done
                if n == 500 and not (REPORTS / "A3_timing.json").exists():
                    elapsed = time.monotonic()-start
                    dump(REPORTS / "A3_timing.json", dict(start_pair=done, n=n, seconds=elapsed,
                         distinct_pairs=len(pairs), estimated_seconds=elapsed*len(pairs)/n))
                if n % 500 == 0:
                    print(utc(), "processed pairs", len(results), flush=True)
            os.fsync(stream.fileno())
            # A sustained transport failure is an engineering fault, not a model verdict.
            if all("error" in results[p.key] and
                   all("raw_output" not in a for a in results[p.key]["failed_attempts"]) for p in batch):
                raise RuntimeError("All calls in batch failed in transport. Inspect owned server.")
    require(len(results) == len(pairs), "Pair count mismatch")
    valid, missing = [], []
    for ok, obj in expand(data, results):
        (valid if ok else missing).append(line(obj).decode())
    atom(OUT / "A3_labels.jsonl", "".join(valid))
    atom(REPORTS / "A3_missing.jsonl", "".join(missing))
    dump(REPORTS / "A3_totals.json", dict(pairs=len(results), rows=len(valid), missing=len(missing),
        retries=sum(bool(r["failed_attempts"]) for r in results.values()),
        invalid_pairs=sum(r["label"] is None for r in results.values()), end=utc()))
    print(utc(), "labels", len(valid), "missing", len(missing), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--recheck-gate", action="store_true")
    args = parser.parse_args()
    server_only()
    require(1 <= args.workers <= 8, "Invalid concurrency")
    q = questions()
    data = targets(q)
    pairs = distinct(data)
    frozen = json.loads((REPORTS / "A3_sample.json").read_bytes())
    require(protocol(q, data, pairs) == frozen, "Preselected gate sample or prompts changed")
    api = client()
    path = OUT / "A3_gate.json"
    if path.exists():
        gate = json.loads(path.read_bytes())
        require(gate["sample_sha256"] == file_sha(REPORTS / "A3_sample.json")
                and gate["revision"] == REVISION and evaluate(gate["records"])["passed"] == gate["passed"],
                "Stored gate is inconsistent")
        if args.recheck_gate:
            require(gate["attempt"] == 1 and not gate["passed"], "Only one recheck after failure is allowed")
            gate = run_gate(api, q, pairs, args.workers, 2)
    else:
        require(not args.recheck_gate, "No previous gate")
        gate = run_gate(api, q, pairs, args.workers, 1)
    print("Gate", evaluate(gate["records"]), flush=True)
    if not gate["passed"]:
        raise SystemExit(3)
    run_labels(api, q, data, pairs, args.workers)


if __name__ == "__main__":
    main()
