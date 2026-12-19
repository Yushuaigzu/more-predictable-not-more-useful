"""Ordered, resumable A2 scoring. Retain only the note IDs and their log probabilities."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

from graph_notes.scorer import MODELS, WORKERS, live, require, resume, run_resumable, validate
from scoring_common import (OUT, REPORTS, ROOT, atom, dump, file_sha, line, locked,
                         passed_smoke, server_only, utc)
from .encoding import MAX_INPUT, encode
from .materials import COUNTS, CONTROL, jobs


def fields(job, mid, length):
    require(0 < length <= MAX_INPUT, "Prompt exceeds 32768 tokens")
    return dict(**job.fields(mid), prompt_tokens=length)


def verify_row(row, job, tok, mid):
    ids, ix = encode(tok, mid, job)
    validate(row, fields(job, mid, len(ids)), [ids[k] for k in ix])
    require(all(v <= .001 for v in row["logprobs"]), "Positive log-probability")


def score(client, tok, mid, job):
    ids, ix = encode(tok, mid, job)
    identity = fields(job, mid, len(ids))
    lp = client.prompt_logprobs(mid, ids)
    require(len(ids) == len(lp), "Incomplete prompt logprobs")
    note_ids = [ids[i] for i in ix]
    row = dict(**identity, token_ids=note_ids, logprobs=[lp[i] for i in ix])
    validate(row, identity, note_ids)
    require(all(v <= .001 for v in row["logprobs"]), "Positive log-probability")
    return row


def schedule_for(mid, phase):
    data = jobs()
    pre = json.loads((REPORTS/"a2_preflight.json").read_bytes())
    require(pre["passed"] and pre["schedule_sha256"] == file_sha(REPORTS/"A2_schedule.json"),
            "A2 input checks not complete")
    lengths = json.loads((REPORTS / f"A2_lengths_{mid}.json").read_bytes())
    require(lengths["reader"] == mid and lengths["passed"] and
            file_sha(REPORTS/f"A2_lengths_{mid}.json") == pre["length_checks"][mid],
            "Length inventory mismatch")
    omit = {(x["task"],x["instance_id"],x["writer"],x["context"]) for x in lengths["too_long"]}
    selected = {ctx: [j for j in js if j.key() not in omit] for ctx,js in data.items()}
    require(sum(COUNTS.values())-sum(map(len,selected.values())) == len(omit),
            "Unaccounted length exclusions")
    result = {"R":selected["R"], "H1":selected["H1"]}
    if phase in ("A2-control","H2-control","H2-rest"):
        result["H2"] = selected["H2"] if phase=="H2-rest" else [
            j for j in data["H2"][:CONTROL] if j.key() not in omit]
    return result


def run(client, tok, mid, groups, path, workers, timing_dir=None):
    require(1 <= workers <= WORKERS[mid], "Invalid number of requests")
    work = [j for js in groups.values() for j in js]
    with locked(path) as stream:
        done = resume(stream, work, tok, mid, verify_row=verify_row)
        print(utc(), mid, "validated", done, "rows already present", flush=True)
        base = 0
        for context, data in groups.items():
            current = max(0, min(done-base, len(data)))
            base += len(data)
            if current == len(data):
                continue
            begin, start = utc(), time.monotonic()
            speed = None
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx in range(current, len(data), 4*workers):
                    batch = data[idx:idx+4*workers]
                    answers = pool.map(lambda j: score(client,tok,mid,j), batch)
                    for offset, job in enumerate(batch, 1):
                        try:
                            row = next(answers)
                        except Exception as exc:
                            raise RuntimeError(f"Scoring stopped at {job.fields(mid)}") from exc
                        stream.write(line(row))
                        stream.flush()
                        n = idx+offset-current
                        if n==500:
                            elapsed = time.monotonic()-start
                            speed = dict(reader=mid, context=context, start=begin, end=utc(),
                                start_row=current, n=n, seconds=elapsed,
                                projected_context_seconds=elapsed*COUNTS[context]/n,
                                projected_all_contexts_seconds_at_this_rate=elapsed*sum(COUNTS.values())/n)
                            print("500-row timing", speed, flush=True)
                            if timing_dir:
                                timing = timing_dir / f"A2_timing_{mid}_{context}.json"
                                if not timing.exists():
                                    dump(timing, speed)
                        if n%500==0:
                            print(utc(),mid,context,current+n,"of",len(data),flush=True)
                    os.fsync(stream.fileno())
            print(utc(),mid,context,"added",len(data)-current,"seconds",time.monotonic()-start,flush=True)
    return len(work)-done


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--reader", choices=MODELS, required=True)
    arg.add_argument("--phase", choices=("R-H1","A2-control","H2-control","H2-rest"), required=True)
    arg.add_argument("--workers", type=int)
    args = arg.parse_args()
    mid = args.reader
    server_only()
    require(mid in passed_smoke(), "Reader has not passed Stage 1")
    if args.phase=="H2-rest":
        gate = json.loads((REPORTS / "H2_gate.json").read_bytes())
        require(gate["passed"] and mid in gate["readers"], "H2 control required")
    groups = schedule_for(mid,args.phase)
    client, tok = live(mid)
    path = OUT / f"A2_scores_{mid}.jsonl"
    pending = ROOT / "work" / (path.name + ".inprogress")
    # While independent earlier stages are being checksummed, publish this
    # reader's first phase atomically. A restart validates the pending prefix.
    if pending.exists():
        require(args.phase=="A2-control" and not path.exists(), "Finish the pending control first")
    target = pending if args.phase=="A2-control" and not path.exists() else path
    if args.phase in ("H2-control","H2-rest"):
        minimum = sum(len(groups[ctx]) for ctx in ("R","H1"))
        require(path.exists() and sum(1 for _ in path.open("rb")) >= minimum,
                "R and H1 must be completed first")
    added = run_resumable(run,client,tok,mid,groups,target,args.workers or WORKERS[mid],REPORTS)
    if target == pending:
        require(not path.exists(), "Unexpected score file was created concurrently")
        os.replace(pending,path)
    print(utc(),mid,"added",added,"complete",sum(map(len,groups.values())))


if __name__ == "__main__":
    main()
