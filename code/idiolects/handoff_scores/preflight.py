"""CPU-only prompt and limit checks. Never scores a token or starts a server."""
import argparse
from collections import Counter
import gc
import json
import time
import unittest

from idiolects import tokenization
from graph_notes.scorer import MODELS, checked_snapshot, require
from scoring_common import (REPORTS, SEED, dump, file_sha, line, atom, passed_smoke, server_only, utc)
from .encoding import encode, generation_prompt, MAX_INPUT
from .materials import inventory, jobs, COUNTS


def checks():
    from . import test_offline
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_offline)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed = bool(result.wasSuccessful() and not result.skipped and result.testsRun >= 11)
    dump(REPORTS / "A2_boundaries.json", dict(tests=result.testsRun, errors=len(result.errors),
         failures=len(result.failures), skipped=len(result.skipped), passed=passed, end=utc()))
    require(passed, "Offline boundary checks failed")


def lengths(mid):
    checked_snapshot(mid)
    data = jobs()
    require(inventory(data) == json.loads((REPORTS/"A2_schedule.json").read_bytes()),
            "Schedule digest changed")
    result = dict(reader=mid, start=utc(), limit=MAX_INPUT, counts={}, too_long=[],
                  schedule_sha256=file_sha(REPORTS/"A2_schedule.json"))
    tok = tokenization.tokenizer(mid)
    for context, work in data.items():
        lens = []
        begin = time.monotonic()
        for i,job in enumerate(work):
            ids, ix = encode(tok,mid,job)
            length = len(ids)
            lens.append(length)
            if length > MAX_INPUT:
                result["too_long"].append(dict(**job.fields(mid), stage="A2", prompt_tokens=length,
                    error=f"Uncut prompt and note have {length} tokens, limit is {MAX_INPUT}"))
            if i%1000==999:
                print(utc(),mid,context,"encoded",i+1,flush=True)
        result["counts"][context] = dict(n=len(lens),largest=max(lens),smallest=min(lens),
            tokens=sum(lens),seconds=time.monotonic()-begin)
        print(utc(),mid,context,result["counts"][context],flush=True)
    result.update(passed=all(result["counts"][c]["n"]==n for c,n in COUNTS.items()),end=utc())
    dump(REPORTS/f"A2_lengths_{mid}.json",result)
    generation_prompt.cache_clear()
    tokenization._load.cache_clear()
    gc.collect()


def summarize():
    eligible = list(passed_smoke())
    require(eligible,"No eligible reader")
    checks = json.loads((REPORTS/"A2_cache_checks.json").read_bytes())
    tests = json.loads((REPORTS/"A2_boundaries.json").read_bytes())
    fp = file_sha(REPORTS/"A2_schedule.json")
    require(checks["passed"] and tests["passed"],"Offline checks failed")
    out = dict(readers=eligible, schedule_sha256=fp, seed=SEED, cache_checks=checks["passed"],
               boundary_tests=tests["tests"], length_checks={}, overlength=0, passed=False)
    missing = []
    for mid in eligible:
        path=REPORTS/f"A2_lengths_{mid}.json"
        lengths_doc = json.loads(path.read_bytes())
        require(lengths_doc["passed"] and lengths_doc["reader"]==mid and
                lengths_doc["schedule_sha256"]==fp,"Incomplete length check "+mid)
        missing += lengths_doc["too_long"]
        out["length_checks"][mid]=file_sha(path)
    atom(REPORTS/"A2_overlength.jsonl","".join(line(m).decode() for m in missing))
    out.update(overlength=len(missing),passed=True,end=utc())
    dump(REPORTS/"a2_preflight.json",out)
    print(out)


if __name__ == "__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("step",choices=("boundaries","lengths","summary"))
    arg.add_argument("readers",nargs="*")
    args=arg.parse_args()
    server_only()
    if args.step=="boundaries":
        checks()
    elif args.step=="summary":
        summarize()
    else:
        require(args.readers,"Specify the Stage 1 readers")
        qualified = set(passed_smoke())
        for mid in args.readers:
            require(mid in qualified, "This reader did not pass Stage 1")
            lengths(mid)
