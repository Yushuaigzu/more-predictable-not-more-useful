"""Only the prescribed H2 control, restricted to the fixed first 200 notes per writer."""
from __future__ import annotations

import argparse
import json
import math
from statistics import fmean

from scoring_common import (MODELS, REPORTS, OUT, checked_source, dump, rows, require,
                         server_only, passed_smoke, file_sha, utc)
from .materials import CONTROL, jobs, inventory


def decision(own, baseline, reader_values):
    require(all(math.isfinite(v) for v in [own,baseline,*reader_values]), "Nonfinite H2 control")
    return own < baseline and own == min(reader_values)


def run():
    mids = list(passed_smoke())
    require(mids, "No eligible H2 readers")
    plan = jobs()
    require(inventory(plan)==json.loads((REPORTS/"A2_schedule.json").read_bytes()),
            "Preselected controls changed")
    sample = plan["H2"][:CONTROL]
    expected = {(j.task,j.instance_id,j.writer):j for j in sample}
    require(len(expected) == CONTROL, "Duplicate control rows")
    values = {}
    for mid in mids:
        values[mid] = {}
        for r in rows(OUT/f"A2_scores_{mid}.jsonl"):
            if r["context"]!="H2":
                continue
            k = r["task"],r["instance_id"],r["writer"]
            require(k in expected and k not in values[mid], "H2 must pause at its fixed control")
            require(all(r[key]==val for key,val in expected[k].fields(mid).items()), "H2 row mismatch")
            require(0<len(r["logprobs"])==len(r["token_ids"]) and
                    all(math.isfinite(x) and x<=.001 for x in r["logprobs"]), "Invalid scores")
            values[mid][k] = -fmean(r["logprobs"])
        require(values[mid].keys()==expected.keys(), "Missing H2 control rows for "+mid)
    old = {}
    for r in rows(checked_source("E12/xsur.jsonl")):
        k=r["task"],r["instance_id"],r["writer"]
        if k in expected and r["reader"]==r["writer"] and r["writer"] in mids:
            require(k not in old, "Duplicate E12 reference")
            old[k]=r["xsur"]
    criteria = {}
    for writer in mids:
        ks=[k for k in expected if k[2]==writer]
        require(len(ks)==200 and all(k in old for k in ks), "Missing E12 control")
        baseline = fmean(old[k] for k in ks)
        means = {mid:fmean(values[mid][k] for k in ks) for mid in mids}
        own = means[writer]
        criteria[writer] = dict(n=len(ks),context_free_nll=baseline,own_h2_nll=own,
                                lowest_h2_nll=min(means.values()),
                                lowest_readers=[m for m in mids if means[m]==min(means.values())],
                                below_context_free=own<baseline,lowest=own==min(means.values()),
                                passed=decision(own,baseline,list(means.values())))
    missing_writers = [mid for mid in MODELS if mid not in mids]
    return dict(checked=utc(),readers=mids,writer_checks=criteria,unavailable_writers=missing_writers,
                schedule_sha256=file_sha(REPORTS/"A2_schedule.json"),
                aggregation="Equal-weight mean of 200 per-note mean negative log probabilities",
                passed=not missing_writers and all(r["passed"] for r in criteria.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--recheck",action="store_true")
    args=p.parse_args()
    server_only()
    dest=REPORTS/"H2_gate.json"
    if args.recheck:
        old=json.loads(dest.read_bytes())
        require(old["attempt"]==1 and not old["passed"],"Already checked")
    else:
        require(not dest.exists(),"Already checked")
    gate=run()
    gate["attempt"]=2 if args.recheck else 1
    dump(REPORTS/f'H2_gate_attempt_{gate["attempt"]}.json',gate)
    dump(dest,gate)
    print(json.dumps(gate))
    if not gate["passed"]:
        raise SystemExit(3)
