"""Read-only audit of ordered identities, prompt lengths and note token IDs.

The server builds reference digests from the frozen inputs and pinned tokenizers
without an inference client. The local check uses only the delivered records.
Log probabilities are outside these digests and are checked by check_delivery.py.
"""
import argparse
import gc
import hashlib
import json

from scoring_common import MODELS, OUT, REPORTS, PLAN_HASH, dump, file_sha, require, rows, utc


def fingerprint(records, checkpoints):
    digest = hashlib.sha256()
    result = {}
    count = 0
    for count, record in enumerate(records, 1):
        encoded = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")
        digest.update(encoded + b"\n")
        if count in checkpoints:
            result[str(count)] = digest.hexdigest()
    require(count in checkpoints, "Unexpected audit record count")
    return result


def reference_rows(stage, mid, tok, jobs):
    from graph_notes.scorer import encode as graph_encode
    from handoff_scores.encoding import encode as handoff_encode

    for job in jobs:
        fields = job.fields(mid)
        if stage == "A1":
            ids, span = graph_encode(tok, mid, job.parts())
        else:
            ids, span = handoff_encode(tok, mid, job)
            fields["prompt_tokens"] = len(ids)
        yield dict(**fields, token_ids=[ids[i] for i in span])


def build():
    from idiolects import config, tokenization
    from scoring_common import server_only
    from graph_notes.scorer import checked_snapshot, jobs
    from handoff_scores.encoding import generation_prompt
    from handoff_scores.materials import CONTROL, inventory, jobs as handoffs

    server_only()
    graph, groups = jobs(config.RESULTS), handoffs()
    schedule = REPORTS / "A2_schedule.json"
    require(inventory(groups) == json.loads(schedule.read_bytes()), "Changed schedule")
    control = len(groups["R"]) + len(groups["H1"]) + CONTROL
    full = [j for key in ("R", "H1", "H2") for j in groups[key]]
    require((len(graph), control, len(full)) == (17280, 12936, 17580), "Schedule size")
    for mid in MODELS:
        checked_snapshot(mid)
        dest = REPORTS / f"token_reference_{mid}.json"
        source = dict(reader=mid, plan_sha256=PLAN_HASH, schedule_sha256=file_sha(schedule),
                      revision=config.models()[mid]["revision"])
        if dest.is_file():
            prev = json.loads(dest.read_bytes())
            require(prev["source"] == source, "Reference source changed")
            continue
        started = utc()
        tok = tokenization.tokenizer(mid)
        a1 = fingerprint(reference_rows("A1", mid, tok, graph), (len(graph),))
        a2 = fingerprint(reference_rows("A2", mid, tok, full), (control, len(full)))
        dump(dest, dict(source=source, start=started, end=utc(), A1=a1, A2=a2))
        print(utc(), mid, "reference digests saved", flush=True)
        generation_prompt.cache_clear()
        tokenization._load.cache_clear()
        del tok
        gc.collect()


def check(stage):
    phase = "A1" if stage == "A1" else "A2"
    count = {"A1": 17280, "A2-control": 12936, "A2": 17580}[stage]
    checks = {}
    for mid in MODELS:
        ref = json.loads((REPORTS / f"token_reference_{mid}.json").read_bytes())
        require(ref["source"]["reader"] == mid and ref["source"]["plan_sha256"] == PLAN_HASH
                and ref["source"]["schedule_sha256"] == file_sha(REPORTS / "A2_schedule.json"),
                "Wrong reference")
        path = OUT / f"{phase}_scores_{mid}.jsonl"
        fields = ({k: v for k, v in row.items() if k != "logprobs"} for row in rows(path))
        observed = fingerprint(fields, (count,))[str(count)]
        require(observed == ref[phase][str(count)], f"Token audit failed for {path.name}")
        checks[mid] = dict(rows=count, ordered_fields_sha256=observed, file_sha256=file_sha(path))
    dump(REPORTS / f"token_check_{stage}.json",
         dict(checked=utc(), stage=stage, passed=True, checks=checks))
    print(stage, len(checks) * count, "records matched the pinned tokenizers and sources")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["reference", "A1", "A2-control", "A2"])
    action = parser.parse_args().action
    if action == "reference":
        build()
    else:
        check(action)
