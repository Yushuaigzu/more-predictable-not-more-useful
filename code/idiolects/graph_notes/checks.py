"""Offline-testable smoke checks. No deployment or inference on import."""
from collections import defaultdict
import json
import math
from statistics import fmean

from idiolects import config
from .scorer import Job, require, score

E12_LIMIT = 0.01  # strict mean absolute error, nats per note token
QUESTION_COUNT = 20


def e12_samples(results, reader):
    doc = json.loads((results / "E12" / f"prompt_logprobs_smoke_{reader}.json").read_bytes())
    model = config.models()[reader]
    require((doc["model"], doc["hf_id"], doc["revision"]) ==
            (reader, model["hf_id"], model["revision"]), "E12 model mismatch")
    refs = doc["results"]

    def key(r):
        return r["task"], r["instance_id"], r["writer"]

    needed = {key(r) for r in refs}
    require(doc["all_ok"] and len(needed) == len(refs) == doc["n_checked"] == 5
            and all(r["origin"] == "E4" and math.isfinite(r["xsur"]) for r in refs),
            "Expected five distinct E4 references")
    matches = defaultdict(list)
    with (results / "E4/summaries.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["budget"] == "medium" and key(row) in needed:
                matches[key(row)].append(row["text"])
    out = []
    for ref in refs:
        texts = matches[key(ref)]
        require(len(texts) == 1 and texts[0].strip(), "Missing or ambiguous E4 note")
        job = Job({"uid": ref["instance_id"]}, ref["writer"], "medium", texts[0], "N")
        out.append((job, ref["xsur"]))
    return out


def e12_gate(pairs):
    require(len(pairs) == 5, "Need exactly five reference scores")
    errors = [abs(a - b) for a, b in pairs]
    require(all(map(math.isfinite, errors)), "Nonfinite E12 comparison")
    mae = fmean(errors)
    return dict(mean_absolute_difference=mae, limit_exclusive=E12_LIMIT, passed=mae < E12_LIMIT)


def question_gate(pairs):
    """Each note contributes one absolute difference, regardless of its length."""
    require(len(pairs) == QUESTION_COUNT, "Need exactly 20 question comparisons")
    differences = []
    for a, b in pairs:
        for row in (a, b):
            require(len(row["token_ids"]) == len(row["logprobs"]) > 0 and
                    all(type(x) in (int, float) and math.isfinite(x) for x in row["logprobs"]),
                    "Invalid log-probabilities in question check")
        ids_equal = a["token_ids"] == b["token_ids"]
        left, right = a["logprobs"], b["logprobs"]
        # A token-wise maximum is undefined for unaligned sequences.
        largest = max(abs(x-y) for x, y in zip(left, right, strict=True)) if ids_equal else None
        differences.append(dict(uid=a["uid"], arm=a["arm"], writer=a["writer"],
                                token_ids_equal=ids_equal, exact=ids_equal and left == right,
                                abs_mean_difference=abs(fmean(left) - fmean(right)),
                                max_abs_logprob_difference=largest))
    matching = sum(x["token_ids_equal"] for x in differences)
    exact = sum(x["exact"] for x in differences)
    mae = fmean(x["abs_mean_difference"] for x in differences)
    largest = (max(x["max_abs_logprob_difference"] for x in differences)
               if matching == QUESTION_COUNT else None)
    return dict(matching_ids=matching, exact=exact, required=QUESTION_COUNT,
                mean_absolute_difference=mae, limit_exclusive=E12_LIMIT,
                max_abs_logprob_difference=largest, comparisons=differences,
                passed=matching == QUESTION_COUNT and mae < E12_LIMIT)


def samples(work):
    # Use 20 distinct cases, cycle through the six writers and six note types.
    # Time 250 other N/R pairs in the same interleaved order as the full run.
    r = [job for job in work if job.context == "R"]
    checks = [r[i*36 + (i % 6)*6 + ((i + i//6) % 6)] for i in range(QUESTION_COUNT)]
    timing = work[QUESTION_COUNT*72:QUESTION_COUNT*72 + 500]
    require(len({j.case["uid"] for j in checks}) == QUESTION_COUNT and len(timing) == 500,
            "Wrong smoke schedule")
    return checks, timing


def compare_e12(client, tok, reader, refs):
    pairs, records = [], []
    for job, ref in refs:
        row = score(client, tok, reader, job)
        observed = -fmean(row["logprobs"])
        pairs.append((observed, ref))
        records.append(dict(**row, reference_nll=ref, measured_nll=observed))
    return dict(**e12_gate(pairs), records=records)


def compare_questions(client, tok, reader, checks):
    pairs = []
    for job in checks:
        before, note, after = job.parts()
        other = job.parts(1)
        require(other[:2] == (before, note) and other[2] != after, "Question unchanged")
        pairs.append((score(client, tok, reader, job), score(client, tok, reader, job, 1)))
    return dict(**question_gate(pairs), scores=pairs)
