"""Build and hash the instruction, answer pairs, and fixed control sample."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import random

from idiolects import config, judge
from scoring_common import MODELS, SEED, inputs, rows, checked_source, file_sha, require, sha, dump, REPORTS


@dataclass(frozen=True)
class Pair:
    iid: str
    response: str

    @property
    def key(self):
        return (self.iid, sha(self.response))


@dataclass(frozen=True)
class Target:
    source: str
    pair: Pair
    writer: str | None
    reader: str
    condition: str

    def fields(self):
        return dict(source=self.source, instance_id=self.pair.iid, writer=self.writer,
                    reader=self.reader, condition=self.condition, answer_sha256=self.pair.key[1])


def questions():
    data = {r["instance_id"]: r for r in inputs("longmemeval") if r["meta"]["abstention"] is False}
    require(len(data) == 282 == len({r["meta"]["question"] for r in data.values()}),
            "Different question inventory")
    rubric = config.PROMPTS / "longmemeval_judge.json"
    protocol = json.loads((config.RESULTS / "E4/protocol_longmemeval.json").read_bytes())
    require(file_sha(rubric) == protocol["prompts"][rubric.name], "Judge template changed")
    return data


def targets(q):
    data, seen = [], set()
    for source in ("E4", "E3"):
        for r in rows(checked_source(source + "/runs.jsonl")):
            if r["task"] != "longmemeval" or r["instance_id"] not in q:
                continue
            answer = r["answer"]
            require(isinstance(answer, str) and r["reader"] in MODELS and r["sample"] == 0
                    and r["exp"] == source, "Invalid source row")
            if source == "E4":
                require(r["writer"] in MODELS and r["condition"] == "default" and r["budget"] == "medium",
                        "Unexpected E4 arm")
            else:
                require(r["writer"] is None and r["condition"] in ("none", "full"), "Unexpected E3 arm")
            pair = Pair(r["instance_id"], answer)
            target = Target(source, pair, r["writer"], r["reader"], r["condition"])
            key = source, pair.iid, target.writer, target.reader, target.condition
            require(key not in seen, "Duplicate evaluation row")
            seen.add(key)
            data.append(target)
    require(Counter(t.source for t in data) == {"E4": 10152, "E3": 3384}, "Source counts changed")
    return data


def distinct(targets):
    unique = {}
    for target in targets:
        p = target.pair
        require(unique.setdefault(p.key, p) == p, "Answer digest collision")
    return [unique[k] for k in sorted(unique)]


def render(q, pair):
    item = q[pair.iid]
    spec = judge.lme_templates()[item["meta"]["question_type"]]
    return spec.format(question=item["meta"]["question"], answer=item["gold_answer"][0], response=pair.response)


def control(q, unique):
    """Seed once. Sort the population before each draw, independent of record order."""
    rng = random.Random(SEED)
    keys = sorted(k for k,r in q.items() if r["meta"]["question_type"] != "single-session-preference")
    selected = rng.sample(keys, 100)
    gold, decoys, donors = [], [], []
    for k in selected:
        question = q[k]
        answer = question["gold_answer"][0]
        candidates = [i for i in keys if i != k
                      and q[i]["meta"]["question_type"] == question["meta"]["question_type"]
                      and q[i]["gold_answer"][0].strip().casefold() != answer.strip().casefold()]
        require(candidates, "No different same-type answer")
        donor = rng.choice(candidates)
        donors.append(donor)
        gold.append(Pair(k, answer))
        decoys.append(Pair(k, q[donor]["gold_answer"][0]))
    real = rng.sample(unique, 200)
    return {"gold": gold, "swapped": decoys, "repeat_a": real, "repeat_b": real}, donors


def protocol(q, data, unique):
    groups, donors = control(q, unique)
    def identify(pair):
        return dict(instance_id=pair.iid, answer_sha256=pair.key[1], prompt_sha256=sha(render(q, pair)))
    fingerprint = hashlib.sha256()
    for p in unique:
        fingerprint.update(bytes.fromhex(sha(render(q, p))))
    return dict(seed=SEED, questions=len(q), rows=dict(Counter(t.source for t in data)),
                distinct_by_source={s: len({t.pair.key for t in data if t.source == s}) for s in ("E4", "E3")},
                distinct_pairs=len(unique), sorted_prompt_digest=fingerprint.hexdigest(),
                rubric_sha256=file_sha(config.PROMPTS / "longmemeval_judge.json"),
                controls={name: [identify(p) for p in ps] for name, ps in groups.items() if name!="repeat_b"},
                swapped_donors=donors)


if __name__ == "__main__":
    q = questions()
    t = targets(q)
    unique = distinct(t)
    obj = protocol(q, t, unique)
    path = REPORTS / "A3_sample.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == obj, "Control sample changed")
    else:
        dump(path, obj)
    print({k:v for k,v in obj.items() if k not in ("controls", "swapped_donors")})
