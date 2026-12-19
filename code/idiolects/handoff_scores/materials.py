"""Reconstruct frozen E4 messages. No environment, cache access, or inference."""
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import random

from idiolects import config, protocol, reader, tasks, writer
from idiolects.conditions import Condition, FRAMING
from idiolects.schemas import Instance
from scoring_common import (INPUTS, MODELS, REPORTS, SEED, inputs, rows, checked_source, require,
                         sha, file_sha, dump)

COUNTS = {"R": 5892, "H1": 5844, "H2": 5844}
CONTROL = 200 * len(MODELS)
DEFAULT = Condition()
# A marker identifies the slot even if the note also occurs elsewhere in the prompt.
MARKER = "\ufdd0SUPPLEMENTARY_NOTES_SLOT\ufdd1"


@dataclass(frozen=True)
class Job:
    task: str
    instance_id: str
    writer: str
    context: str
    before: str
    note: str
    after: str

    def fields(self, mid):
        return dict(task=self.task, instance_id=self.instance_id, writer=self.writer,
                    context=self.context, reader=mid, note_sha256=sha(self.note))

    def prompt(self):
        if self.context == "H2":
            return self.before
        return self.before + self.note + self.after

    def messages(self):
        return [{"role": "user", "content": self.prompt()}]

    def key(self):
        return self.task, self.instance_id, self.writer, self.context


def r_prompt(task, inst, note):
    """First message of reader.read with fold_system=True."""
    if task.kind == "memory":
        m = inst.meta
        return config.prompt("reader_lme_default").format(
            framing=FRAMING[DEFAULT.framing], summary=note,
            question_date=m["question_date"], question=m["question"])
    block = reader._notes_block(task, inst, note, DEFAULT)
    first = f"{inst.task_statement}\n\n{block}\n\n"
    if task.name == "alfworld":
        # TWEnv.observation() at this cut is the last replayed observation.
        require(inst.prefix and inst.prefix[-1].action != "<parse-failure>", "Missing cut observation")
        first += f"Current observation: {inst.prefix[-1].observation}\n\n"
    first += "Continue the task."
    return f"{reader.agent_system(task, DEFAULT)}\n\n{first}"


def prefixes(task, inst, history):
    budget = config.budget_words(task.name, "medium")
    if task.kind == "memory":
        h1 = f"SESSIONS:\n{history}\n\nMEMORY NOTES:\n"
        template = config.prompt("writer_default_memory")
        prompt = template.format(previous_notes="(no notes yet)", material=history, budget=budget)
    else:
        h1 = (f"TASK:\n{inst.task_statement}\n\nWORK SO FAR:\n{history}\n\n"
              "NOTES FROM EARLIER WORK ON THIS TASK:\n")
        template = config.prompt("writer_default_agent")
        prompt = template.format(task_statement=inst.task_statement, material=history, budget=budget)
    version = writer._writer_version(config.load("tasks")["writer"])
    h2 = writer._format_writer_prompt(prompt, budget, DEFAULT.budget_unit, version)
    require(h2.endswith(f"\nLength target: <= {budget} words [c3_v4]."), "Writer suffix changed")
    return h1, h2


@lru_cache(maxsize=3)
def manifest(task):
    return json.loads((config.RESULTS / "E4" / f"protocol_{task}.json").read_bytes())


def verify_protocol(name, all_instances):
    p = manifest(name)
    require(p["instance_hash"] == protocol.digest([asdict(x) for x in all_instances]),
            "E4 instance mismatch " + name)
    require(p["experiment"]["conditions"] == [asdict(DEFAULT)]
            and p["component_versions"] == protocol.component_versions(name)
            and p["decoding"] == config.load("tasks")["decoding"]
            and p["writer"] == config.load("tasks")["writer"]
            and p["task_config"]["budgets"] == config.task_cfg(name)["budgets"],
            "E4 protocol changed " + name)
    for f in ("reader_lme_default.txt", "reader_notes_default.txt", "agent_musique.txt",
              "agent_alfworld.txt", "writer_default_agent.txt", "writer_default_memory.txt"):
        require(p["prompts"][f] == file_sha(config.PROMPTS / f), "Prompt mismatch " + f)
    for mid in MODELS:
        model, frozen = config.models()[mid], p["models"][mid]
        require(all(model.get(k) == frozen.get(k) for k in ("hf_id","revision","chat_kwargs")),
                "E4 model mismatch " + mid)


@lru_cache(maxsize=1)
def jobs():
    all_items, omit, prefixes_by_item = {}, set(), {}
    for name in INPUTS:
        insts = [Instance.from_dict(x) for x in inputs(name)]
        verify_protocol(name, insts)
        task = tasks.get(name)
        for inst in insts:
            k = (name, inst.instance_id)
            if name == "longmemeval" and inst.meta["abstention"]:
                continue
            all_items[k] = (task, inst)
            text = r_prompt(task, inst, MARKER)
            require(text.count(MARKER) == 1, "Reader slot collision")
            before, after = text.split(MARKER)
            if name == "longmemeval":
                chunks = task.chunks(inst)
                require(len(chunks) in (1, 2), "Unexpected chunk count")
                if len(chunks) == 2:
                    omit.add(k)
                    prefixes_by_item[k] = (before, after, None, None)
                    continue
                history = chunks[0]
            else:
                history = task.material(inst)
            h1, h2 = prefixes(task, inst, history)
            prefixes_by_item[k] = (before, after, h1, h2)
    require((len(all_items), len(omit), len(all_items.keys()-omit)) == (982, 8, 974), "Unexpected items")
    notes = {}
    for r in rows(checked_source("E4/summaries.jsonl")):
        k = (r["task"], r["instance_id"])
        if r["budget"] != "medium" or k not in all_items:
            continue
        w = r["writer"]
        require(r["exp"] == "E4" and r["sample"] == 0 and r["condition"] == DEFAULT.summary_condition
                and w in MODELS and (k,w) not in notes and r["text"] and r["text"].strip() == r["text"]
                and r["budget_words"] == config.budget_words(r["task"], "medium"),
                "Unexpected handoff record")
        notes[k,w] = r["text"]
    require(len(notes) == 5892, "Incomplete notes")
    # A fixed random order gives the first 500 timing rows and H2 controls all three tasks.
    order = sorted(all_items)
    random.Random(SEED).shuffle(order)
    result = {c: [] for c in COUNTS}
    for k in order:
        task, inst = all_items[k]
        before, after, h1, h2 = prefixes_by_item[k]
        for w in MODELS:
            text = notes[k,w]
            r = Job(*k, w, "R", before, text, after)
            require(r.prompt() == r_prompt(task, inst, text), "Reader slot mismatch")
            result["R"].append(r)
            if k not in omit:
                result["H1"].append(Job(*k, w, "H1", h1, text, ""))
                result["H2"].append(Job(*k, w, "H2", h2, text, ""))
    for c, data in result.items():
        require(len(data) == len({j.key() for j in data}) == COUNTS[c], "Duplicate jobs " + c)
    require(Counter(j.writer for j in result["H2"][:CONTROL]) == dict.fromkeys(MODELS,200),
            "H2 schedule error")
    return result


def comparison_sample(schedule):
    """50 R and 50 H2 calls. Model identities stay outside messages."""
    rng = random.Random(SEED)
    sample = {}
    for ctx in ("R", "H2"):
        chosen = rng.sample(schedule[ctx],50)
        sample[ctx] = [(j, MODELS[i % len(MODELS)] if ctx=="R" else j.writer)
                       for i,j in enumerate(chosen)]
    return sample


def inventory(schedule):
    keys = {c:{(j.task,j.instance_id) for j in data} for c,data in schedule.items()}
    require(keys["H1"] == keys["H2"], "H1/H2 differing exclusions")
    checks = comparison_sample(schedule)
    def digest_job(j):
        return dict(task=j.task, instance_id=j.instance_id, writer=j.writer,
                    note_sha256=sha(j.note), prompt_sha256=sha(j.prompt()))
    return dict(seed=SEED, counts={c:len(data) for c,data in schedule.items()},
                items={c:len(k) for c,k in keys.items()}, two_chunks=sorted(i for t,i in keys["R"]-keys["H1"]),
                control_items=[dict(task=j.task, instance_id=j.instance_id)
                               for j in schedule["H2"][:CONTROL:len(MODELS)]],
                schedule_digest={c:sha("".join(sha(json.dumps(digest_job(j),sort_keys=True)) for j in data))
                                 for c,data in schedule.items()},
                checks={c:[dict(**digest_job(j), model=mid) for j,mid in sample]
                        for c,sample in checks.items()})


if __name__ == "__main__":
    obj = inventory(jobs())
    path = REPORTS / "A2_schedule.json"
    if path.exists():
        require(obj == json.loads(path.read_bytes()), "Frozen A2 schedule mismatch")
    else:
        dump(path,obj)
    print(obj["counts"], obj["items"], "two-chunk items",len(obj["two_chunks"]))
    print("Control by task",dict(Counter(x["task"] for x in obj["control_items"])))
