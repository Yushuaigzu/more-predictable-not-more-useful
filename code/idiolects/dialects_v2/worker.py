"""Versioned two-stage calls on the ACL02 idle GPU pool. One file per worker."""
import argparse
import hashlib
import fcntl
import json
import os
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from idiolects import config
from . import design as d

OUT = config.RESULTS / "dialects_v2"


def save(path, data, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    try:
        if exclusive:
            try:
                os.link(tmp, path)
            except FileExistsError:
                if load(path) != data:
                    raise ValueError(f"Conflicting immutable record {path}")
            except PermissionError:
                # Windows-mounted worktrees can deny hard links. Serialize local publication.
                with path.with_suffix(".lock").open("a") as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    if path.exists():
                        if load(path) != data:
                            raise ValueError(f"Conflicting immutable record {path}")
                    else:
                        os.replace(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def protocol(split, cases):
    paths = [d.PLAN, Path(d.__file__), Path(__file__), d.ROOT / "configs/models.yaml",
             d.ROOT / "idiolects/llm.py"]
    spec = dict(design=d.audit(cases), seed=d.SEEDS[split], split=split,
                inputs={p.name: file_hash(p) for p in paths}, models=list(d.MODELS),
                conditions=list(d.COND), baselines=list(d.BASE), temperature=0)
    return dict(spec, protocol=d.digest(spec))


def choose(case, call):
    prompt = d.style_prompt(case)
    raw = [call(prompt, 20)]
    if d.style_code(case, raw[-1]) is None:
        raw.append(call(prompt+"\nYour entire response must contain exactly four capital letters, no spaces.", 20))
    code = d.style_code(case, raw[-1])
    return dict(code=code, raw=raw, prompt=prompt)


def summarize(case, call, turn, budget, previous=None):
    prompt = d.note_prompt(case, turn, budget, previous)
    raw = [call(prompt, 256)]
    if len(raw[0].split()) > budget:
        raw.append(call(prompt+f"\nThe first attempt exceeded {budget} words. Shorten it to {budget} words at most.", 256))
    tokens = raw[-1].split()
    cut = len(tokens) > budget
    note = " ".join(tokens[:budget]) if cut else raw[-1]
    if not note.strip():
        raise ValueError("Empty note")
    return dict(prompt=prompt, raw=raw, budget=budget, note=note, truncated=cut,
                words=len(note.split()), chars=len(note), turn=turn)


def write_case(case, call):
    chosen = choose(case, call)
    notes = {f"b{b}": summarize(case, call, 1, b) for b in d.BUDGETS}
    previous = notes["b50"]["note"]
    for turn in range(2, 6):
        entry = summarize(case, call, turn, 50, previous)
        notes[f"turn{turn}"] = entry
        previous = entry["note"]
    notes["fresh5"] = summarize(case, call, 5, 50)
    return dict(uid=case["uid"], style=chosen, notes=notes)


def check_writer(cases, rows):
    if len(cases) != len(rows):
        raise ValueError("Incomplete writer")
    for c, row in zip(cases, rows):
        code = row["style"]["code"]
        if (row["uid"] != c["uid"] or code is None or
                code != d.style_code(c, row["style"]["raw"][-1])):
            raise ValueError(f"Unresolved style choice or ordering error {c['uid']}")
        for implicit in (False, True):
            path = d.trace(c["stages"][0], c["start"])
            facts = [(x, y) for j, layer in enumerate(c["stages"][0]) for x, y in layer
                     if not (implicit and j == 1 and x == path[1])]
            d.verify_note(d.render(c, code, implicit), facts)
        names = [f"b{b}" for b in d.BUDGETS] + [f"turn{t}" for t in range(2, 6)] + ["fresh5"]
        for k in names:
            note = row["notes"][k]
            b = int(k[1:]) if k.startswith("b") else 50
            if not 0 < len(note["note"].split()) <= b or note["budget"] != b:
                raise ValueError(f"Invalid budget {k}")


def read_jobs(cases, writers):
    for i, case in enumerate(cases):
        uid = case["uid"]
        for k in d.BASE:
            note = "(none)" if k == "none" else d.table(case["stages"][0])
            yield uid, k, "-", d.reader(case, k, note)
        for w in d.MODELS:
            record = writers[w][i]
            for k in d.COND:
                if k in ("explicit", "implicit", "own_label", "other_label"):
                    note = d.render(case, record["style"]["code"], k == "implicit")
                else:
                    note = record["notes"][k]["note"]
                yield uid, k, w, d.reader(case, k, note)


def read_one(job, call):
    uid, arm, writer, prompt = job
    text = call(prompt, 8)
    return dict(uid=uid, condition=arm, writer=writer, prompt_sha256=d.digest(prompt),
                raw=text, answer=d.parse(text))


def verify_rows(rows, jobs):
    if len(rows) != len(jobs):
        raise ValueError("Reader missing rows")
    for record, job in zip(rows, jobs):
        observed = tuple(record[k] for k in ("uid", "condition", "writer", "prompt_sha256"))
        if observed != (*job[:3], d.digest(job[3])) or d.parse(record["raw"]) != record["answer"]:
            raise ValueError(f"Reader input mismatch {job[:3]}")


def verified(folder, stage, mid, proto):
    name = f"{stage}_{mid}"
    path = folder / f"{name}.json"
    marker = load(folder / f"{name}.done.json")
    if (marker["protocol"] != proto or not marker["complete"] or marker["sha256"] != file_hash(path)):
        raise ValueError("Unverified shard " + name)
    obj = load(path)
    if (obj["model"], obj["stage"], obj["protocol"]) != (mid, stage, proto):
        raise ValueError("Incompatible model or stage")
    return obj["rows"]


def get_writers(folder, cases, proto):
    result = {w: verified(folder, "write", w, proto) for w in d.MODELS}
    for rows in result.values():
        check_writer(cases, rows)
    return result


def run(folder, mid, stage, expected):
    from idiolects.llm import LLM
    meta, cases = load(folder / "protocol.json"), load(folder / "cases.json")
    if meta != protocol(folder.name, cases) or meta["protocol"] != expected:
        raise ValueError("Frozen protocol changed")
    roster = config.models()[mid]
    if not roster.get("base_url", "").startswith("http://127.0.0.1:"):
        raise ValueError("Requires an existing local ACL02 worker endpoint")
    if not os.environ.get("IDIOLECTS_CACHE"):
        raise ValueError("Missing job cache")
    api = LLM()
    api._client(mid)
    def call(prompt, limit, sample=0):
        return api.chat(mid, [{"role": "user", "content": prompt}], max_tokens=limit, sample=sample)
    nthreads = roster.get("max_num_seqs", 8)
    name = f"{stage}_{mid}"
    common = dict(model=mid, revision=roster["revision"], execution_id=roster.get("execution_id"),
                  host=socket.gethostname(), workers=nthreads, stage=stage, protocol=expected,
                  job=os.environ.get("DIALECT_JOB"))
    with ThreadPoolExecutor(max_workers=nthreads) as pool:
        if stage == "write":
            # Distinct sample keys at temperature zero prevent cross-pass cache hits.
            checks = []
            for i in range(101, 151):
                values = [i+3, i-1, i+7]
                values.insert(i % 4, i+1)
                opts = " ".join(f"{l}) {v}" for l, v in zip("ABCD", values))
                checks.append(f"Which number comes just after {i}? {opts} Reply with the option letter only.")
            a, b = [list(pool.map(lambda p: call(p, 8, s), checks)) for s in (101, 102)]
            matches = sum(x == y for x, y in zip(a, b))
            save(folder / f"check_{mid}.json", dict(common, prompts=checks, a=a, b=b, matches=matches))
            if matches < 49:
                raise ValueError("Repeat check below 98%")
            jobs = cases
            fn = lambda c: write_case(c, call)
        else:
            writers = get_writers(folder, cases, expected)
            jobs = list(read_jobs(cases, writers))
            fn = lambda j: read_one(j, call)
        rows = []
        for row in pool.map(fn, jobs):
            rows.append(row)
            if len(rows) % (4 if stage == "write" else 100) == 0 or len(rows) == len(jobs):
                save(folder / f"{name}.progress.json", dict(common, n=len(rows), expected=len(jobs)))
                print(name, len(rows), "/", len(jobs), flush=True)
    path = folder / f"{name}.json"
    save(path, dict(common, rows=rows))
    if stage == "write":
        check_writer(cases, rows)
    else:
        verify_rows(rows, jobs)
    save(folder / f"{name}.done.json", dict(complete=True, protocol=expected, sha256=file_hash(path), n=len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("pilot", "test"))
    parser.add_argument("stage", choices=("write", "read"))
    parser.add_argument("model", choices=d.MODELS)
    parser.add_argument("protocol")
    args = parser.parse_args()
    run(OUT / args.split, args.model, args.stage, args.protocol)
