"""Score full user prompts, returning only tokens wholly inside each graph note."""
from __future__ import annotations

import base64
import errno
import fcntl
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dialects_v2 import design, routing
from idiolects import config, tokenization

CODE = Path(__file__).resolve().parents[1]      # code/idiolects
ROOT = Path(__file__).resolve().parents[3]      # repository root
PLAN = ROOT / "docs" / "PLAN_v1_frozen.md"
PLAN_HASH = "3c422811931ef4edbf7579579842b11872a46014952ed93602b2797b5881f1d0"
WRAP = "NOTES FROM EARLIER WORK ON THIS TASK:\n"
MODELS = design.MODELS
WORKERS = dict(zip(MODELS, (8, 8, 1, 4, 1, 2), strict=True))
ARMS = ("explicit", "b50", "b30", "b20", "b10", "b5")
PER_CONTEXT = 8640


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_plan():
    require(hashlib.sha256(PLAN.read_bytes()).hexdigest() == PLAN_HASH,
            "Frozen plan mismatch")


@dataclass(frozen=True)
class Job:
    case: dict
    writer: str
    arm: str
    note: str
    context: str

    def fields(self, reader):
        return dict(uid=self.case["uid"], writer=self.writer, arm=self.arm, context=self.context,
                    reader=reader, note_sha256=hashlib.sha256(self.note.encode()).hexdigest())

    def parts(self, question=0):
        if self.context == "N":
            require(question == 0, "N has no question")
            return WRAP, self.note, ""
        require(self.context == "R", "Unknown context")
        source = routing.inventory(self.case)[0][question]
        prompt = routing.prompt(self.case, "explicit", self.note, "02", source)
        before, sep, rest = prompt.partition("\nNotes:\n")
        require(sep and rest.startswith(self.note + "\n"), "Graph prompt format changed")
        return before + sep, self.note, rest[len(self.note):]


def jobs(results: Path):
    check_plan()
    area = results / "dialects_v2/test-d"
    cases = json.loads((area / "cases.json").read_bytes())
    require(len(cases) == len({c["uid"] for c in cases}) == 240, "Missing or duplicate cases")
    by_writer = {}
    for mid in MODELS:
        data = json.loads((area / f"write_{mid}.json").read_bytes())
        require(data["model"] == mid and data["revision"] == config.models()[mid]["revision"],
                f"Wrong writer revision {mid}")
        require(len(data["rows"]) == len(cases), f"Wrong row count {mid}")
        by_writer[mid] = data["rows"]
    out = []
    for i, case in enumerate(cases):
        facts = [pair for layer in case["stages"][0] for pair in layer]
        require(len(facts) == 12, "Wrong number of edges")
        for writer, rows in by_writer.items():
            row = rows[i]
            require(case["uid"] == row["uid"], "Case order mismatch")
            note = design.render(case, row["style"]["code"])
            design.verify_note(note, facts)
            require(len(note.split()) == 60, "Wrong controlled note length")
            for arm in ARMS:
                text = note if arm == "explicit" else row["notes"][arm]["note"]
                require(isinstance(text, str) and text and text.strip() == text, "Invalid note")
                for ctx in ("N", "R"):
                    out.append(Job(case, writer, arm, text, ctx))
    require(len(out) == 2 * PER_CONTEXT, "Incomplete A1 schedule")
    return out


def checked_snapshot(reader):
    source, revision = config.tokenizer_source(reader)
    path = Path(source)
    require(path == config.DATA / "tokenizers" / reader and revision is None
            and (path / "VERIFIED.json").is_file(), "Expected a verified local tokenizer")
    return path


@lru_cache(maxsize=1)
def tekken_bytes():
    # V3 Tekken uses a contiguous special-token prefix. Cross-check every byte
    # of the encoded user content before trusting these offsets.
    doc = json.loads((checked_snapshot("M3") / "tekken.json").read_bytes())
    cfg = doc["config"]
    require(cfg["version"] == "v3", "Unexpected Tekken version")
    shift = cfg["default_num_special_tokens"]
    return {v["rank"] + shift: base64.b64decode(v["token_bytes"], validate=True)
            for v in doc["vocab"] if v["rank"] + shift < cfg["default_vocab_size"]}


def inside(offsets, start, end):
    result = [i for i, (a, b) in enumerate(offsets) if start <= a < b <= end]
    require(result, "No whole tokens inside note")
    return result


def locate_native(ids, body, before, note, after):
    positions = [i for i in range(len(ids) - len(body) + 1) if ids[i:i+len(body)] == body]
    require(len(positions) == 1, "Ambiguous native user turn")
    pieces = tekken_bytes()
    raw = bytearray()
    offsets = []
    for tok in body:
        start = len(raw)
        raw.extend(pieces[tok])
        offsets.append((start, len(raw)))
    require(raw == (before + note + after).encode(), "Tekken byte alignment failed")
    start = len(before.encode())
    return [positions[0] + i for i in inside(offsets, start, start + len(note.encode()))]


def encode(tok, reader, parts):
    before, note, after = parts
    content = before + note + after
    messages = [{"role": "user", "content": content}]
    if reader == "M3":
        require(isinstance(tok, tokenization.NativeMistral), "M3 requires native Tekken")
        body = tok.encode(content, add_special_tokens=False)
        ids = tok.apply_chat_template(messages)
        indices = locate_native(ids, body, before, note, after)
    else:
        kwargs = config.models()[reader].get("chat_kwargs") or {}
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **kwargs)
        require(rendered.count(content) == 1, "Cannot locate user turn")
        start = rendered.index(content) + len(before)
        enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        require(len(ids) == len(offsets), "Invalid offsets")
        indices = inside(offsets, start, start + len(note))
    require(indices[0] > 0 and len(ids) < 32768, "Unscorable prompt")
    return ids, indices


def validate(row, fields, expected):
    require(row.keys() == fields.keys() | {"token_ids", "logprobs"} and
            all(row[k] == v for k, v in fields.items()), "Unexpected row identity, hash or order")
    require(row["token_ids"] == expected and all(type(t) is int and t >= 0 for t in expected),
            "Wrong note token IDs")
    scores = row["logprobs"]
    require(isinstance(scores, list) and len(scores) == len(expected) > 0 and
            all(type(v) in (int, float) and math.isfinite(v) for v in scores),
            "Invalid note log-probabilities")


def score(client, tok, reader, job, question=0):
    ids, indices = encode(tok, reader, job.parts(question))
    lp = client.prompt_logprobs(reader, ids)
    require(len(lp) == len(ids), "Expected one entry per prompt token")
    fields = job.fields(reader)
    selected = [ids[i] for i in indices]
    row = dict(fields, token_ids=selected, logprobs=[lp[i] for i in indices])
    validate(row, fields, selected)
    return row


def resume(stream, work, tok, reader, *, verify_row=None):
    # A row commits only with its newline. Never discard a committed corrupt row.
    stream.seek(0)
    count = 0
    while True:
        pos = stream.tell()
        line = stream.readline()
        if not line:
            break
        require(count < len(work), "Unexpected extra row")
        if not line.endswith(b"\n"):
            stream.truncate(pos)
            os.fsync(stream.fileno())
            break
        job = work[count]
        if verify_row is None:
            ids, indices = encode(tok, reader, job.parts())
            validate(json.loads(line), job.fields(reader), [ids[i] for i in indices])
        else:
            verify_row(json.loads(line), job, tok, reader)
        count += 1
    stream.seek(0, os.SEEK_END)
    return count


def run(client, tok, reader, work, path):
    """One locked ordered file. At most one small batch is in flight on interrupt."""
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = resume(stream, work, tok, reader)
        n = WORKERS[reader]
        with ThreadPoolExecutor(max_workers=n) as pool:
            for i in range(done, len(work), 4 * n):
                batch = work[i:i+4*n]
                rows = pool.map(lambda job: score(client, tok, reader, job), batch)
                for job in batch:
                    try:
                        row = next(rows)
                    except Exception as err:
                        raise RuntimeError(f"Failed {job.fields(reader)}") from err
                    stream.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode())
                    stream.flush()
                os.fsync(stream.fileno())
        return len(work) - done


class NoCache:
    """Prompt scores must reach vLLM. Never touch the original E12 cache."""
    def get(self, key):
        return None

    def put(self, key, value):
        pass


def live(reader):
    from idiolects.llm import LLM
    require(not os.environ.get("IDIOLECTS_MODEL_RUNTIME") and config.load("models")["host"] == "localhost",
            "Only the local project deployment is allowed")
    checked_snapshot(reader)
    tok = tokenization.tokenizer(reader)
    client = LLM(cache=NoCache())
    api = client._client(reader)
    require([m.id for m in api.models.list().data] == [config.models()[reader]["hf_id"]],
            "Unexpected model on selected local deployment")
    return client, tok


def run_resumable(operation, *args):
    """Reopen the ordered output after transient filesystem errors on full runs."""
    for attempt in range(3):
        try:
            return operation(*args)
        except OSError as exc:
            if exc.errno != errno.EIO or attempt == 2:
                raise
            # The original operation reacquires its exclusive file lock and
            # revalidates every complete row before it issues another request.
            delay = 5 * (attempt + 1)
            print(f"Filesystem EIO. Reopen and validate after {delay}s.", flush=True)
            time.sleep(delay)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", required=True, choices=MODELS)
    args = parser.parse_args()
    work = jobs(config.RESULTS)
    client, tok = live(args.reader)
    output = ROOT / "data" / "scores"
    output.mkdir(exist_ok=True)
    path = output / f"A1_scores_{args.reader}.jsonl"
    added = run_resumable(run, client, tok, args.reader, work, path)
    print(f"{args.reader}: added {added}, complete {len(work)}")


if __name__ == "__main__":
    main()
