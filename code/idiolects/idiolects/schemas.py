"""JSONL record types with locked appends and key-based resumption via `io.done_keys`."""
from __future__ import annotations

import json
import os
import fcntl
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class Step:
    thought: str
    action: str
    observation: str


@dataclass
class Probe:
    qid: str
    question: str
    gold: list[str]            # acceptable answers; for set questions, the gold set
    kind: str = "span"         # span | set | yesno


@dataclass
class Instance:
    """One handoff point: a task, a prefix the writer sees, gold state at the cut."""
    task: str
    instance_id: str
    split: str
    task_statement: str        # what every reader is told the task is
    prefix: list[Step]         # T1/T2: agent steps; T3: empty (see `history`)
    history: list[dict] | None = None      # T3: [{"date":..., "session_id":..., "turns":[{role, content}]}]
    key_facts: list[str] = field(default_factory=list)
    probes: list[Probe] = field(default_factory=list)
    gold_answer: list[str] | None = None   # T2: answer + aliases; T3: answer
    meta: dict[str, Any] = field(default_factory=dict)  # cut position, hops, question type, gamefile ...

    @staticmethod
    def from_dict(d: dict) -> "Instance":
        d = dict(d)
        d["prefix"] = [Step(**s) for s in d.get("prefix", [])]
        d["probes"] = [Probe(**p) for p in d.get("probes", [])]
        return Instance(**d)


@dataclass
class Summary:
    exp: str
    condition: str
    task: str
    instance_id: str
    writer: str
    budget: str                # tight | medium | loose
    budget_words: int
    text: str
    raw_text: str              # before transform / truncation
    n_words: int
    first_try_ok: bool
    truncated: bool
    transform: str | None = None
    sample: int = 0

    @property
    def key(self) -> tuple:
        return (self.condition, self.task, self.instance_id, self.writer, self.budget, self.sample)


@dataclass
class Run:
    """One reader run (task continuation, answer, or probe set)."""
    exp: str
    condition: str
    task: str
    instance_id: str
    writer: str | None         # None for bounds (none/full)
    reader: str
    budget: str | None
    sample: int = 0
    success: float | None = None     # 0/1
    f1: float | None = None
    steps: int | None = None
    repeated_work: float | None = None
    answer: str | None = None
    probe_correct: list[int] | None = None
    transcript: list[dict] | None = None
    error: str | None = None         # infra error (parse failure etc.)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return (self.condition, self.task, self.instance_id, self.writer, self.reader, self.budget, self.sample)


class io:
    @staticmethod
    def append(path: Path, rec) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(rec) if hasattr(rec, "__dataclass_fields__") else rec
        # Readers may append while the judge prepares an atomic replacement.
        # A separate lock keeps its identity when the JSONL inode changes.
        with open(str(path) + ".update.lock", "a") as guard:
            fcntl.flock(guard, fcntl.LOCK_SH)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                # Submit the entire line in one write, including its newline.
                data = memoryview((json.dumps(d, ensure_ascii=False) + "\n").encode("utf-8"))
                while data:
                    written = os.write(fd, data)
                    if written == 0:
                        raise OSError(f"No bytes written while appending to {path}")
                    data = data[written:]
            finally:
                os.close(fd)

    @staticmethod
    def read(path: Path) -> Iterator[dict]:
        if not Path(path).exists():
            return
        with open(path) as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    @staticmethod
    def write_all(path: Path, recs: Iterable) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(path) + ".update.lock", "a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            io._replace(path, recs)

    @staticmethod
    def update_all(path: Path, change) -> None:
        with open(str(path) + ".update.lock", "a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            io._replace(path, (change(row) for row in io.read(path)))

    @staticmethod
    def _replace(path: Path, recs: Iterable) -> None:
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as f:
                for r in recs:
                    d = asdict(r) if hasattr(r, "__dataclass_fields__") else r
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @staticmethod
    def done_keys(path: Path, fields: tuple[str, ...]) -> set[tuple]:
        return {tuple(d.get(k) for k in fields) for d in io.read(path)}


SUMMARY_KEY = ("condition", "task", "instance_id", "writer", "budget", "sample")
RUN_KEY = ("condition", "task", "instance_id", "writer", "reader", "budget", "sample")


def load_instances(path: Path) -> list[Instance]:
    return [Instance.from_dict(d) for d in io.read(path)]
