"""Config loading and canonical paths. Code, data and frozen archives have separate roots."""
from __future__ import annotations

import os
import re
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA_ROOT = Path(os.environ.get("IDIOLECTS_DATA_ROOT", ROOT.parents[1] / "data")).absolute()
DATA = Path(os.environ.get("IDIOLECTS_DATA", DATA_ROOT))
RESULTS = Path(os.environ.get("IDIOLECTS_RESULTS", DATA_ROOT / "results"))
ARCHIVES = Path(os.environ.get("IDIOLECTS_ARCHIVES", DATA_ROOT / "archives"))
PROMPTS = Path(__file__).resolve().parent / "prompts"


def _expand_env(obj):
    if isinstance(obj, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    return obj


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    with open(CONFIGS / f"{name}.yaml") as f:
        return _expand_env(yaml.safe_load(f))


def models() -> dict:
    models = {k: dict(v) for k, v in load("models")["models"].items()}
    # Operational paths/endpoints are separate from the frozen scientific roster.
    override = os.environ.get("IDIOLECTS_MODEL_RUNTIME")
    if override:
        for mid, values in json.loads(Path(override).read_text()).items():
            if not set(values) <= {"local_path", "base_url", "api_key_env", "model", "port", "execution_id"}:
                raise ValueError("Runtime overrides may only set deployment paths/endpoints")
            models[mid].update(values)
    return models


def tokenizer_source(mid: str) -> tuple[str, str | None]:
    m = models()[mid]
    # Prefer an explicit deployment, then the matching offline tokenizer snapshot.
    if m.get("local_path"):
        return m["local_path"], None
    local = DATA / "tokenizers" / mid
    marker = local / "VERIFIED.json"
    if marker.is_file():
        pinned = json.loads(marker.read_bytes())
        if pinned["hf_id"] != m["hf_id"] or pinned["revision"] != m.get("revision"):
            raise ValueError("Tokenizer revision mismatch: " + mid)
        if not all((local / name).is_file() for name in pinned["files"]):
            raise FileNotFoundError("Incomplete tokenizer snapshot: " + mid)
        return str(local), None
    return m["hf_id"], m.get("revision")


def model_group(name_or_list) -> list[str]:
    """'matrix' / 'pilot' -> list of model ids; a list passes through."""
    if isinstance(name_or_list, list):
        return name_or_list
    return list(load("models")[name_or_list])


def family(mid: str) -> str:
    return models()[mid]["family"]


def size(mid: str) -> str | None:
    return models()[mid].get("size")


def task_cfg(task: str) -> dict:
    return load("tasks")["tasks"][task]


def data_path(value: str) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return DATA.joinpath(*p.parts[1:]) if p.parts[0] == "data" else ROOT / p


def budget_words(task: str, level: str) -> int:
    return int(task_cfg(task)["budgets"][level])


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text()


TASKS = ["alfworld", "musique", "longmemeval"]
TASK_LABEL = {"alfworld": "T1 ALF", "musique": "T2 MSQ", "longmemeval": "T3 LME"}


@dataclass(frozen=True)
class Paths:
    exp: str

    @property
    def dir(self) -> Path:
        d = RESULTS / self.exp
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def summaries(self) -> Path:
        return self.dir / "summaries.jsonl"

    @property
    def runs(self) -> Path:
        return self.dir / "runs.jsonl"

    @property
    def scores(self) -> Path:
        return self.dir / "scores.jsonl"


def instances_path(task: str, split: str) -> Path:
    p = DATA / "instances" / task
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{split}.jsonl"


def cells_path(table_id: str) -> Path:
    p = RESULTS / "cells"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{table_id}.csv"
