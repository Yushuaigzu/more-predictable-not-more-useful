"""Held-out judge J: T3 correctness, key-fact recall (KFR), unsupported claims (HALL),
failure-cause labels (ERR). J never appears in the writer/reader matrix."""
from __future__ import annotations

import re
import json
from functools import lru_cache

from . import config
from .llm import LLM

JUDGE = "J"
_MAXTOK = 8192  # Includes the reasoning budget as well as the final label.


def lme_fingerprint() -> dict:
    """Version a label separately from the response so changing J can re-score it."""
    import hashlib
    m = config.models()[JUDGE]
    return dict(model=m["hf_id"], revision=m["revision"], execution_id=m.get("execution_id"),
                extra_body=m.get("extra_body", {}), max_tokens=_MAXTOK,
                rubric_sha256=hashlib.sha256((config.PROMPTS / "longmemeval_judge.json").read_bytes()).hexdigest())


def _yes(text: str) -> bool:
    t = (text or "").strip().lower()
    match = re.match(r"^(yes|no)\b", t)
    if not match:
        raise ValueError(f"Judge returned no yes/no label: {t[:120]!r}")
    return match.group(1) == "yes"


@lru_cache(maxsize=1)
def lme_templates() -> dict:
    return json.loads((config.PROMPTS / "longmemeval_judge.json").read_text())["templates"]


def lme_correct(llm: LLM, question: str, answer: str, response: str, qtype: str, abstention: bool) -> bool:
    tmpl = lme_templates()["abstention" if abstention else qtype]
    p = tmpl.format(question=question, answer=answer, response=response)
    return _yes(llm.chat(JUDGE, [{"role": "user", "content": p}], max_tokens=_MAXTOK))


def fact_in_text(llm: LLM, fact: str, text: str) -> bool:
    p = config.prompt("judge_fact").format(fact=fact, text=text)
    return _yes(llm.chat(JUDGE, [{"role": "user", "content": p}], max_tokens=_MAXTOK))


def claims(llm: LLM, text: str) -> list[str]:
    p = config.prompt("judge_claims").format(text=text)
    out = llm.chat(JUDGE, [{"role": "user", "content": p}], max_tokens=_MAXTOK)
    parsed = []
    for raw in out.splitlines():
        line = raw.strip()
        if line.startswith("- "):
            claim = line[2:].strip()
            if claim:
                parsed.append(claim)
    return parsed


def supported(llm: LLM, claim: str, source: str) -> bool:
    p = config.prompt("judge_support").format(claim=claim, source=source)
    return _yes(llm.chat(JUDGE, [{"role": "user", "content": p}], max_tokens=_MAXTOK))


ERR_LABELS = ["missing-in-summary", "misread-summary", "wrong-in-summary", "reader-planning", "other"]


def error_label(llm: LLM, task_statement: str, key_facts: list[str], summary: str, transcript: str) -> str:
    p = config.prompt("judge_error").format(task_statement=task_statement, key_facts="\n".join(f"- {f}" for f in key_facts),
                                            summary=summary, transcript=transcript)
    out = llm.chat(JUDGE, [{"role": "user", "content": p}], max_tokens=_MAXTOK).strip().lower()
    for lab in ERR_LABELS:
        if lab in out:
            return lab
    return "other"
