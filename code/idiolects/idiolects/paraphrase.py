"""Paraphrase (style-removal) transform for E10/E14 with C3-consistent budget enforcement.

Applies the same length-budget policy as writers (plan Section 2 + C3):
accept <= budget * over_budget_tolerance (1.10); if over, retry up to
max_retries_over_budget (2) times with explicit length feedback in a bounded
3-message conversation; only if still over, hard-truncate and return
`truncated=True` so paraphrases are never silently clipped without flagging.
"""
from __future__ import annotations

from functools import lru_cache

from . import config
from .llm import LLM
from .textutil import count_words, truncate_words

PARAPHRASE_VERSION = "c3_para_v1"


@lru_cache(maxsize=None)
def _tokenizer(mid: str):
    from .tokenization import tokenizer
    return tokenizer(mid)


def _length(text: str, unit: str, mid: str) -> int:
    if unit == "words":
        return count_words(text)
    return len(_tokenizer(mid).encode(text, add_special_tokens=False))


def _cut_to(text: str, n: int, unit: str, mid: str) -> str:
    if unit == "words":
        return truncate_words(text, n)
    tok = _tokenizer(mid)
    return tok.decode(tok.encode(text, add_special_tokens=False)[:n])


def _retry_feedback(n: int, budget: int, unit: str, attempt: int) -> str:
    over = n - budget
    return (
        f"Attempt {attempt}: Your paraphrase is {n} {unit} ({over} {unit} over the {budget} {unit} limit). "
        f"Rewrite it in plain, neutral English in at most {budget} {unit}, keeping every fact, name, number, "
        f"and date intact. Output only the rewritten notes."
    )


def paraphrase(
    llm: LLM,
    model: str,
    text: str,
    budget: int,
    *,
    unit: str = "words",
    temperature: float = 0.0,
    sample: int = 0,
) -> tuple[str, str, bool, bool]:
    """Paraphrase `text` under C3 budget enforcement.

    Returns (final_text, raw_first_text, first_try_ok, truncated).
    """
    wcfg = config.load("tasks")["writer"]
    tolerance = float(wcfg["over_budget_tolerance"])
    max_retries = int(wcfg["max_retries_over_budget"])
    max_tokens = max(256, int(wcfg["max_tokens_factor"] * budget))
    base_prompt = config.prompt("paraphrase").format(
        text=text, n_words=count_words(text), budget=budget
    ).rstrip()
    if unit != "words":
        base_prompt = base_prompt.replace(f"{budget} words", f"{budget} {unit}").replace(
            f"never more than {budget}", f"never more than {budget} {unit}"
        )
    prompt = f"{base_prompt}\nLength target: <= {budget} {unit} [{PARAPHRASE_VERSION}]."
    base_msg = {"role": "user", "content": prompt}
    out = llm.chat(model, [base_msg], max_tokens=max_tokens, temperature=temperature, sample=sample).strip()
    raw = out
    limit = budget * tolerance + 1e-9
    first_ok = _length(out, unit, model) <= limit
    tries = 0
    while _length(out, unit, model) > limit and tries < max_retries:
        n = _length(out, unit, model)
        tries += 1
        retry_msgs = [
            base_msg,
            {"role": "assistant", "content": out},
            {"role": "user", "content": _retry_feedback(n, budget, unit, tries + 1)},
        ]
        out = llm.chat(model, retry_msgs, max_tokens=max_tokens, temperature=temperature, sample=sample).strip()
    truncated = _length(out, unit, model) > limit
    if truncated:
        out = _cut_to(out, budget, unit, model)
    return out, raw, first_ok, truncated
