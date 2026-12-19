"""Writers: summarize a prefix (T1, T2) or maintain memory notes (T3) under a length budget.

Budget rule (plan Section 2, updated by C3): accept outputs <= budget * over_budget_tolerance
(1.10); if over, ask up to max_retries_over_budget (2) times for a shorter version with explicit
length feedback; only if still over, hard-truncate and flag `truncated=True`.
`first_try_ok` and `truncated` feed T02/T05.
"""
from __future__ import annotations

from functools import lru_cache

from . import config
from .conditions import Condition
from .llm import LLM
from .schemas import Instance, Summary
from .textutil import count_words, truncate_words

WRITER_VERSION = "c3_v4"


@lru_cache(maxsize=None)
def _tokenizer(mid: str):
    from .tokenization import tokenizer
    return tokenizer(mid)


def length(text: str, unit: str, mid: str) -> int:
    if unit == "words":
        return count_words(text)
    return len(_tokenizer(mid).encode(text, add_special_tokens=False))


def cut_to(text: str, n: int, unit: str, mid: str) -> str:
    if unit == "words":
        return truncate_words(text, n)
    tok = _tokenizer(mid)
    return tok.decode(tok.encode(text, add_special_tokens=False)[:n])


def _writer_version(wcfg: dict) -> str:
    cfg_ver = wcfg.get("version")
    if cfg_ver is not None and str(cfg_ver) != WRITER_VERSION:
        raise ValueError(f"tasks.yaml writer.version ({cfg_ver!r}) != writer.WRITER_VERSION ({WRITER_VERSION!r})")
    return WRITER_VERSION


def _format_writer_prompt(prompt: str, budget: int, unit: str, version: str) -> str:
    body = prompt.replace(f"{budget} words", f"{budget} {unit}").rstrip()
    return f"{body}\nLength target: <= {budget} {unit} [{version}]."


def _retry_feedback(n: int, budget: int, unit: str, attempt: int) -> str:
    over = n - budget
    return (
        f"Attempt {attempt}: Your previous notes are {n} {unit} ({over} {unit} over the {budget} {unit} limit). "
        f"Rewrite them concisely in at most {budget} {unit}, preserving specific facts, entities, numbers, and dates. "
        f"Output only the rewritten notes."
    )


def _noop_feedback(budget: int, unit: str) -> str:
    return (
        f"Your updated notes are identical to CURRENT NOTES and did not incorporate NEW SESSIONS. "
        f"Merge the key facts, entities, numbers, and dates from BOTH CURRENT NOTES and NEW SESSIONS "
        f"into one updated summary of at most {budget} {unit}. Output only the rewritten notes."
    )


def _enforce_budget(
    llm: LLM,
    mid: str,
    base_msg: dict,
    text: str,
    budget: int,
    unit: str,
    max_tokens: int,
    temperature: float,
    sample: int,
    wcfg: dict,
) -> tuple[str, bool, bool]:
    """Enforce C3 length limit (<= budget * tolerance) with up to max_retries_over_budget retries."""
    limit = budget * wcfg["over_budget_tolerance"] + 1e-9
    first_ok = length(text, unit, mid) <= limit
    tries = 0
    max_retries = int(wcfg["max_retries_over_budget"])
    while length(text, unit, mid) > limit and tries < max_retries:
        n = length(text, unit, mid)
        tries += 1
        # Keep retry context bounded to 3 messages (original prompt + latest draft + feedback)
        # so multi-retry loose-budget calls never overflow 32k context.
        retry_msgs = [
            base_msg,
            {"role": "assistant", "content": text},
            {"role": "user", "content": _retry_feedback(n, budget, unit, tries + 1)},
        ]
        text = llm.chat(mid, retry_msgs, max_tokens=max_tokens, temperature=temperature, sample=sample).strip()
    truncated = length(text, unit, mid) > limit
    if truncated:
        text = cut_to(text, budget, unit, mid)
    return text, first_ok, truncated


def _generate(
    llm: LLM,
    mid: str,
    prompt: str,
    budget: int,
    unit: str,
    cond: Condition,
    sample: int,
    previous_notes: str | None = None,
) -> tuple[str, str, bool, bool]:
    """-> (final_text, raw_first_text, first_try_ok, truncated)"""
    wcfg = config.load("tasks")["writer"]
    version = _writer_version(wcfg)
    prompt = _format_writer_prompt(prompt, budget, unit, version)
    max_tokens = max(256, int(wcfg["max_tokens_factor"] * budget))
    base_msg = {"role": "user", "content": prompt}
    text = llm.chat(mid, [base_msg], max_tokens=max_tokens, temperature=cond.temperature, sample=sample).strip()
    raw = text
    text, first_ok, truncated = _enforce_budget(
        llm, mid, base_msg, text, budget, unit, max_tokens, cond.temperature, sample, wcfg
    )
    # A5 guard (hardened per verifier #54): detect no-op rolling memory updates — either exact
    # equality with previous_notes or hard-truncation back to cut_to(previous_notes, budget) —
    # and force one explicit merge retry in a single user message (avoids duplicating prior notes
    # for X1's 8192-token thinking budget) without clobbering first_try_ok or prior truncation.
    is_noop = False
    if previous_notes is not None:
        prev_stripped = previous_notes.strip()
        is_noop = text.strip() == prev_stripped or (
            truncated and text.strip() == cut_to(prev_stripped, budget, unit, mid).strip()
        )
    if is_noop:
        merge_msg = {"role": "user", "content": f"{base_msg['content']}\n\n{_noop_feedback(budget, unit)}"}
        merged = llm.chat(mid, [merge_msg], max_tokens=max_tokens, temperature=cond.temperature, sample=sample).strip()
        text, _, tr_merge = _enforce_budget(
            llm, mid, merge_msg, merged, budget, unit, max_tokens, cond.temperature, sample, wcfg
        )
        truncated = truncated or tr_merge
    return text, raw, first_ok, truncated


def write(llm: LLM, task, inst: Instance, writer: str, budget_level: str, cond: Condition, exp: str,
          sample: int = 0) -> Summary:
    budget = config.budget_words(task.name, budget_level)
    unit = cond.budget_unit
    if task.kind == "memory":
        tmpl = config.prompt(f"writer_{cond.writer_prompt}_memory")
        notes, first_ok_all, trunc_any, raw = "(no notes yet)", True, False, ""
        for chunk_idx, chunk in enumerate(task.chunks(inst)):
            prev = None if chunk_idx == 0 else notes
            p = tmpl.format(previous_notes=notes, material=chunk, budget=budget)
            notes, raw, ok, tr = _generate(llm, writer, p, budget, unit, cond, sample, previous_notes=prev)
            first_ok_all &= ok
            trunc_any |= tr
        text, first_ok, truncated = notes, first_ok_all, trunc_any
    else:
        tmpl = config.prompt(f"writer_{cond.writer_prompt}_agent")
        p = tmpl.format(task_statement=inst.task_statement, material=task.material(inst), budget=budget)
        text, raw, first_ok, truncated = _generate(llm, writer, p, budget, unit, cond, sample)

    pre_transform = text
    if cond.transform:
        from . import paraphrase as P
        text, _, _, tr_para = P.paraphrase(
            llm, cond.transform, text, budget, unit="words", temperature=0.0, sample=0
        )
        truncated = truncated or tr_para
    return Summary(exp=exp, condition=cond.summary_condition, task=task.name, instance_id=inst.instance_id,
                   writer=writer, budget=budget_level, budget_words=budget, text=text, raw_text=pre_transform if cond.transform else raw,
                   n_words=count_words(text), first_try_ok=first_ok, truncated=truncated,
                   transform=cond.transform, sample=sample)
