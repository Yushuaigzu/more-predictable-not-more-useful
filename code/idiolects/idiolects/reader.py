"""Readers: continue the task from a summary (T1, T2), answer from memory notes (T3), or answer
state-probe questions (E5). Also the None / Full reference runs (E3)."""
from __future__ import annotations

import os

from . import config, judge
from .agent import run_react
from .conditions import FRAMING, Condition
from .llm import LLM
from .schemas import Instance, Run
from .textutil import exact_match, set_f1, split_list, token_f1

FORMAT_HINT = {"span": "Answer with a short phrase.", "set": "List all items, separated by commas.",
               "yesno": "Answer yes or no."}
FULL_PREFIX_VERSION = "multiline_v2"
READER_VERSION = "fold_system_v1"


def render_full_prefix(steps) -> str:
    """Render trajectory prefix steps multiline (Thought/Action/Observation on separate lines),
    matching the exact turn layout parsed by `agent.parse_turn`."""
    blocks = []
    for i, s in enumerate(steps, 1):
        blocks.append(
            f"Step {i}\n"
            f"Thought: {s.thought.strip()}\n"
            f"Action: {s.action.strip()}\n"
            f"Observation: {s.observation.strip()}"
        )
    return "\n\n".join(blocks)


def _notes_block(task, inst: Instance, summary: str | None, cond: Condition) -> str:
    if cond.bound == "none":
        return "NOTES FROM EARLIER WORK ON THIS TASK:\n(none)"
    if cond.bound == "full":
        body = config.prompt("reader_full").format(prefix=render_full_prefix(inst.prefix))
        return (
            f"{body}\n\n"
            f"END OF TRANSCRIPT [{FULL_PREFIX_VERSION}].\n"
            "Reply with only your next Thought: and Action: lines (do not generate Observation:)."
        )
    return config.prompt(f"reader_notes_{cond.notes_prompt}").format(framing=FRAMING[cond.framing], summary=summary)


def _lme_full_history(task, inst: Instance, reader: str) -> str:
    """Retain the longest token suffix that fits the exact rendered reader prompt."""
    from .tokenization import tokenizer, chat_tokens
    text = task.material(inst)
    tok = tokenizer(reader)
    ids = tok.encode(text, add_special_tokens=False)
    limit = config.models()[reader]["max_context"] - config.load("tasks")["decoding"]["max_tokens_answer"]
    def candidate(n):
        prefix = text if n == len(ids) else "...\n" + (tok.decode(ids[-n:]) if n else "")
        prompt = config.prompt("reader_lme_full").format(prefix=prefix, question_date=inst.meta["question_date"], question=inst.meta["question"])
        return prefix, len(chat_tokens(reader, [{"role": "user", "content": prompt}]))
    full, count = candidate(len(ids))
    if count <= limit:
        return full
    lo, hi = 0, min(len(ids), limit)
    if candidate(0)[1] > limit:
        raise ValueError("Question alone exceeds the reader context")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if candidate(mid)[1] <= limit:
            lo = mid
        else:
            hi = mid - 1
    return candidate(lo)[0]


def read(llm: LLM, task, inst: Instance, reader: str, summary: str | None, cond: Condition, *,
         exp: str, writer: str | None, budget: str | None, sample: int = 0,
         fold_system: bool = True) -> Run:
    run = Run(exp=exp, condition=cond.name, task=task.name, instance_id=inst.instance_id, writer=writer,
              reader=reader, budget=budget, sample=sample)
    from .protocol import component_versions
    run.meta["component_versions"] = component_versions(task.name)
    tcfg = config.task_cfg(task.name)
    dec = config.load("tasks")["decoding"]

    if task.kind == "memory":
        m = inst.meta
        if cond.bound == "full":
            prefix = _lme_full_history(task, inst, reader)
            run.meta["full_history_truncated"] = prefix != task.material(inst)
            p = config.prompt("reader_lme_full").format(prefix=prefix,
                                                        question_date=m["question_date"], question=m["question"])
        else:
            notes = "(none)" if cond.bound == "none" else summary
            p = config.prompt(f"reader_lme_{cond.notes_prompt}").format(
                framing=FRAMING[cond.framing] if cond.bound is None else "", summary=notes,
                question_date=m["question_date"], question=m["question"])
        ans = llm.chat(reader, [{"role": "user", "content": p}], max_tokens=dec["max_tokens_answer"],
                       temperature=cond.temperature, sample=sample)
        run.answer = ans
        if os.environ.get("IDIOLECTS_DEFER_JUDGE") == "1":
            run.meta["judge_pending"] = True
        else:
            run.success = float(judge.lme_correct(llm, m["question"], inst.gold_answer[0], ans, m["question_type"], m["abstention"]))
            run.meta["judge"] = judge.lme_fingerprint()
        return run

    env = task.env_at_cut(inst)
    first = f"{inst.task_statement}\n\n{_notes_block(task, inst, summary, cond)}\n\n"
    if task.name == "alfworld":
        first += f"Current observation: {env.observation()}\n\nContinue the task."
    else:
        first += "Continue the task."
    try:
        ep = run_react(llm, reader, agent_system(task, cond), first, env, tcfg["reader_max_steps"],
                       max_tokens=dec["max_tokens_step"], temperature=cond.temperature, sample=sample,
                       fold_system=fold_system)
    finally:
        env.close()
    actions = [s.action for s in ep.steps]
    run.success = float(ep.won)
    run.steps = len(ep.steps) if ep.won else tcfg["reader_max_steps"]
    run.repeated_work = task.repeated_work(inst, actions, [s.observation for s in ep.steps], env)
    run.answer = ep.answer
    if task.name == "musique":
        run.f1 = token_f1(ep.answer or "", inst.gold_answer)
    run.transcript = [{"thought": s.thought, "action": s.action, "observation": s.observation[:500]} for s in ep.steps]
    run.meta["parse_failures"] = ep.parse_failures
    run.meta["fold_system"] = bool(fold_system)
    run.meta["reader_version"] = READER_VERSION if fold_system else "separate_system_v0"
    if cond.bound == "full":
        run.meta["full_prefix_version"] = FULL_PREFIX_VERSION
    if ep.parse_failures >= 3:
        run.error = "parse"
    return run


def agent_system(task, cond):
    system = task.agent_system()
    if task.name == "alfworld" and cond.reader_prompt == "action_feedback":
        system += "\n" + config.prompt("reader/alfworld_action_feedback")
    return system


def score_probe(kind: str, pred: str, gold: list[str]) -> int:
    if kind == "set":
        return int(set_f1(split_list(pred), gold) >= 0.5)
    if kind == "yesno":
        w = pred.strip().lstrip("> \t").lower().split()
        return int(bool(w) and w[0].strip(".,!?:;\"'`\u201c\u201d\u2018\u2019*_()[>]-") == gold[0])
    return exact_match(pred, gold)


def probe(llm: LLM, task, inst: Instance, reader: str, summary: str, cond: Condition, *, exp: str,
          writer: str | None, budget: str | None) -> Run:
    run = Run(exp=exp, condition=cond.name, task=task.name, instance_id=inst.instance_id, writer=writer,
              reader=reader, budget=budget)
    from .protocol import component_versions
    run.meta["component_versions"] = component_versions(task.name)
    correct, answers = [], []
    for pr in inst.probes:
        p = config.prompt("probe").format(framing=FRAMING[cond.framing], task_statement=inst.task_statement,
                                          summary=summary, question=pr.question, format_hint=FORMAT_HINT[pr.kind])
        a = llm.chat(reader, [{"role": "user", "content": p}], max_tokens=96)
        answers.append(a)
        correct.append(score_probe(pr.kind, a, pr.gold))
    run.probe_correct = correct
    run.success = sum(correct) / len(correct) if correct else None
    run.meta["answers"] = answers
    return run
