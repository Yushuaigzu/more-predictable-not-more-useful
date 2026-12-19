"""A minimal ReAct loop shared by the source agent (E1) and every reader (T1, T2)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM
from .schemas import Step

ACTION_RE = re.compile(r"^\s*Action\s*:\s*(.+?)\s*$", re.I | re.M)
THOUGHT_RE = re.compile(r"Thought\s*:\s*(.+?)(?:\n\s*Action\s*:|\Z)", re.I | re.S)


def parse_turn(text: str) -> tuple[str, str | None]:
    """Return (thought, action). The LAST 'Action:' line wins; None if no action."""
    acts = ACTION_RE.findall(text or "")
    th = THOUGHT_RE.search(text or "")
    thought = th.group(1).strip() if th else ""
    return thought, (acts[-1].strip().strip("`").strip() if acts else None)


class Env:
    """Environment restored to the handoff point."""

    def observation(self) -> str:  # current observation shown to the reader at the start
        raise NotImplementedError

    def step(self, action: str) -> tuple[str, bool]:
        """Apply an action. Returns (observation, done)."""
        raise NotImplementedError

    def won(self) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        """Release live environments; in-memory tool environments need no cleanup."""
        pass

    @property
    def final_answer(self) -> str | None:
        return None


@dataclass
class Episode:
    steps: list[Step] = field(default_factory=list)
    won: bool = False
    answer: str | None = None
    parse_failures: int = 0
    raw: list[str] = field(default_factory=list)


def run_react(llm: LLM, mid: str, system: str, first_user: str, env: Env, max_steps: int, *,
              max_tokens: int = 256, temperature: float = 0.0, sample: int = 0,
              max_parse_failures: int = 3, fold_system: bool = False) -> Episode:
    if fold_system:
        msgs = [{"role": "user", "content": f"{system}\n\n{first_user}"}]
    else:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": first_user}]
    ep = Episode()
    for _ in range(max_steps):
        out = llm.chat(mid, msgs, max_tokens=max_tokens, temperature=temperature, sample=sample)
        ep.raw.append(out)
        thought, action = parse_turn(out)
        msgs.append({"role": "assistant", "content": out})
        if action is None:
            ep.parse_failures += 1
            obs = 'Invalid format. Reply with "Thought: ..." and "Action: ..." lines.'
            ep.steps.append(Step(thought, "<parse-failure>", obs))
            if ep.parse_failures >= max_parse_failures:
                break
            msgs.append({"role": "user", "content": obs})
            continue
        obs, done = env.step(action)
        ep.steps.append(Step(thought, action, obs))
        if done:
            break
        msgs.append({"role": "user", "content": f"Observation: {obs}"})
    ep.won = env.won()
    ep.answer = env.final_answer
    return ep
