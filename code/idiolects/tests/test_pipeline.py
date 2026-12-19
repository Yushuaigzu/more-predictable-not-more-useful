"""End-to-end glue test with a fake LLM and toy tasks (no GPU, no datasets).
A planted self-advantage must show up as a positive Delta_self in T06-T09."""
import hashlib
import re

import pytest

from idiolects import config, run, tables
from idiolects.agent import Env
from idiolects.schemas import Instance, Step, io
from idiolects.tasks.base import Task

M = ["M1", "M2", "M3", "M4", "M5", "M6"]


def _u(*parts) -> float:
    return int(hashlib.md5("|".join(parts).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class FakeLLM:
    def __init__(self, *a, **k):
        pass

    def chat(self, mid, messages, **kw):
        text = messages[-1]["content"] if messages[0]["role"] == "user" else messages[1]["content"]
        if "Write the notes now" in text or "Rewrite the full memory notes" in text:
            return f"notes by {mid}: " + " ".join(["fact"] * 30)
        if mid == "J":
            return "yes" if "WIN" in text else "no"
        m = re.search(r"notes by (M\d)", text)
        writer = m.group(1) if m else None
        p = 0.75 if writer == mid else 0.5            # planted idiolect: +25 pp on the diagonal
        win = _u(mid, text) < p
        if "User question" in text:
            return "WIN" if win else "lose"
        return f"Thought: done\nAction: {'finish-win' if win else 'finish-lose'}"


class ToyEnv(Env):
    def __init__(self):
        self._won = False

    def observation(self):
        return "You are here."

    def step(self, action):
        self._won = action == "finish-win"
        return "ok", True

    def won(self):
        return self._won


class ToyTask(Task):
    def __init__(self, name):
        super().__init__(config.task_cfg(name))
        self.name = name
        self.kind = "memory" if name == "longmemeval" else "agent"

    def env_at_cut(self, inst):
        return ToyEnv()

    def agent_system(self):
        return "system"

    def material(self, inst):
        return "step 1 | thought | action | obs"

    def chunks(self, inst):
        return ["session text"]


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(run, "LLM", FakeLLM)
    monkeypatch.setattr(run.tasks, "get", lambda name: ToyTask(name))
    for t in config.TASKS:
        insts = []
        for i in range(120):
            meta = {"cut": "early" if i % 2 else "late", "hops": 3 + i % 2, "remaining_gold_steps": 3,
                    "group": "Knowledge update", "question": "q?", "question_date": "2024-01-01",
                    "question_type": "knowledge-update", "abstention": False}
            insts.append(Instance(task=t, instance_id=f"{t}-{i}", split="test", task_statement=f"Do the thing number {i}.",
                                  prefix=[Step("t", "a", "o")], history=[], key_facts=["k"], probes=[],
                                  gold_answer=["WIN"], meta=meta))
        io.write_all(config.instances_path(t, "test"), insts)
    return tmp_path


def test_e4_pipeline_fills_tables(sandbox):
    run.stage_write("E4", None, None, workers=8)
    run.stage_read("E4", None, None, workers=8)
    n_runs = sum(1 for _ in io.read(config.Paths("E4").runs))
    assert n_runs == 3 * 120 * 36
    from idiolects.experiments import cells
    cells.E4()
    for tid in ["T05", "T06", "T07", "T08"]:
        _, empty = tables.render(tid)
        assert empty == 0, tid
    t9 = tables.read_cells("T09")
    d = float(t9[("T1 ALF", "Δ_self, pp [95% CI]")].split()[0])
    assert 15 < d < 35            # planted +25 pp
    assert t9[("T1 ALF", "Permutation p")] in ("0.001", "<0.001", "0.003")
