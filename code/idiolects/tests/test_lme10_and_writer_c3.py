"""Tests for C2 (LongMemEval-10 bounded haystack), C3 (uniform writer retry/tolerance/version),
C4 (LME abstention exclusion from primary metrics/HR), and C5 (power.R degenerate-fit guards)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from idiolects import config, writer
from idiolects.conditions import Condition
from idiolects.experiments import cells
from idiolects.llm import Cache, LLM
from idiolects.schemas import Instance, Run, Summary, io
from idiolects.tasks.longmemeval import (
    BOUNDED_HAYSTACK_VERSION,
    LME_VARIANT,
    anonymize_sessions,
    apply_bounded_haystack,
    apply_oracle_haystack,
    evidence_session_indices,
    raw_evidence_session_indices,
    render_session,
    select_bounded_sessions,
    select_oracle_sessions,
)


class _WordTok:
    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()


class _FakeTask:
    name = "alfworld"
    kind = "agent"

    def material(self, inst):
        return "Step 1 | Thought: a | Action: b | Observation: c"


class _SeqLLM:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, mid, messages, **kwargs) -> str:
        self.calls.append(messages)
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


# ---- C2: Bounded-Haystack LongMemEval-10 -------------------------------------------------------
def _make_history(n_sessions: int, long_sessions: set[int] = frozenset()) -> list[dict]:
    hist = []
    for i in range(n_sessions):
        body = ("word " * 80) if i in long_sessions else ("word " * 10)
        hist.append({
            "session_id": f"s{i}",
            "date": f"2023/05/{i + 1:02d}",
            "turns": [{"role": "user", "content": f"fact-{i} {body}".strip()}],
        })
    return hist


def test_lme10_selects_10_chronological_sessions_keeping_all_evidence():
    hist = _make_history(30)
    ev = [2, 17, 25]
    chosen1, meta1 = select_bounded_sessions(hist, ev, "lme-demo-1", max_sessions=10, seed=13)
    chosen2, meta2 = select_bounded_sessions(hist, ev, "lme-demo-1", max_sessions=10, seed=13)
    assert chosen1 == chosen2
    assert len(chosen1) == 10
    assert chosen1 == sorted(chosen1)
    assert set(ev).issubset(set(chosen1))
    assert meta1["version"] == BOUNDED_HAYSTACK_VERSION == "lme10_v3"
    assert BOUNDED_HAYSTACK_VERSION != LME_VARIANT
    assert meta1["seed"] == 13
    assert meta1["original_n_sessions"] == 30
    assert meta1["evidence_session_indices"] == ev
    assert meta1["selected_session_indices"] == chosen1

    # Abstention (0 evidence sessions) still yields 10 chronological distractors
    chosen_abs, meta_abs = select_bounded_sessions(hist, [], "lme-demo_abs", max_sessions=10, seed=13)
    assert len(chosen_abs) == 10 and chosen_abs == sorted(chosen_abs)
    assert meta_abs["evidence_session_indices"] == []


def test_lme10_context_safe_selection_avoids_oversized_distractors():
    # Mark most non-evidence sessions oversized; only indices 0..14 are short
    long_set = set(range(15, 40))
    hist = _make_history(40, long_sessions=long_set)
    ev = [1, 10]
    chosen, meta = select_bounded_sessions(
        hist,
        ev,
        "lme-ctx-1",
        max_sessions=10,
        seed=13,
        tokenizers=[_WordTok()],
        max_full_tokens=250,
        max_chunk_tokens=130,
        sessions_per_chunk=5,
    )
    assert len(chosen) == 10
    assert chosen == sorted(chosen)
    assert set(ev).issubset(set(chosen))
    assert not (set(chosen) & long_set)
    assert meta["context_adjusted"] is True


def test_apply_bounded_haystack_preserves_evidence_and_clears_stale_chunks():
    hist = _make_history(20)
    kf = [hist[4]["turns"][0]["content"], hist[15]["turns"][0]["content"]]
    assert evidence_session_indices(hist, kf) == [4, 15]
    inst = Instance(
        task="longmemeval",
        instance_id="lme-abc",
        split="dev",
        task_statement="",
        prefix=[],
        history=hist,
        key_facts=kf,
        gold_answer=["ans"],
        meta={"memory_chunks": [[{"session": 0, "start": 0, "end": 1}]], "memory_chunking": {"old": True}},
    )
    apply_bounded_haystack(inst, hist, max_sessions=10, seed=13)
    assert len(inst.history) == 10
    assert "memory_chunks" not in inst.meta and "memory_chunking" not in inst.meta
    kept_contents = {t["content"] for s in inst.history for t in s["turns"]}
    assert set(kf).issubset(kept_contents)


def test_lme10_anonymizes_session_ids_and_blocks_answer_prefix_leak():
    raw_hist = [
        {"session_id": "sharegpt_001", "date": "2023/05/01", "turns": [{"role": "user", "content": "hi"}]},
        {"session_id": "answer_999", "date": "2023/05/02", "turns": [{"role": "user", "content": "secret fact"}]},
        {"session_id": "ultrachat_002", "date": "2023/05/03", "turns": [{"role": "user", "content": "bye"}]},
    ]
    # Even directly rendering an un-anonymized session dict must never leak `answer_` or `sharegpt_`
    for s in raw_hist:
        rendered = render_session(s)
        assert "answer_" not in rendered and "sharegpt_" not in rendered and "ultrachat_" not in rendered
        assert rendered.startswith("[Session | ")
    # Anonymizing assigns 1..N and preserves raw_session_id for offline audit only
    anon = anonymize_sessions(raw_hist)
    assert [s["session_id"] for s in anon] == ["1", "2", "3"]
    assert [s["raw_session_id"] for s in anon] == ["sharegpt_001", "answer_999", "ultrachat_002"]
    assert render_session(anon[1]).startswith("[Session 2 | 2023/05/02]")
    assert "answer_" not in render_session(anon[1])


def test_lme10_unions_has_answer_turns_with_answer_session_ids():
    raw_row = {
        "haystack_session_ids": ["sharegpt_0", "answer_1", "answer_2", "sharegpt_3"],
        "haystack_sessions": [
            [{"role": "user", "content": "d0"}],
            [{"role": "user", "content": "marked turn", "has_answer": True}],
            [{"role": "user", "content": "listed in answer_session_ids without turn flag"}],
            [{"role": "user", "content": "d3"}],
        ],
        "answer_session_ids": ["answer_1", "answer_2"],
    }
    assert raw_evidence_session_indices(raw_row) == [1, 2]
    hist = [
        {"session_id": sid, "date": "2023/05/01", "turns": s}
        for sid, s in zip(raw_row["haystack_session_ids"], raw_row["haystack_sessions"])
    ]
    assert evidence_session_indices(hist, ["marked turn"], answer_session_ids=["answer_1", "answer_2"]) == [1, 2]


# ---- C16: Official LongMemEval_Oracle ----------------------------------------------------------
def test_c16_oracle_config_and_prompt_invariants():
    cfg = config.task_cfg("longmemeval")
    assert LME_VARIANT == "lme_oracle_v1"
    assert writer.WRITER_VERSION == config.load("tasks")["writer"]["version"] == "c3_v4"
    assert cfg["mode"] == "oracle"
    assert cfg["abs_sessions"] == 2
    assert cfg["sessions_per_chunk"] == 6
    assert cfg["max_chunk_tokens"] == 16000
    assert cfg["budgets"] == {"tight": 100, "medium": 300, "loose": 800}

    prompt = config.prompt("writer_default_memory")
    for cue in ("exact dates", "counts and numbers", "named entities", "changes or updates", "{previous_notes}", "{material}", "{budget}"):
        assert cue in prompt


def test_c16_oracle_selects_exact_evidence_union_for_qa_and_2_distractors_for_abs():
    hist = _make_history(20)
    ev = [3, 12]
    chosen, meta = select_oracle_sessions(hist, ev, "lme-qa-1", abstention=False, seed=13)
    assert chosen == [3, 12]
    assert meta["version"] == "lme_oracle_v1"
    assert meta["mode"] == "oracle"
    assert meta["abstention"] is False
    assert meta["abs_sessions"] == 0
    assert meta["selected_session_indices"] == [3, 12]

    with pytest.raises(ValueError, match="0 evidence sessions"):
        select_oracle_sessions(hist, [], "lme-qa-empty", abstention=False, seed=13)

    # Abstention excludes tagged evidence indices and deterministically picks 2 chronological distractors
    chosen_abs1, meta_abs = select_oracle_sessions(hist, [5, 11], "lme-x_abs", abstention=True, abs_sessions=2, seed=13)
    chosen_abs2, _ = select_oracle_sessions(hist, [5, 11], "lme-x_abs", abstention=True, abs_sessions=2, seed=13)
    assert chosen_abs1 == chosen_abs2
    assert len(chosen_abs1) == 2 and chosen_abs1 == sorted(chosen_abs1)
    assert not ({5, 11} & set(chosen_abs1))
    assert meta_abs["abstention"] is True and meta_abs["abs_sessions"] == 2

    # Context-safe distractor fallback for oversized abstention sessions
    long_set = set(range(4, 20))
    hist_long = _make_history(20, long_sessions=long_set)
    chosen_safe, meta_safe = select_oracle_sessions(
        hist_long,
        [0],
        "lme-safe_abs",
        abstention=True,
        abs_sessions=2,
        seed=13,
        tokenizers=[_WordTok()],
        max_full_tokens=60,
    )
    assert len(chosen_safe) == 2 and not (set(chosen_safe) & long_set) and 0 not in chosen_safe
    assert meta_safe["context_adjusted"] is True


def test_c16_apply_oracle_haystack_anonymizes_and_clears_stale_chunks():
    hist = [
        {"session_id": "sharegpt_0", "date": "2023/05/01", "turns": [{"role": "user", "content": "d0"}]},
        {"session_id": "answer_1", "date": "2023/05/02", "turns": [{"role": "user", "content": "gold fact"}]},
        {"session_id": "ultrachat_2", "date": "2023/05/03", "turns": [{"role": "user", "content": "d2"}]},
        {"session_id": "sharegpt_3", "date": "2023/05/04", "turns": [{"role": "user", "content": "d3"}]},
    ]
    inst = Instance(
        task="longmemeval",
        instance_id="lme-oracle-1",
        split="dev",
        task_statement="",
        prefix=[],
        history=hist,
        key_facts=["gold fact"],
        gold_answer=["gold"],
        meta={"abstention": False, "memory_chunks": [[{"session": 0, "start": 0, "end": 1}]], "memory_chunking": {"old": True}},
    )
    apply_oracle_haystack(inst, hist, [1], abstention=False, seed=13)
    assert len(inst.history) == 1
    assert inst.history[0]["session_id"] == "1"
    assert inst.history[0]["raw_session_id"] == "answer_1"
    assert "answer_" not in render_session(inst.history[0], index=1)
    assert "memory_chunks" not in inst.meta and "memory_chunking" not in inst.meta
    assert inst.meta["bounded_haystack"]["version"] == "lme_oracle_v1"

    inst_abs = Instance(
        task="longmemeval",
        instance_id="lme-oracle_abs",
        split="dev",
        task_statement="",
        prefix=[],
        history=hist,
        key_facts=[],
        gold_answer=["abstain"],
        meta={"abstention": True},
    )
    apply_oracle_haystack(inst_abs, hist, [1], abstention=True, abs_sessions=2, seed=13)
    assert len(inst_abs.history) == 2
    assert [s["session_id"] for s in inst_abs.history] == ["1", "2"]
    assert all(s["raw_session_id"] != "answer_1" for s in inst_abs.history)


def test_c16_oracle_sorts_same_day_timestamp_reversals_chronologically():
    hist = [
        {"session_id": "answer_late", "date": "2023/03/14 (Tue) 16:33", "turns": [{"role": "user", "content": "later"}]},
        {"session_id": "answer_early", "date": "2023/03/14 (Tue) 03:59", "turns": [{"role": "user", "content": "earlier"}]},
    ]
    chosen, meta = select_oracle_sessions(hist, [0, 1], "lme-f0853d11", abstention=False, seed=13)
    assert chosen == [1, 0]
    assert meta["selected_session_indices"] == [1, 0]
    inst = Instance("longmemeval", "lme-f0853d11", "dev", "", [], history=hist, key_facts=[], gold_answer=["a"], meta={"abstention": False})
    apply_oracle_haystack(inst, hist, [0, 1], abstention=False, seed=13)
    assert [s["raw_session_id"] for s in inst.history] == ["answer_early", "answer_late"]
    assert render_session(inst.history[0], index=1).startswith("[Session 1 | 2023/03/14 (Tue) 03:59]")
    assert render_session(inst.history[1], index=2).startswith("[Session 2 | 2023/03/14 (Tue) 16:33]")


def test_writer_version_mismatch_raises(monkeypatch):
    cfg = dict(config.load("tasks"))
    cfg["writer"] = dict(cfg["writer"], version="mismatch_v999")
    monkeypatch.setattr(config, "load", lambda name: cfg if name == "tasks" else {})
    with pytest.raises(ValueError, match="tasks.yaml writer.version"):
        writer._writer_version(cfg["writer"])


# ---- C3: Uniform writer 2-retry + 1.10 tolerance + cache version bump -------------------------
def test_writer_c3_accepts_up_to_110_percent_without_retry():
    # ALFWorld medium budget = 120 words -> 1.10 * 120 = 132 words accepted on try 1
    llm = _SeqLLM([" ".join(["w"] * 132)])
    inst = Instance("alfworld", "a-1", "dev", "Put apple in fridge.", [])
    summ = writer.write(llm, _FakeTask(), inst, "M1", "medium", Condition(), "E2")
    assert len(llm.calls) == 1
    assert summ.first_try_ok is True
    assert summ.truncated is False
    assert summ.n_words == 132


def test_writer_c3_retries_twice_with_bounded_context_then_truncates():
    # Budget = 120 -> limit = 132. All 3 attempts exceed 132 -> hard truncate to 120.
    llm = _SeqLLM([
        " ".join(["a"] * 150),
        " ".join(["b"] * 145),
        " ".join(["c"] * 140),
    ])
    inst = Instance("alfworld", "a-2", "dev", "Task.", [])
    summ = writer.write(llm, _FakeTask(), inst, "M1", "medium", Condition(), "E2")
    assert len(llm.calls) == 3  # 1 initial + 2 retries
    assert len(llm.calls[1]) == 3 and len(llm.calls[2]) == 3  # bounded 3-message retry context
    assert "Attempt 2" in llm.calls[1][2]["content"] and "150 words" in llm.calls[1][2]["content"]
    assert "Attempt 3" in llm.calls[2][2]["content"] and "145 words" in llm.calls[2][2]["content"]
    assert summ.first_try_ok is False
    assert summ.truncated is True
    assert summ.n_words == 120
    assert summ.text.startswith("c ")

    # Succeeding on 2nd retry (<= 132 words) avoids truncation
    llm_ok = _SeqLLM([
        " ".join(["a"] * 160),
        " ".join(["b"] * 150),
        " ".join(["c"] * 130),
    ])
    summ_ok = writer.write(llm_ok, _FakeTask(), inst, "M1", "medium", Condition(), "E2")
    assert len(llm_ok.calls) == 3
    assert summ_ok.first_try_ok is False
    assert summ_ok.truncated is False
    assert summ_ok.n_words == 130


def test_writer_c3_cache_key_cannot_reuse_old_v1_summaries(tmp_path):
    assert writer.WRITER_VERSION == config.load("tasks")["writer"]["version"]
    llm = LLM(cache=Cache(tmp_path / "cache.sqlite"), offline=True)
    tmpl = config.prompt("writer_default_agent").format(task_statement="T", material="M", budget=120)
    old_prompt = tmpl.replace("120 words", "120 words")
    new_prompt = writer._format_writer_prompt(tmpl, 120, "words", writer.WRITER_VERSION)
    bumped_prompt = writer._format_writer_prompt(tmpl, 120, "words", f"{writer.WRITER_VERSION}_next")
    assert new_prompt != old_prompt and bumped_prompt != new_prompt
    base = {"kind": "chat", "max_tokens": 360, "temperature": 0.0, "top_p": 1.0, "stop": None, "extra": {}, "sample": 0}
    k_old = llm._key("M1", {**base, "messages": [{"role": "user", "content": old_prompt}]})
    k_new = llm._key("M1", {**base, "messages": [{"role": "user", "content": new_prompt}]})
    k_bump = llm._key("M1", {**base, "messages": [{"role": "user", "content": bumped_prompt}]})
    assert len({k_old, k_new, k_bump}) == 3


def test_writer_a5_detects_noop_lme_rewrite_and_retries_merge():
    class _FakeMemTask:
        name = "longmemeval"
        kind = "memory"

        def chunks(self, inst):
            return ["[Session 1 | 2023/05/01]\nUSER: I live in Paris.", "[Session 2 | 2023/05/02]\nUSER: I moved to Lyon."]

    chunk1_notes = "User lives in Paris."
    merged_notes = "User lived in Paris and moved to Lyon on 2023/05/02."
    # Chunk 1 outputs chunk1_notes; chunk 2 initially repeats chunk1_notes verbatim (within budget) ->
    # guard forces single-user-message merge retry without clobbering first_try_ok.
    llm = _SeqLLM([chunk1_notes, chunk1_notes, merged_notes])
    inst = Instance("longmemeval", "lme-noop-1", "dev", "", [])
    summ = writer.write(llm, _FakeMemTask(), inst, "M1", "tight", Condition(), "E2")
    assert len(llm.calls) == 3
    assert len(llm.calls[2]) == 1  # single user message (no duplicate prior assistant turn for X1)
    assert "identical to CURRENT NOTES" in llm.calls[2][0]["content"]
    assert summ.text == merged_notes
    assert summ.first_try_ok is True
    assert summ.truncated is False


def test_writer_a5_detects_truncation_back_to_prior_prefix_and_preserves_truncated_flag():
    class _FakeMemTask:
        name = "longmemeval"
        kind = "memory"

        def chunks(self, inst):
            return ["[Session 1 | 2023/05/01]\nUSER: chunk1", "[Session 2 | 2023/05/02]\nUSER: chunk2"]

    # Tight LME budget = 100w -> 1.10x = 110w. Chunk 1 accepted at 101w; Chunk 2 appends 30w
    # on all 3 attempts (131w > 110w) and hard-truncates back to exact first 100w of chunk 1 ->
    # triggers prefix-noop merge retry AND preserves truncated=True even when merged note fits.
    prior_101 = " ".join([f"w{i}" for i in range(101)])
    over_131 = prior_101 + " " + " ".join([f"new{i}" for i in range(30)])
    merged_ok = "Merged facts from chunk1 and chunk2."
    llm = _SeqLLM([prior_101, over_131, over_131, over_131, merged_ok])
    inst = Instance("longmemeval", "lme-noop-prefix", "dev", "", [])
    summ = writer.write(llm, _FakeMemTask(), inst, "M1", "tight", Condition(), "E2")
    assert len(llm.calls) == 5  # 1 (chunk1) + 3 (chunk2 + 2 retries) + 1 (merge retry)
    assert len(llm.calls[4]) == 1
    assert "identical to CURRENT NOTES" in llm.calls[4][0]["content"]
    assert summ.text == merged_ok
    assert summ.first_try_ok is False
    assert summ.truncated is True  # preserved from earlier hard-cut!


def test_writer_a5_paraphrase_uses_c3_retry_and_updates_truncated_flag():
    # ALFWorld tight = 50w -> limit = 55w. Writer outputs 30w (ok), paraphraser outputs 70w x3 -> retries twice then flags truncated=True
    llm = _SeqLLM([
        " ".join(["ok"] * 30),
        " ".join(["p1"] * 70),
        " ".join(["p2"] * 65),
        " ".join(["p3"] * 60),
    ])
    inst = Instance("alfworld", "a-para", "dev", "Task.", [])
    summ = writer.write(llm, _FakeTask(), inst, "M1", "tight", Condition(transform="P1"), "E10")
    assert len(llm.calls) == 4  # 1 writer + 1 paraphrase + 2 paraphrase retries
    assert summ.truncated is True
    assert summ.n_words == 50


# ---- C4 & C5: Abstention exclusion + power.R degenerate-fit guards ----------------------------
def test_c4_excludes_lme_abstention_from_primary_hr_and_writes_secondary(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    rows = []
    # 2 QA LME items (None=0, Full=1, Summary=0.5 -> HR=0.5) + 1 _abs item (all=1.0 -> would distort HR!)
    for iid, is_abs in [("lme-q1", False), ("lme-q2", False), ("lme-q3_abs", True)]:
        for r in ["M1", "M3", "M5"]:
            rows.append(Run("E2", "none", "longmemeval", iid, None, r, None, success=1.0 if is_abs else 0.0))
            rows.append(Run("E2", "full", "longmemeval", iid, None, r, None, success=1.0))
            for w in ["M1", "M3", "M5"]:
                succ = 1.0 if is_abs else (1.0 if iid == "lme-q1" else 0.0)
                rows.append(Run("E2", "default", "longmemeval", iid, w, r, "medium", success=succ))
    df = pd.DataFrame([r.__dict__ for r in rows])
    prim = cells.primary_lme(df)
    assert set(prim["instance_id"]) == {"lme-q1", "lme-q2"}
    sec = cells.write_lme_abstention_secondary(df, "E2")
    assert sec["n_instances"] == 1
    assert sec["by_condition"]["none"]["mean_success"] == pytest.approx(1.0)
    assert (tmp_path / "E2" / "lme_abstention_secondary.json").is_file()


def test_c5_power_r_contains_separation_and_abstention_guards():
    src = (Path(__file__).resolve().parents[1] / "analysis" / "power.R").read_text()
    for token in ["is_lme_abs", "MAX_SU", "MAX_BSELF", "fitted_bself", "isSingular", "conv$opt != 0", "convergence_warning", "degenerate", "282L"]:
        assert token in src


def test_c5_power_r_executes_and_flags_separated_lme_as_na(tmp_path):
    import shutil
    import subprocess
    rscript = shutil.which("Rscript")
    if not rscript:
        for cand in [
            Path("/path/to/project/environments/r/bin/Rscript"),
            Path("/usr/bin/Rscript"),
        ]:
            try:
                if cand.is_file():
                    rscript = str(cand)
                    break
            except OSError:
                continue
    if not rscript:
        pytest.skip("Rscript not installed in this environment")
    # Build a synthetic separated E2 glmm_input.csv (56 QA all-0 except 2 mixed, + 4 _abs all-1)
    rows = []
    for i in range(60):
        is_abs = i >= 56
        iid = f"lme-s{i}_abs" if is_abs else f"lme-s{i}"
        grp = "Abstention" if is_abs else "Knowledge update"
        for w in ["M1", "M3", "M5"]:
            for r in ["M1", "M3", "M5"]:
                succ = 1.0 if is_abs else (1.0 if (i in (0, 1) and w == "M1" and r == "M1") else 0.0)
                rows.append({
                    "exp": "E2", "condition": "default", "task": "longmemeval",
                    "instance_id": iid, "writer": w, "reader": r, "budget": "medium",
                    "budget_words": 500, "sample": 0, "success": succ,
                    "self": int(w == r), "same_family": 0, "reader_size": "small", "group": grp,
                })
    e2_dir = tmp_path / "E2"
    e2_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(e2_dir / "glmm_input.csv", index=False)
    out_csv = tmp_path / "diag_out.csv"
    power_r = Path(__file__).resolve().parents[1] / "analysis" / "power.R"
    proc = subprocess.run(
        [rscript, str(power_r), "10", "1", "--diagnostic", "longmemeval", "282,376", str(out_csv)],
        env={**__import__("os").environ, "IDIOLECTS_RESULTS": str(tmp_path)},
        capture_output=True, text=True, check=True,
    )
    res = pd.read_csv(out_csv)
    assert res["degenerate"].all()
    assert res["power"].isna().all()
    assert (res["n_abstention_excluded"] == 4).all()


def test_run_lme10_pilot_step_summarize_excludes_abs_and_reports_truncation(tmp_path, monkeypatch):
    import sys
    from idiolects import protocol
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_lme10_pilot_step as step
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    insts = [
        Instance("longmemeval", "lme-q1", "dev", "", [], history=[], key_facts=["k"], gold_answer=["a"], meta={"group": "Knowledge update", "abstention": False}),
        Instance("longmemeval", "lme-q2", "dev", "", [], history=[], key_facts=["k"], gold_answer=["a"], meta={"group": "Temporal reasoning", "abstention": False}),
        Instance("longmemeval", "lme-q3_abs", "dev", "", [], history=[], key_facts=[], gold_answer=["a"], meta={"group": "Abstention", "abstention": True}),
    ]
    io.write_all(config.instances_path("longmemeval", "dev"), insts)
    vers = protocol.component_versions()
    runs_out, sums_out = [], []
    for inst in insts:
        is_abs = inst.meta["abstention"]
        for r in ["M1", "M3", "M5"]:
            runs_out.append({**Run("E2", "none", "longmemeval", inst.instance_id, None, r, None, success=1.0 if is_abs else 0.0).__dict__, "component_versions": vers})
            runs_out.append({**Run("E2", "full", "longmemeval", inst.instance_id, None, r, None, success=1.0, meta={"full_history_truncated": False, "component_versions": vers}).__dict__, "component_versions": vers})
        for b, cap in [("tight", 100), ("medium", 300), ("loose", 800)]:
            for w in ["M1", "M3", "M5"]:
                sums_out.append({**Summary("E2", Condition().summary_condition, "longmemeval", inst.instance_id, w, b, cap, "notes", "notes", 100, True, False).__dict__, "component_versions": vers})
                for r in ["M1", "M3", "M5"]:
                    succ = 1.0 if is_abs else (1.0 if inst.instance_id == "lme-q1" else 0.0)
                    runs_out.append({**Run("E2", "default", "longmemeval", inst.instance_id, w, r, b, success=succ).__dict__, "component_versions": vers})
    # Seed a non-LME row in shared glmm_input.csv to verify merge preserves other tasks!
    pd.DataFrame([{"exp": "E2", "task": "alfworld", "instance_id": "a1", "success": 1.0}]).to_csv(config.Paths("E2").dir / "glmm_input.csv", index=False)
    io.write_all(config.Paths("E2").summaries, sums_out)
    io.write_all(config.Paths("E2").runs, runs_out)
    out = step.summarize_lme10()
    assert out["lme_variant"] == "lme_oracle_v1"
    assert out["writer_version"] == "c3_v4"
    assert out["n_primary_qa_instances"] == 2
    assert out["n_abstention_excluded"] == 1
    assert out["full_clipped_runs"] == 0
    assert out["bounds_primary_pct"]["none"]["M1"] == 0.0
    assert out["bounds_primary_pct"]["full"]["M1"] == 100.0
    assert out["budgets_primary"]["medium"]["median_hr"] == pytest.approx(0.5)
    assert out["truncation"]["medium"]["all_truncated_pct"] == 0.0
    assert (config.Paths("E2").dir / "lme_oracle_summary.json").is_file()
    assert (config.Paths("E2").dir / "glmm_input_lme_oracle.csv").is_file()
    merged = pd.read_csv(config.Paths("E2").dir / "glmm_input.csv")
    assert set(merged["task"]) == {"alfworld", "longmemeval"}

    # Verify incomplete pilot runs cannot overwrite glmm_input.csv
    io.write_all(config.Paths("E2").runs, runs_out[:-1])
    with pytest.raises(RuntimeError, match="Incomplete LME pilot runs.*missing 1"):
        step.summarize_lme10()

    # Verify stale/unversioned LME run is strictly rejected
    io.write_all(config.Paths("E2").runs, runs_out)
    bad_run = Run("E2", "full", "longmemeval", "lme-q1", None, "M1", None, success=0.0).__dict__
    io.append(config.Paths("E2").runs, bad_run)
    with pytest.raises(RuntimeError, match="outdated/missing component_versions"):
        step.summarize_lme10()

