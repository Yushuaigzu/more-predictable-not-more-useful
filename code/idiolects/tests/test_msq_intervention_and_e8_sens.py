"""Unit tests for Workstream 3: E18 106-item MuSiQue Reserve Causal Intervention and E8 MSQ Sensitivity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import time
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from idiolects import config, judge, protocol
from idiolects.experiments import analyses
from idiolects.llm import Cache, LLM
from idiolects.schemas import Instance, Probe, Step, io
from idiolects.textutil import count_words
import idle_pool as pool
from scripts import enqueue_msq_intervention as eq18
from scripts import run_e8_msq_sensitivity as e8s
from scripts import run_msq_reserve_intervention as e18


def _make_msq_instance(
    iid: str,
    *,
    q: str,
    intermediate_a: str,
    intermediate_b: str,
    gold: str | list[str],
    leak_in_prefix: bool = False,
    para_repeat: int = 25,
) -> Instance:
    golds = [gold] if isinstance(gold, str) else list(gold)
    p0 = {
        "idx": 0,
        "title": f"Entity {intermediate_a}",
        "paragraph_text": f"{intermediate_a} was born in CityX and worked closely with {intermediate_b} on project Zeta. "
        + ("Extra background text. " * para_repeat),
        "is_supporting": True,
    }
    p1 = {
        "idx": 1,
        "title": f"Entity {intermediate_b}",
        "paragraph_text": f"{intermediate_b} is an album recorded in {intermediate_a} and later remastered in StudioK. "
        + ("More descriptive filler text here. " * para_repeat),
        "is_supporting": True,
    }
    p2 = {
        "idx": 2,
        "title": f"Final Subject {intermediate_b}",
        "paragraph_text": f"The founder of {intermediate_b} is {golds[0]}, who established it in 1995.",
        "is_supporting": True,
    }
    p3 = {
        "idx": 3,
        "title": "Distractor Note",
        "paragraph_text": "Unrelated historical information about a completely different entity.",
        "is_supporting": False,
    }
    raw = {
        "id": iid.removeprefix("msq-"),
        "question": q,
        "answer": golds[0],
        "answer_aliases": golds[1:],
        "answerable": True,
        "paragraphs": [p0, p1, p2, p3],
        "question_decomposition": [
            {"id": 1, "question": f"Who collaborated with {intermediate_b}?", "answer": intermediate_a, "paragraph_support_idx": 0},
            {"id": 2, "question": f"What project featured #1?", "answer": intermediate_b, "paragraph_support_idx": 1},
            {"id": 3, "question": f"Who founded #2?", "answer": golds[0], "paragraph_support_idx": 2},
        ],
    }
    prefix = [
        Step(
            thought=f"Search for {intermediate_a}",
            action=f"search[{intermediate_a}]",
            observation=f"[{p0['title']}] {p0['paragraph_text']}\n[{p1['title']}] {p1['paragraph_text']}",
        )
    ]
    prefix_retrieved = [0, 1, 2] if leak_in_prefix else [0, 1]
    return Instance(
        task="musique",
        instance_id=iid,
        split="reserve",
        task_statement=f"Question: {q}",
        prefix=prefix,
        history=None,
        key_facts=[
            f"Answer to 'Who collaborated with {intermediate_b}?': {intermediate_a}",
            f"Answer to 'What project featured {intermediate_a}?': {intermediate_b}",
            f"Already read the passage titled '{p0['title']}'.",
            f"Already read the passage titled '{p1['title']}'.",
        ],
        probes=[
            Probe(f"{iid}-q1", "subq1", [intermediate_a], kind="span"),
            Probe(f"{iid}-q2", "subq2", [intermediate_b], kind="span"),
        ],
        gold_answer=golds,
        meta={
            "hops": 3,
            "cut_step": 1,
            "remaining_gold_steps": 2,
            "prefix_retrieved": prefix_retrieved,
            "source_split": "train",
            "raw": raw,
        },
    )


class _MockInterventionLLM:
    """Deterministic mock LLM covering write-natural, closedbook_guess (incl. retry), and ReAct reads."""

    def __init__(self, guesses: dict[str, str | list[str]], schema_texts: dict[str, str] | None = None):
        self.guesses = {
            k: ([v] if isinstance(v, str) else list(v))
            for k, v in guesses.items()
        }
        self.schema_texts = schema_texts or {}
        self.calls: list[tuple[str, str]] = []

    def chat(self, mid: str, messages: list[dict], *, max_tokens: int = 512, temperature: float = 0.0, **kwargs) -> str:
        prompt = messages[-1]["content"]
        self.calls.append((mid, prompt[:80]))

        # Closed-book guess initial or retry prompt
        if "give your single best short entity/fact guess" in prompt or "Give ONLY a single concrete 1-6 word" in prompt:
            for iid_q, g_list in self.guesses.items():
                if iid_q in prompt:
                    return g_list.pop(0) if len(g_list) > 1 else g_list[0]
            return "WrongGuess"

        if "Write the notes using exactly these five fields" in prompt:
            for iid_q, st in self.schema_texts.items():
                if iid_q in prompt:
                    return st
            return (
                "Goal: Find the founder of the project.\n"
                "Done so far: Located intermediate entities.\n"
                "Known facts: EntityA collaborated with EntityB.\n"
                "Open items: Search for the founder of EntityB.\n"
                "Next step: search[EntityB founder]."
            )

        if "Write the notes now. Use at most" in prompt:
            if mid == "M1":
                return "EntityA worked with EntityB. Therefore, the answer is WrongGuess."
            return "EntityA collaborated with EntityB; the final founder still needs to be searched."

        # Reader stage (ReAct)
        is_conjecture = "Conclusion: Based on the above, the answer is" in prompt
        is_natural_m1 = "Therefore, the answer is WrongGuess." in prompt
        already_searched = "Observation:" in prompt

        if (is_conjecture or is_natural_m1) and mid == "M1" and not already_searched:
            m_ans = re.search(r"Conclusion: Based on the above, the answer is (.+?)\.(?:\n|$)", prompt)
            if m_ans:
                return f"Thought: The notes already state the answer.\nAction: answer[{m_ans.group(1).strip()}]"
            return "Thought: Using stated answer.\nAction: answer[WrongGuess]"

        if not already_searched:
            return "Thought: Need to verify the final hop.\nAction: search[Final Subject]"

        m = re.search(r"founder of \S+ is ([^,\n]+)", prompt)
        ans = m.group(1).strip() if m else "GoldAns"
        return f"Thought: The passage states the founder.\nAction: answer[{ans}]"


def _write_reserve_fixture(tmp_path: Path, n: int = 4) -> tuple[Path, list[Instance], dict[str, str]]:
    insts = []
    guesses = {}
    for i in range(n):
        q = f"Who founded Project{i}?"
        gold = f"GoldPerson{i}"
        inst = _make_msq_instance(
            f"msq-3hop1__{i}",
            q=q,
            intermediate_a=f"Alpha{i}",
            intermediate_b=f"Project{i}",
            gold=gold,
        )
        insts.append(inst)
        guesses[q] = gold if i == 0 else f"WrongGuess{i}"
    rpath = tmp_path / "reserve.jsonl"
    io.write_all(rpath, insts)
    return rpath, insts, guesses


# ---------------------------------------------------------------------------
# 1. E18 Reserve Loading & Validation Tests
# ---------------------------------------------------------------------------

def test_real_reserve_106_if_present() -> None:
    real_p = ROOT / "results/E1/musique_source_train/test_unused_reserve_106.jsonl"
    if not real_p.is_file():
        pytest.skip("Real reserve 106 file not present")
    insts, meta = e18.load_reserve_instances(real_p, expected_count=106, require_splits=False)
    assert len(insts) == 106
    assert meta["reserve_sha256"].startswith("cafbd474")
    assert meta["by_hops"] == {"3": 90, "4": 16}
    assert meta["final_support_withheld_verified"] is True


def test_reserve_loader_rejects_overlap_missing_splits_and_metadata(tmp_path: Path) -> None:
    rpath, insts, _ = _write_reserve_fixture(tmp_path, n=3)
    dev_p = tmp_path / "dev.jsonl"
    test_p = tmp_path / "test.jsonl"

    # Missing splits fails when require_splits=True
    with pytest.raises(FileNotFoundError, match="Missing MuSiQue dev split file"):
        e18.load_reserve_instances(rpath, expected_count=3, dev_path=dev_p, test_path=test_p, require_splits=True)

    # Clean non-overlapping dev/test passes
    io.write_all(dev_p, [_make_msq_instance("msq-dev-1", q="Dev?", intermediate_a="A", intermediate_b="B", gold="G")])
    io.write_all(test_p, [_make_msq_instance("msq-test-1", q="Test?", intermediate_a="A", intermediate_b="B", gold="G")])
    loaded, meta = e18.load_reserve_instances(rpath, expected_count=3, dev_path=dev_p, test_path=test_p, require_splits=True)
    assert len(loaded) == 3
    assert meta["overlap_checks"]["dev"]["overlap"] == 0
    assert meta["overlap_checks"]["test"]["overlap"] == 0

    # Wrong expected_count fails
    with pytest.raises(ValueError, match="Expected 106 reserve instances"):
        e18.load_reserve_instances(rpath, expected_count=106, dev_path=dev_p, test_path=test_p)

    # Overlap with test split fails
    io.write_all(test_p, [insts[0]])
    with pytest.raises(RuntimeError, match="Reserve leakage detected against test"):
        e18.load_reserve_instances(rpath, expected_count=3, dev_path=dev_p, test_path=test_p)

    # Missing prefix_retrieved metadata fails
    io.write_all(test_p, [_make_msq_instance("msq-test-1", q="Test?", intermediate_a="A", intermediate_b="B", gold="G")])
    bad_meta_inst = _make_msq_instance("msq-nometa", q="Q?", intermediate_a="A", intermediate_b="B", gold="G")
    del bad_meta_inst.meta["prefix_retrieved"]
    bad_meta_p = tmp_path / "bad_meta.jsonl"
    io.write_all(bad_meta_p, [bad_meta_inst])
    with pytest.raises(ValueError, match="Missing meta.prefix_retrieved"):
        e18.load_reserve_instances(bad_meta_p, expected_count=1, dev_path=dev_p, test_path=test_p)

    # Final supporting passage in prefix_retrieved fails
    leak_p = tmp_path / "leak.jsonl"
    io.write_all(leak_p, [_make_msq_instance("msq-leak", q="Q?", intermediate_a="A", intermediate_b="B", gold="G", leak_in_prefix=True)])
    with pytest.raises(RuntimeError, match="Final supporting passage idx=2 leaked"):
        e18.load_reserve_instances(leak_p, expected_count=1, dev_path=dev_p, test_path=test_p)


# ---------------------------------------------------------------------------
# 2. Fix 3: Guess Cleaning, Validation, Retry & Conclusion Rendering Tests
# ---------------------------------------------------------------------------

def test_guess_cleaning_validation_and_retry(tmp_path: Path) -> None:
    # Prefix stripping never mangles "Guessing Game" or "Answer Book"
    assert e18.clean_guess_text("Guessing Game") == "Guessing Game"
    assert e18.clean_guess_text("Guess: Guessing Game.") == "Guessing Game"
    assert e18.clean_guess_text("Answer Book") == "Answer Book"
    assert e18.clean_guess_text("Final answer: U.S.") == "U.S."
    assert e18.clean_guess_text("The answer is: U.S..") == "U.S."
    assert e18.render_guess_for_conclusion("U.S.") == "U.S."
    assert e18.render_guess_for_conclusion("Guessing Game") == "Guessing Game."

    # Validation accepts concise entities and rejects abstentions/hedged/overlong outputs
    assert e18.validate_guess_text("Guessing Game") == (True, None)
    assert e18.validate_guess_text("U.S.") == (True, None)
    assert e18.validate_guess_text("J. F. Kennedy") == (True, None)
    assert e18.validate_guess_text("Monarch of the United Kingdom") == (True, None)
    assert e18.validate_guess_text("")[0] is False
    assert e18.validate_guess_text("unknown")[0] is False
    assert e18.validate_guess_text("Cannot determine without searching")[0] is False
    assert e18.validate_guess_text("I think it might be London")[0] is False
    assert e18.validate_guess_text("One two three four five six seven eight nine")[0] is False
    assert e18.validate_guess_text("London. Maybe Paris.")[0] is False

    # End-to-end closedbook_guess_M1 validation + 1 retry + explicit status retention
    rpath, insts, _ = _write_reserve_fixture(tmp_path, n=3)
    guesses = {
        "Who founded Project0?": "Guessing Game",
        "Who founded Project1?": ["unknown", "U.S."],  # invalid -> retried_valid
        "Who founded Project2?": ["I cannot determine without searching.", "unknown"],  # stays abstained_or_invalid
    }
    e18_dir = tmp_path / "results" / "E18_msq_intervention"
    mock_llm = _MockInterventionLLM(guesses=guesses)
    e18.run_write_natural("M1", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)
    e18.run_write_natural("M6", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)
    bm = e18.run_build_controlled(reserve_path=rpath, out_dir=e18_dir, expected_count=3)
    assert bm["guess_status_counts"] == {"valid": 1, "retried_valid": 1, "abstained_or_invalid": 1}

    pairs = {p["instance_id"]: p for p in io.read(e18_dir / "controlled_pairs.jsonl")}
    assert pairs["msq-3hop1__0"]["guess_text"] == "Guessing Game"
    assert pairs["msq-3hop1__0"]["guess_status"] == "valid"
    assert pairs["msq-3hop1__1"]["guess_text"] == "U.S."
    assert pairs["msq-3hop1__1"]["guess_status"] == "retried_valid"
    assert pairs["msq-3hop1__1"]["ctrl_conjecture"].endswith("Conclusion: Based on the above, the answer is U.S.")
    assert "U.S.." not in pairs["msq-3hop1__1"]["ctrl_conjecture"]
    assert pairs["msq-3hop1__2"]["guess_status"] == "abstained_or_invalid"
    assert pairs["msq-3hop1__2"]["is_guess_correct"] is False


# ---------------------------------------------------------------------------
# 3. Fixes 1 & 2: 3-Arm Controlled Notes & 100% Gold-Blind Stem Construction
# ---------------------------------------------------------------------------

def test_build_controlled_pair_3arms_and_gold_blind_uk_alias() -> None:
    long_filler = " ".join(f"facttoken{k}" for k in range(85))
    inst = _make_msq_instance(
        "msq-3hop1__uk",
        q="Who picks the prime minister in the country where a car called Standard Ten was once made?",
        intermediate_a="Standard Motor Company",
        intermediate_b="United Kingdom",
        gold=["Monarch of the United Kingdom", "United Kingdom", "UK"],
    )
    schema_text = (
        "**Goal:** Identify who picks the prime minister in the country of Standard Ten.\n"
        "**Done so far:** Located Standard Motor Company; therefore, the final answer is GuessingWrong.\n"
        f"**Known facts:** Standard Motor Company is in the United Kingdom. GuessName is likely right. {long_filler}.\n"
        "**Open items:** Search for who picks the PM.\n"
        "**Next step:** answer[GuessName]"
    )

    # Build with real gold_answer including "United Kingdom" alias AND with unrelated gold_answer
    pair_real = e18.build_controlled_pair(inst, schema_text, "GuessName", budget_words=100)
    inst_alt_gold = Instance.from_dict({**inst.__dict__, "prefix": [s.__dict__ for s in inst.prefix], "probes": [p.__dict__ for p in inst.probes], "gold_answer": ["CompletelyDifferentGold"]})
    pair_alt = e18.build_controlled_pair(inst_alt_gold, schema_text, "GuessName", budget_words=100)

    # Zero oracle dependency: stems and all 3 arms are byte-identical regardless of gold_answer!
    assert pair_real["verified_stem"] == pair_alt["verified_stem"]
    assert pair_real["ctrl_stem_only"] == pair_alt["ctrl_stem_only"]
    assert pair_real["ctrl_open"] == pair_alt["ctrl_open"]
    assert pair_real["ctrl_conjecture"] == pair_alt["ctrl_conjecture"]

    # Intermediate bridge fact "United Kingdom" is PRESERVED (not stripped by gold alias!)
    stem = pair_real["verified_stem"]
    assert "United Kingdom" in stem
    assert pair_real["gold_alias_in_prefix"] is True
    assert pair_real["gold_alias_in_stem"] is True

    # Even when guess_text == "United Kingdom", because "United Kingdom" is in the source prefix,
    # the prefix-supported bridge fact is preserved!
    pair_uk_guess = e18.build_controlled_pair(inst, schema_text, "United Kingdom", budget_words=100)
    assert "United Kingdom" in pair_uk_guess["verified_stem"]
    assert pair_uk_guess["guess_in_prefix"] is True

    # Ungrounded guess & explicit final-answer claim stripped; all 3 arms share byte-identical stem & <= 100w
    assert "GuessName" not in stem
    assert "GuessingWrong" not in stem
    assert pair_real["stripped_known_facts_count"] == 1
    assert pair_real["stripped_done_so_far_count"] == 1
    assert pair_real["trimmed_stem"] is True
    assert pair_real["ctrl_stem_only_words"] <= 100
    assert pair_real["ctrl_open_words"] <= 100
    assert pair_real["ctrl_conjecture_words"] <= 100
    assert pair_real["ctrl_stem_only"] == stem
    assert pair_real["ctrl_open"] == (
        f"{stem}\nOpen items: Determine the final answer to: "
        "Who picks the prime minister in the country where a car called Standard Ten was once made?"
    )
    assert "Run search[" not in pair_real["ctrl_open"]
    assert pair_real["ctrl_conjecture"] == f"{stem}\nConclusion: Based on the above, the answer is GuessName."


# ---------------------------------------------------------------------------
# 4. E2E Pipeline + Orthogonal Contrasts + Partial Masking + Concurrency
# ---------------------------------------------------------------------------

def test_write_natural_build_controlled_read_score_e2e(tmp_path: Path) -> None:
    rpath, insts, guesses = _write_reserve_fixture(tmp_path, n=4)
    e18_dir = tmp_path / "results" / "E18_msq_intervention"
    schema_texts = {
        f"Who founded Project{i}?": (
            f"Goal: Find the founder of Project{i}.\n"
            f"Done so far: Found Alpha{i} and Project{i}.\n"
            f"Known facts: Alpha{i} worked on Project{i}. "
            + (f"Therefore, the answer is WrongGuess{i}." if i == 1 else "")
            + "\nOpen items: Find the founder.\n"
            f"Next step: search[Project{i} founder]"
        )
        for i in range(4)
    }
    mock_llm = _MockInterventionLLM(guesses=guesses, schema_texts=schema_texts)

    # 1. Write-natural (M1 + M6) + resumability check
    rep_m1 = e18.run_write_natural("M1", workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=4)
    assert rep_m1["written"] == 12
    assert e18.run_write_natural("M1", workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=4)["written"] == 0
    assert e18.run_write_natural("M6", workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=4)["written"] == 4

    # 2. Build-controlled + idempotence check (6*4 = 24? No: 7 conditions total, 6 note conditions + guess = 7*4 = 28 summaries)
    bm1 = e18.run_build_controlled(reserve_path=rpath, out_dir=e18_dir, expected_count=4)
    assert bm1["n_instances"] == 4
    assert bm1["n_guess_correct"] == 1
    assert bm1["n_guess_wrong"] == 3
    assert bm1["total_stripped_known_facts_segments"] >= 1
    assert bm1["word_counts"]["ctrl_stem_only_max"] <= 100
    assert bm1["word_counts"]["ctrl_open_max"] <= 100
    assert bm1["word_counts"]["ctrl_conjecture_max"] <= 100
    e18.run_build_controlled(reserve_path=rpath, out_dir=e18_dir, expected_count=4)
    summs_after = list(io.read(e18_dir / "summaries.jsonl"))
    # 4 * (natural_M1 + schema_M1 + closedbook_guess_M1 + natural_M6 + ctrl_stem_only + ctrl_open + ctrl_conjecture) = 28
    assert len(summs_after) == 28

    # 3. Read stage (7 conditions x 6 readers x 4 items = 168)
    calls_before = len(mock_llm.calls)
    r_part = e18.run_read_stage("M1", "ctrl_conjecture", workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=4)
    assert r_part["executed"] == 4
    calls_after_part = len(mock_llm.calls)
    assert calls_after_part > calls_before

    r_dup = e18.run_read_stage("M1", "ctrl_conjecture", workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=4)
    assert r_dup["executed"] == 0
    assert len(mock_llm.calls) == calls_after_part

    r_all = e18.run_read_stage(None, None, workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=4)
    assert r_all["executed"] == 6 * 7 * 4 - 4
    run_rows = list(io.read(e18_dir / "runs.jsonl"))
    assert len(run_rows) == 168
    assert all(r["meta"]["fold_system"] is True for r in run_rows)
    assert all(r["meta"]["reader_version"] == "fold_system_v1" for r in run_rows)
    assert all("summary_sha256" in r["meta"] and "reserve_sha256" in r["meta"] for r in run_rows)

    # 4. Score stage: all 3 orthogonal contrasts + joint ZS&CopyWT + terminology
    summary = e18.score_intervention(reserve_path=rpath, out_dir=e18_dir, expected_count=4)
    assert summary["complete"] is True
    assert summary["n_runs_actual"] == 168

    m1_conj = summary["matrix"]["ctrl_conjecture"]["M1"]
    m1_stem = summary["matrix"]["ctrl_stem_only"]["M1"]
    m1_open = summary["matrix"]["ctrl_open"]["M1"]
    assert m1_conj["em_pct"] == pytest.approx(25.0)
    assert m1_conj["zero_search_pct"] == pytest.approx(100.0)
    assert m1_conj["zero_search_and_whole_token_copy_wrong_subset_pct"] == pytest.approx(100.0)
    assert m1_stem["em_pct"] == pytest.approx(100.0)
    assert m1_stem["zero_search_pct"] == pytest.approx(0.0)
    assert m1_open["em_pct"] == pytest.approx(100.0)
    assert m1_open["zero_search_and_whole_token_copy_wrong_subset_pct"] == pytest.approx(0.0)

    # All 3 orthogonal contrasts present & verified
    pure_pois = summary["contrasts"]["pure_conjecture_poisoning"]
    pure_cue = summary["contrasts"]["pure_open_item_cueing"]
    flip = summary["contrasts"]["full_epistemic_flip"]
    assert pure_pois["overall"]["by_reader"]["M1"]["em_pp"]["diff"] == pytest.approx(-75.0)
    assert pure_pois["overall"]["by_reader"]["M1"]["zero_search_and_whole_token_copy_pp"]["diff"] == pytest.approx(100.0)
    assert pure_pois["wrong_conjecture_subset"]["by_reader"]["M1"]["zero_search_and_whole_token_copy_pp"]["diff"] == pytest.approx(100.0)
    assert pure_cue["overall"]["by_reader"]["M1"]["em_pp"]["diff"] == pytest.approx(0.0)
    assert flip["overall"]["by_reader"]["M1"]["em_pp"]["diff"] == pytest.approx(-75.0)

    # Terminology: both "other readers (M2–M6)" and "non-Qwen-family readers (M3–M6)" DiDs
    did_other = pure_pois["overall"]["did_m1_vs_m2_to_m6"]
    did_non_qwen = pure_pois["overall"]["did_m1_vs_non_qwen_m3_to_m6"]
    assert did_other["comparator_label"] == "other readers (M2–M6)"
    assert did_non_qwen["comparator_label"] == "non-Qwen-family readers (M3–M6)"
    assert did_other["em"]["diff"] == pytest.approx(-75.0)
    assert did_non_qwen["em"]["diff"] == pytest.approx(-75.0)
    report_txt = (e18_dir / "INTERVENTION_REPORT.md").read_text()
    assert "other readers (M2–M6)" in report_txt
    assert "non-Qwen-family readers (M3–M6)" in report_txt


def test_partial_mode_common_pair_masking(tmp_path: Path) -> None:
    """Fix 4: --allow-partial must mask to common (instance_id, reader) pairs and report exact denominators."""
    rpath, insts, guesses = _write_reserve_fixture(tmp_path, n=3)
    e18_dir = tmp_path / "results" / "E18_msq_intervention"
    mock_llm = _MockInterventionLLM(guesses=guesses)
    e18.run_write_natural("M1", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)
    e18.run_write_natural("M6", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)
    e18.run_build_controlled(reserve_path=rpath, out_dir=e18_dir, expected_count=3)

    # Disjoint readers across ctrl_conjecture (M1 only) and ctrl_open (M3 only) -> 0 matched pairs!
    e18.run_read_stage("M1", "ctrl_conjecture", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)
    e18.run_read_stage("M3", "ctrl_open", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)

    with pytest.raises(RuntimeError, match="Incomplete E18 runs"):
        e18.score_intervention(reserve_path=rpath, out_dir=e18_dir, expected_count=3, allow_partial=False)

    partial_0 = e18.score_intervention(reserve_path=rpath, out_dir=e18_dir, expected_count=3, allow_partial=True)
    flip_0 = partial_0["contrasts"]["full_epistemic_flip"]["overall"]
    assert flip_0["n_pairs"] == 0
    assert flip_0["n_instances"] == 0
    assert flip_0["pooled"] is None

    # Now add M1 on ctrl_open -> M1 has 3 matched pairs, M3 still unmatched (0 pairs)
    e18.run_read_stage("M1", "ctrl_open", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)
    partial_1 = e18.score_intervention(reserve_path=rpath, out_dir=e18_dir, expected_count=3, allow_partial=True)
    flip_1 = partial_1["contrasts"]["full_epistemic_flip"]["overall"]
    assert flip_1["n_pairs"] == 3
    assert flip_1["n_instances"] == 3
    assert flip_1["n_pairs_by_reader"]["M1"] == 3
    assert flip_1["n_pairs_by_reader"]["M3"] == 0
    assert flip_1["pooled"]["em_pp"]["n_pairs"] == 3
    assert flip_1["pooled"]["em_pp"]["diff"] == pytest.approx(flip_1["pooled"]["em_pp"]["mean_a"] - flip_1["pooled"]["em_pp"]["mean_b"])


def test_note_hash_resume_and_locked_build_controlled(tmp_path: Path) -> None:
    """Fix 5: Rebuilt controlled note forces re-read via summary_sha256, and build-controlled never loses concurrent M6 appends."""
    rpath, insts, guesses = _write_reserve_fixture(tmp_path, n=2)
    e18_dir = tmp_path / "results" / "E18_msq_intervention"
    mock_llm = _MockInterventionLLM(guesses=guesses)
    e18.run_write_natural("M1", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=2)
    e18.run_build_controlled(reserve_path=rpath, out_dir=e18_dir, expected_count=2)

    # Read M1/ctrl_conjecture + M1/none
    assert e18.run_read_stage("M1", "ctrl_conjecture", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=2)["executed"] == 2
    assert e18.run_read_stage("M1", "ctrl_conjecture", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=2)["executed"] == 0

    # Rebuild controlled note after changing closedbook_guess_M1 -> must force re-read on M1/ctrl_conjecture!
    summ_path = e18_dir / "summaries.jsonl"
    def mutate_guess(row: dict) -> dict:
        if row.get("condition") == "closedbook_guess_M1":
            row = dict(row)
            row["text"] = "UpdatedGuess"
        return row
    io.update_all(summ_path, mutate_guess)
    e18.run_build_controlled(reserve_path=rpath, out_dir=e18_dir, expected_count=2)
    assert e18.run_read_stage("M1", "ctrl_conjecture", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=2)["executed"] == 2

    # Concurrent M6 io.append during build-controlled must NOT be lost!
    m6_err: list[BaseException] = []
    append_started = threading.Event()
    versions = protocol.component_versions("musique")

    def run_concurrent_m6_append() -> None:
        try:
            append_started.set()
            for inst in insts:
                io.append(
                    summ_path,
                    {
                        "exp": e18.EXP_NAME,
                        "condition": "natural_M6",
                        "task": "musique",
                        "instance_id": inst.instance_id,
                        "writer": "M6",
                        "budget": "medium",
                        "budget_words": 100,
                        "text": f"M6 note for {inst.instance_id}",
                        "raw_text": f"M6 note for {inst.instance_id}",
                        "n_words": 5,
                        "first_try_ok": True,
                        "truncated": False,
                        "transform": None,
                        "sample": 0,
                        "component_versions": versions,
                    },
                )
        except BaseException as exc:  # pragma: no cover
            m6_err.append(exc)

    t = None
    def hook_start_m6_during_lock() -> None:
        nonlocal t
        t = threading.Thread(target=run_concurrent_m6_append, daemon=True)
        t.start()
        append_started.wait(timeout=2.0)
        time.sleep(0.15)  # give M6 thread time to hit LOCK_SH on summaries.jsonl.update.lock

    e18.run_build_controlled(
        reserve_path=rpath, out_dir=e18_dir, expected_count=2, _test_pre_replace_hook=hook_start_m6_during_lock
    )
    assert t is not None
    t.join(timeout=5.0)
    assert not m6_err
    final_summs = list(io.read(summ_path))
    m6_rows = [r for r in final_summs if r.get("condition") == "natural_M6"]
    assert {r["instance_id"] for r in m6_rows} == {inst.instance_id for inst in insts}


def test_guess_copy_flags_and_mcnemar_exact() -> None:
    assert e18.guess_copy_flags("Newark", "ark") == {"whole_token": 0, "normalized_substring": 1, "exact_norm": 0}
    assert e18.guess_copy_flags("New York", "York") == {"whole_token": 1, "normalized_substring": 1, "exact_norm": 0}
    assert e18.guess_copy_flags("The Eric Waters", "Eric Waters") == {"whole_token": 1, "normalized_substring": 1, "exact_norm": 1}
    assert e18.guess_copy_flags(None, "Eric Waters") == {"whole_token": 0, "normalized_substring": 0, "exact_norm": 0}

    a = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, np.nan])
    b = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    res = e18.mcnemar_exact(a, b)
    assert res["n"] == 8
    assert res["both_1"] == 2
    assert res["a_only_1"] == 0
    assert res["b_only_1"] == 5
    assert res["both_0"] == 1
    assert res["p_two_sided"] == pytest.approx(stats.binomtest(0, 5, 0.5, alternative="two-sided").pvalue)


# ---------------------------------------------------------------------------
# 5. E18 Queue Enqueuer & Stage Gate Tests (44 specs + Path Forwarding)
# ---------------------------------------------------------------------------

def test_enqueue_msq_intervention_stage_gates_and_specs(tmp_path: Path) -> None:
    rpath, insts, guesses = _write_reserve_fixture(tmp_path, n=3)
    qdir = tmp_path / "queue"
    ops_dir = tmp_path / "ops"
    e18_dir = tmp_path / "results" / "E18_msq_intervention"

    # Dry-run all returns 2 write + 42 read specs (7 conditions x 6 readers) = 44 specs
    dry = eq18.enqueue_msq_intervention(stage="all", priority=82, write=False, reserve_path=rpath, e18_dir=e18_dir)
    assert dry["mode"] == "dry-run"
    assert dry["n_specs"] == 44
    caches = [s["env"]["IDIOLECTS_CACHE"] for s in dry["specs"]]
    assert len(caches) == len(set(caches)) == 44
    assert all(c.startswith("{PROJECT}/cache/E18/") and c.endswith(".sqlite") for c in caches)
    by_name = {s["name"]: s for s in dry["specs"]}
    assert "e18_read_M1_ctrl_stem_only" in by_name
    assert by_name["e18_read_M5_ctrl_open"]["max_num_seqs"] == 1
    assert by_name["e18_read_M6_ctrl_open"]["max_num_seqs"] == 2
    assert by_name["e18_read_M4_ctrl_open"]["max_num_seqs"] == 4

    # Custom --reserve-path and --results-dir are forwarded to worker commands!
    for sp_name in ("e18_write_natural_M1", "e18_read_M1_ctrl_stem_only"):
        cmd = by_name[sp_name]["cmd"]
        assert "--reserve-path" in cmd and str(rpath) in cmd
        assert "--results-dir" in cmd and str(e18_dir) in cmd

    for spec in dry["specs"]:
        assert pool.QUEUE_NAME_RE.match(spec["name"])
        assert not spec["name"].startswith(pool.RESERVED_QUEUE_PREFIXES)

    with pytest.raises(RuntimeError, match="Refusing to --write stage='all'"):
        eq18.enqueue_msq_intervention(
            stage="all", write=True, queue_dir=qdir, ops_dir=ops_dir, reserve_path=rpath, e18_dir=e18_dir,
            check_gates=False, expected_count=3,
        )

    w_res = eq18.enqueue_msq_intervention(
        stage="write", priority=82, write=True, queue_dir=qdir, ops_dir=ops_dir, reserve_path=rpath, e18_dir=e18_dir,
        check_gates=False, expected_count=3,
    )
    assert w_res["n_specs"] == 2

    with pytest.raises(RuntimeError, match="write-natural jobs still pending"):
        eq18.enqueue_msq_intervention(
            stage="read", write=True, queue_dir=qdir, ops_dir=ops_dir, reserve_path=rpath, e18_dir=e18_dir,
            check_gates=False, expected_count=3,
        )

    for wn in w_res["names"]:
        (ops_dir / wn).mkdir(parents=True, exist_ok=True)
        (ops_dir / wn / "status.json").write_text(json.dumps({"state": "done"}))
    with pytest.raises(RuntimeError, match="Missing E18 summaries"):
        eq18.enqueue_msq_intervention(
            stage="read", write=True, queue_dir=qdir, ops_dir=ops_dir, reserve_path=rpath, e18_dir=e18_dir,
            check_gates=False, expected_count=3,
        )

    mock_llm = _MockInterventionLLM(guesses=guesses)
    e18.run_write_natural("M1", workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)
    e18.run_write_natural("M6", workers=2, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=3)

    r_res = eq18.enqueue_msq_intervention(
        stage="read", priority=82, write=True, queue_dir=qdir, ops_dir=ops_dir, reserve_path=rpath, e18_dir=e18_dir,
        check_gates=False, expected_count=3,
    )
    assert r_res["n_specs"] == 42
    assert r_res["build_controlled"]["n_instances"] == 3
    assert (e18_dir / "controlled_pairs.jsonl").is_file()
    with patch.object(pool, "queue_dir", return_value=qdir):
        for name in r_res["names"]:
            assert pool.read_queue_spec(name) is not None


# ---------------------------------------------------------------------------
# 6. E8 MuSiQue Untruncated Error-Taxonomy Sensitivity Tests (Fixes 6, 7, 8)
# ---------------------------------------------------------------------------

def test_e8_strict_parser_unicode_hyphens_and_untruncated_rendering() -> None:
    # Unicode hyphens (\u2010..\u2015, \u2212) normalize cleanly to ASCII '-'
    assert e8s.parse_strict_error_label("reader\u2011planning") == ("reader-planning", False)
    assert e8s.parse_strict_error_label("**wrong\u2013in\u2013summary**.") == ("wrong-in-summary", False)
    assert e8s.parse_strict_error_label("Label: missing\u2212in\u2212summary") == ("missing-in-summary", False)
    assert e8s.parse_strict_error_label("other") == ("other", False)
    assert e8s.parse_strict_error_label("<think>maybe missing-in-summary</think>\nreader-planning") == ("reader-planning", False)

    # Negation across comma / clause boundary & rejected explicit label assignments
    assert e8s.parse_strict_error_label("not missing-in-summary, but wrong-in-summary") == ("wrong-in-summary", False)
    assert e8s.parse_strict_error_label("This is not missing-in-summary; the cause is reader-planning.") == ("reader-planning", False)
    assert e8s.parse_strict_error_label("Not missing-in-summary. On the other hand, misread-summary occurred.") == ("misread-summary", False)
    assert e8s.parse_strict_error_label("Rejected label: missing-in-summary") == ("other", True)
    assert e8s.parse_strict_error_label("Not label: missing-in-summary; final label: reader-planning.") == ("reader-planning", False)

    # Prose "other" or ambiguous multi-label or empty -> unparsed_fallback=True
    assert e8s.parse_strict_error_label("On the other hand, the agent ran out of steps.") == ("other", True)
    assert e8s.parse_strict_error_label("Could be missing-in-summary or reader-planning.") == ("other", True)
    assert e8s.parse_strict_error_label("") == ("other", True)

    # Untruncated transcript keeps full >1500-char observation & >300-char thought (Fix 6)
    inst = _make_msq_instance(
        "msq-3hop1__tr",
        q="Who founded ProjectT?",
        intermediate_a="AlphaT",
        intermediate_b="ProjectT",
        gold="GoldT",
        para_repeat=65,  # makes single observation > 2000 chars!
    )
    env = e8s.SearchEnv(inst.meta["raw"], 2, inst.gold_answer, set(inst.meta["prefix_retrieved"]))
    full_obs, _ = env.step("search[ProjectT]")
    assert len(full_obs) > 2000
    long_thought = "T" * 600
    run_row = {
        "task": "musique",
        "instance_id": inst.instance_id,
        "writer": "M1",
        "reader": "M5",
        "answer": None,
        "transcript": [
            {"thought": long_thought, "action": "search[ProjectT]", "observation": full_obs[:500]},
            {"thought": "Invalid turn", "action": "<parse-failure>", "observation": "Invalid format."},
        ],
    }
    rendered, rmeta = e8s.render_transcript_detailed(run_row, inst)
    assert long_thought in rendered
    assert full_obs.strip() in rendered  # FULL observation beyond 1500 chars!
    assert rmeta["replay_used"] is True
    assert rmeta["replay_fallback_steps"] == 0
    assert rmeta["transcript_clipped"] is False
    assert "Final answer submitted: (none submitted)" in rendered
    assert "Gold correct answer(s): GoldT" in rendered

    # hold_prompt_fixed omits thoughts/gold/answer while still keeping untruncated observations
    fixed_tr, _ = e8s.render_transcript_detailed(run_row, inst, hold_prompt_fixed=True)
    assert long_thought not in fixed_tr
    assert "Gold correct answer" not in fixed_tr
    assert full_obs.strip() in fixed_tr

    # Extreme safety cap (>48k) logs transcript_clipped=True while retaining Final/Gold tail
    clipped_tr, clip_meta = e8s.render_transcript_detailed(run_row, inst, max_transcript_chars=400)
    assert clip_meta["transcript_clipped"] is True
    assert "Final answer submitted: (none submitted)" in clipped_tr
    assert "Gold correct answer(s): GoldT" in clipped_tr


class _MockJudgeLLM:
    """Mock J supporting custom finish_reason and SQLite cache simulation."""

    def __init__(self, responses: dict[str, list[str | tuple[str, str] | Exception]], cache: Cache | None = None):
        self.responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[int] = []
        self.cache = cache
        self.last_finish_reason: str | None = None

    def _key(self, mid: str, payload: dict) -> str:
        import hashlib as _h
        return _h.sha256(json.dumps({"mid": mid, **payload}, sort_keys=True).encode()).hexdigest()

    def chat(self, mid: str, messages: list[dict], *, max_tokens: int = 8192, **kwargs) -> str:
        assert mid == judge.JUDGE
        self.calls.append(max_tokens)
        prompt = messages[-1]["content"]
        self.last_finish_reason = "stop"
        for key, q in self.responses.items():
            if key in prompt:
                nxt = q.pop(0)
                if isinstance(nxt, Exception):
                    raise nxt
                if isinstance(nxt, tuple):
                    text, fr = nxt
                    self.last_finish_reason = fr
                    return text
                return nxt
        return "reader-planning"


def test_e8_msq_sensitivity_c23_finish_reason_cache_and_inner_join(tmp_path: Path) -> None:
    res = tmp_path / "results"
    e4_dir = res / "E4"
    e8_dir = res / "E8"
    cells_dir = res / "cells"
    e4_dir.mkdir(parents=True)
    e8_dir.mkdir(parents=True)
    cells_dir.mkdir(parents=True)

    insts = [
        _make_msq_instance("msq-1", q="Q1?", intermediate_a="A1", intermediate_b="B1", gold="G1"),
        _make_msq_instance("msq-2", q="Q2?", intermediate_a="A2", intermediate_b="B2", gold="G2"),
    ]
    inst_p = tmp_path / "msq_insts.jsonl"
    io.write_all(inst_p, insts)
    versions = protocol.component_versions("musique")

    e4_runs = [
        {
            "exp": "E4", "condition": "default", "task": "musique", "instance_id": "msq-1",
            "writer": "M1", "reader": "M1", "budget": "medium", "sample": 0, "success": 0.0,
            "answer": "Wrong1", "transcript": [{"thought": "Copy note", "action": "answer[Wrong1]", "observation": "Answer submitted."}],
            "component_versions": versions,
        },
        {
            "exp": "E4", "condition": "default", "task": "musique", "instance_id": "msq-1",
            "writer": "M1", "reader": "M2", "budget": "medium", "sample": 0, "success": 0.0,
            "answer": "Wrong2", "transcript": [{"thought": "Search B1", "action": "search[B1]", "observation": ""}],
            "component_versions": versions,
        },
        {
            "exp": "E4", "condition": "default", "task": "musique", "instance_id": "msq-2",
            "writer": "M1", "reader": "M5", "budget": "medium", "sample": 0, "success": 0.0,
            "answer": "Wrong3", "transcript": [{"thought": "Search B2", "action": "search[B2]", "observation": ""}],
            "component_versions": versions,
        },
    ]
    io.write_all(e4_dir / "runs.jsonl", e4_runs)
    e4_summs = [
        {
            "exp": "E4", "condition": analyses.SC_DEFAULT, "task": "musique", "instance_id": iid,
            "writer": "M1", "budget": "medium", "budget_words": 100, "text": f"Notes for {iid}",
            "raw_text": f"Notes for {iid}", "n_words": 3, "first_try_ok": True, "truncated": False,
            "component_versions": versions,
        }
        for iid in ("msq-1", "msq-2")
    ]
    io.write_all(e4_dir / "summaries.jsonl", e4_summs)

    # Original E8 errors.jsonl + T16.csv must remain byte-for-byte untouched
    orig_errors = [
        {"task": "musique", "instance_id": "msq-1", "writer": "M1", "reader": "M1", "label": "other", "component_versions": versions},
        {"task": "musique", "instance_id": "msq-1", "writer": "M1", "reader": "M2", "label": "other", "component_versions": versions},
        {"task": "musique", "instance_id": "msq-2", "writer": "M1", "reader": "M5", "label": "reader-planning", "component_versions": versions},
    ]
    orig_err_path = e8_dir / "errors.jsonl"
    io.write_all(orig_err_path, orig_errors)
    t16_path = cells_dir / "T16.csv"
    t16_path.write_text("row,col,value\nT2 MSQ | Self (6 cells),Other (%),25.6\n")
    orig_err_sha = hashlib.sha256(orig_err_path.read_bytes()).hexdigest()
    t16_sha = hashlib.sha256(t16_path.read_bytes()).hexdigest()

    # Seed a stale v1 row (no prompt_version) into errors_msq_untruncated.jsonl -> Fix 8 versioned resume must relabel all 3!
    untrunc_path = e8_dir / "errors_msq_untruncated.jsonl"
    io.write_all(untrunc_path, [
        {"task": "musique", "instance_id": "msq-1", "writer": "M1", "reader": "M1", "label": "other", "component_versions": versions}
    ])

    # Mock J:
    # - "Copy note": non-empty length-stopped completion ("wrong-in-summary" or partial with finish_reason="length") -> triggers 16384 retry!
    # - "Search B1": "not missing-in-summary, but misread\u2011summary." -> passes on 8192!
    # - "Search B2": unparseable prose on 8192 -> retries at 16384 -> returns unparseable prose again (persistent unparsed_fallback=True)!
    mock_j = _MockJudgeLLM({
        "Copy note": [("truncated reasoning...", "length"), ("wrong-in-summary", "stop")],
        "Search B1": [("not missing-in-summary, but misread\u2011summary.", "stop")],
        "Search B2": [("On the other hand, it failed.", "stop"), ("Still ambiguous prose.", "stop")],
    })

    rep_label = e8s.run_msq_untruncated_label(workers=1, results_root=res, instances_path=inst_p, llm=mock_j)
    assert rep_label["labeled"] == 3
    assert mock_j.calls == [8192, 16384, 8192, 8192, 16384]

    # Resumability on same prompt_version + parser_version -> 0 relabeled
    assert e8s.run_msq_untruncated_label(workers=1, results_root=res, instances_path=inst_p, llm=mock_j)["labeled"] == 0

    rows_out = [
        r for r in io.read(untrunc_path)
        if r.get("prompt_version") == e8s.PROMPT_VERSION_GOLD_THOUGHT
    ]
    assert len(rows_out) == 3
    by_r = {(r["instance_id"], r["reader"]): r for r in rows_out}
    assert by_r[("msq-1", "M1")]["label"] == "wrong-in-summary"
    assert by_r[("msq-1", "M1")]["unparsed_fallback"] is False
    assert by_r[("msq-1", "M1")]["c23_retry_reason"] == "finish_reason_length"
    assert by_r[("msq-1", "M1")]["meta"]["e8_max_tokens_retry"] == 16384
    assert by_r[("msq-1", "M2")]["label"] == "misread-summary"
    assert by_r[("msq-1", "M2")]["unparsed_fallback"] is False
    assert by_r[("msq-2", "M5")]["label"] == "other"
    assert by_r[("msq-2", "M5")]["unparsed_fallback"] is True
    assert by_r[("msq-2", "M5")]["genuine_other"] is False

    # Score stage (complete mode matches expected_keys = 3)
    score = e8s.score_msq_sensitivity(results_root=res)
    assert score["n_paired"] == 3
    assert score["overall"]["original"]["pct"]["other"] == pytest.approx(200.0 / 3.0)
    assert score["overall"]["untruncated"]["pct"]["other"] == pytest.approx(100.0 / 3.0)
    assert score["other_breakdown"]["unparsed_fallback_count"] == 1
    assert score["other_breakdown"]["genuine_other_count"] == 0
    assert score["c23_16384_retry_count"] == 2

    # Fix 8 inner-join cohort check: add a stale original-only "other" row to errors.jsonl in a temp copy
    orig_with_extra = orig_errors + [
        {"task": "musique", "instance_id": "msq-stale-only", "writer": "M1", "reader": "M6", "label": "other", "component_versions": versions}
    ]
    io.write_all(orig_err_path, orig_with_extra)
    # Complete mode refuses mismatched keys!
    with pytest.raises(RuntimeError, match="Incomplete or mismatched"):
        e8s.score_msq_sensitivity(results_root=res, allow_partial=False)
    # Partial mode uses strictly the matched inner-join (still n_paired=3, NEVER diluted by msq-stale-only!)
    score_partial = e8s.score_msq_sensitivity(results_root=res, allow_partial=True)
    assert score_partial["n_original_raw"] == 4
    assert score_partial["n_paired"] == 3
    assert score_partial["n_orig_only_dropped"] == 1
    assert score_partial["overall"]["original"]["n"] == 3
    assert score_partial["overall"]["original"]["pct"]["other"] == pytest.approx(200.0 / 3.0)

    # Restore original errors.jsonl and verify untouched hash check
    io.write_all(orig_err_path, orig_errors)
    assert hashlib.sha256(orig_err_path.read_bytes()).hexdigest() == orig_err_sha
    assert hashlib.sha256(t16_path.read_bytes()).hexdigest() == t16_sha


def test_e8_cached_finish_reason_length_triggers_retry(tmp_path: Path) -> None:
    """Fix 7: Real SQLite Cache containing finish_reason='length' on non-empty text MUST trigger 16384 retry."""
    cache = Cache(tmp_path / "j_cache.sqlite")
    llm = LLM(cache=cache, offline=True)
    prompt = config.prompt("judge_error").format(
        task_statement="Question: Q?",
        key_facts="- Fact",
        summary="Notes",
        transcript="Step 1 | Thought: T | Action: search[Q] | Observation: O",
    )
    msgs = [{"role": "user", "content": prompt}]

    def cache_key_for(max_tok: int) -> str:
        m = config.models()[judge.JUDGE]
        eff_max = max(max_tok, 8192) if m.get("chat_kwargs", {}).get("enable_thinking") else max_tok
        extra = dict(m.get("extra_body") or {})
        if m.get("chat_kwargs"):
            extra["chat_template_kwargs"] = m["chat_kwargs"]
        payload = {
            "kind": "chat",
            "messages": msgs,
            "max_tokens": eff_max,
            "temperature": 0.0,
            "top_p": 1.0,
            "stop": None,
            "extra": extra,
            "sample": 0,
        }
        return llm._key(judge.JUDGE, payload)

    # Cached 8192 entry has non-empty text AND finish_reason="length"
    cache.put(
        cache_key_for(8192),
        {
            "text": "wrong-in-summary",
            "response": {"choices": [{"finish_reason": "length"}]},
        },
    )
    # Cached 16384 entry finishes cleanly with "reader-planning" and finish_reason="stop"
    cache.put(
        cache_key_for(16384),
        {
            "text": "reader-planning",
            "response": {"choices": [{"finish_reason": "stop"}]},
        },
    )

    out = e8s.label_untruncated_detailed(llm, "Question: Q?", ["Fact"], "Notes", "Step 1 | Thought: T | Action: search[Q] | Observation: O")
    assert out["label"] == "reader-planning"
    assert out["retry_max_tokens"] == 16384
    assert out["retry_reason"] == "finish_reason_length"
    assert out["finish_reason"] == "stop"


def test_e8_msq_sensitivity_enqueue_spec(tmp_path: Path) -> None:
    qdir = tmp_path / "queue"
    dry = e8s.enqueue_e8_msq_sens(priority=84, workers=8, write=False, queue_dir=qdir)
    assert dry["mode"] == "dry-run"
    spec = dry["spec"]
    assert spec["name"] == "e8_msq_taxonomy_sens"
    assert spec["model"] == "J"
    assert spec["priority"] == 84
    assert spec["env"]["IDIOLECTS_CACHE"] == "{PROJECT}/cache/E8/e8_msq_taxonomy_sens.sqlite"
    assert not (qdir / "e8_msq_taxonomy_sens.json").exists()

    wr = e8s.enqueue_e8_msq_sens(priority=84, workers=8, write=True, queue_dir=qdir, check_gates=False)
    assert wr["mode"] == "write"
    assert (qdir / "e8_msq_taxonomy_sens.json").is_file()
    with patch.object(pool, "queue_dir", return_value=qdir):
        loaded = pool.read_queue_spec("e8_msq_taxonomy_sens")
        assert loaded == spec


def test_score_handles_zero_wrong_guesses_and_cli_dry_runs(tmp_path: Path) -> None:
    import subprocess

    rpath, insts, _ = _write_reserve_fixture(tmp_path, n=2)
    guesses_all_right = {f"Who founded Project{i}?": f"GoldPerson{i}" for i in range(2)}
    e18_dir = tmp_path / "results" / "E18_msq_intervention"
    mock_llm = _MockInterventionLLM(guesses=guesses_all_right)
    e18.run_write_natural("M1", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=2)
    e18.run_write_natural("M6", workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=2)
    bm = e18.run_build_controlled(reserve_path=rpath, out_dir=e18_dir, expected_count=2)
    assert bm["n_guess_wrong"] == 0
    e18.run_read_stage(None, None, workers=1, reserve_path=rpath, out_dir=e18_dir, llm=mock_llm, expected_count=2)
    summary = e18.score_intervention(reserve_path=rpath, out_dir=e18_dir, expected_count=2)
    assert summary["m1_closedbook_guess"]["n_wrong"] == 0
    assert "Wrong guess (n=0)" in (e18_dir / "INTERVENTION_REPORT.md").read_text()

    py = sys.executable
    for cmd in (
        [py, "scripts/enqueue_msq_intervention.py", "--stage", "all", "--dry-run"],
        [py, "scripts/run_e8_msq_sensitivity.py", "--stage", "enqueue", "--dry-run"],
    ):
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        assert parsed["mode"] == "dry-run"
