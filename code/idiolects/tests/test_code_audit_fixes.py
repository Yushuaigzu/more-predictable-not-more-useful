"""Regression tests for code-audit fixes: C7 HR, A5 paraphrase, A7 T00/T17,
A8 pmap/completeness/E9 blinding/judge.claims, A9 glmm.R E11 rank, A10 split_list, A11 mediation."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idiolects import config, judge, metrics as mx, paraphrase, tables
from idiolects.experiments import analyses, cells, checks
from idiolects.schemas import Instance, Step, io
from idiolects.textutil import count_words, set_f1, split_list


# ---- C7: Handoff Retention ----------------------------------------------------------------------
def test_handoff_retention_rejects_nonpositive_denominator():
    S = np.array([[0.50, 0.60, 0.70], [0.65, 0.40, 0.80]])
    none = np.array([0.58, 0.20, 0.50])
    full = np.array([0.28, 0.20, 0.90])  # col 0 inverted (<0), col 1 equal (0), col 2 valid (>0)
    hr = mx.handoff_retention(S, none, full)
    assert np.all(np.isnan(hr[:, 0]))
    assert np.all(np.isnan(hr[:, 1]))
    assert hr[0, 2] == pytest.approx(0.5)
    assert hr[1, 2] == pytest.approx(0.75)

    info = mx.handoff_retention_summary(S, none, full, readers=["M1", "M3", "M5"])
    assert info["invalid_readers"] == ["M1", "M3"]
    assert info["n_invalid_readers"] == 2
    assert info["n_invalid_cells"] == 4
    assert info["n_valid_cells"] == 2
    assert info["median_reader_hr"] == pytest.approx(0.625)


def test_handoff_retention_median_reader_matches_plan():
    # Reproduce E2 ALFWorld Medium numbers: cell-median was 1.00, reader-median is 0.75.
    S = np.array([
        [0.700, 0.050, 0.383],
        [0.583, 0.033, 0.200],
        [0.517, 0.067, 0.217],
    ])
    none = np.array([0.517, 0.000, 0.117])
    full = np.array([0.633, 0.067, 0.167])
    info = mx.handoff_retention_summary(S, none, full, readers=["M1", "M3", "M5"])
    assert info["n_invalid_readers"] == 0
    assert info["per_reader_hr"]["M3"] == pytest.approx(0.7462686, rel=1e-2)
    assert 0.70 < info["median_reader_hr"] < 0.76


def test_e2_and_e3_cells_write_hr_and_bounds_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    pilot = config.model_group("pilot")
    matrix = config.model_group("matrix")

    # Minimal dev instances for E2
    for t in config.TASKS:
        insts = [
            Instance(task=t, instance_id=f"{t}-1", split="dev", task_statement="ts", prefix=[],
                     meta={"cut": "early", "hops": 3, "group": "Information extraction"})
        ]
        io.write_all(config.instances_path(t, "dev"), insts)

    e2_runs = []
    for t in config.TASKS:
        for r in pilot:
            # Make musique M1 inverted (Full=0 < None=1) to verify NA handling
            n_val = 1.0 if (t == "musique" and r == "M1") else 0.0
            f_val = 0.0 if (t == "musique" and r == "M1") else 1.0
            e2_runs.append({"exp": "E2", "condition": "none", "task": t, "instance_id": f"{t}-1",
                            "writer": None, "reader": r, "budget": None, "sample": 0, "success": n_val})
            e2_runs.append({"exp": "E2", "condition": "full", "task": t, "instance_id": f"{t}-1",
                            "writer": None, "reader": r, "budget": None, "sample": 0, "success": f_val})
            for w in pilot:
                e2_runs.append({"exp": "E2", "condition": "default", "task": t, "instance_id": f"{t}-1",
                                "writer": w, "reader": r, "budget": "medium", "sample": 0, "success": 0.5})
    io.write_all(config.Paths("E2").runs, e2_runs)
    io.write_all(config.Paths("E2").summaries, [])

    cells.E2()
    diag = json.loads((config.Paths("E2").dir / "hr_diagnostics.json").read_text())
    assert diag["musique"]["invalid_readers"] == ["M1"]
    assert diag["musique"]["n_invalid_cells"] == 3
    assert diag["musique"]["median_reader_hr"] == pytest.approx(0.5)
    t03 = tables.read_cells("T03")
    assert t03[("T2 MSQ", "Median HR at Medium")] == "0.50"

    # E3 bounds gate flags Full <= None
    e3_runs = []
    for t in config.TASKS:
        for r in matrix:
            inv = (t == "musique" and r == "M1")
            e3_runs.append({"exp": "E3", "condition": "none", "task": t, "instance_id": f"{t}-1",
                            "writer": None, "reader": r, "budget": None, "sample": 0, "success": 1.0 if inv else 0.2})
            e3_runs.append({"exp": "E3", "condition": "full", "task": t, "instance_id": f"{t}-1",
                            "writer": None, "reader": r, "budget": None, "sample": 0, "success": 0.2 if inv else 0.8})
    io.write_all(config.Paths("E3").runs, e3_runs)
    cells.E3()
    gate = json.loads((config.Paths("E3").dir / "bounds_gate.json").read_text())
    assert gate["all_full_gt_none"] is False
    assert gate["n_failures"] == 1
    assert gate["failures"][0]["reader"] == "M1" and gate["failures"][0]["task"] == "musique"


# ---- A7: T00/T17 separation & E2 parser diagnostic ---------------------------------------------
def test_t00_has_nine_e0_rows_and_t17_owns_kfr_validation():
    t00 = tables.SPECS["T00"]
    assert len(t00.rows) == 9
    assert {t00.row_key(r) for r in t00.rows} == set(checks.ROWS.values())
    t17 = tables.SPECS["T17"]
    assert analyses.T17_VAL_ROW in [t17.row_key(r) for r in t17.rows]
    md, _ = tables.render("T17", template=True)
    assert "Fact checker J vs human" in md


def test_parser_coverage_supports_e2_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    io.write_all(config.Paths("E2").runs, [
        {"task": "musique", "reader": "M3", "condition": "none", "transcript": [
            {"action": "search[a]"}, {"action": "answer[b]"}
        ]},
        {"task": "musique", "reader": "M3", "condition": "full", "transcript": [
            {"action": "search[x]"}, {"action": "<parse-failure>"}
        ]},
    ])
    cov = checks.parser_coverage(reader_exp="E2", include_source=False, by_condition=True)
    assert cov["M3/musique/none"] == {"turns": 2, "parsed": 2}
    assert cov["M3/musique/full"] == {"turns": 2, "parsed": 1}
    assert "S/musique/source" not in cov


# ---- A8 & E9 blinding: judge.claims, pmap failure propagation, blinding, 100-pair gate ----------
def test_judge_claims_handles_indented_bullets():
    class FakeJ:
        def chat(self, *a, **kw):
            return "  - First fact.\n\t- Second fact.\n-   \nNot a bullet\n- Third fact."
    assert judge.claims(FakeJ(), "notes") == ["First fact.", "Second fact.", "Third fact."]


def test_e8_e9_e12_fail_fast_on_pmap_exception(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    M = config.model_group("matrix")
    for t in config.TASKS:
        io.write_all(config.instances_path(t, "test"), [
            Instance(task=t, instance_id=f"{t}-1", split="test", task_statement="ts",
                     prefix=[Step("t", "a", "o")], history=[{"session_id": "1", "date": "2024", "turns": [{"role": "user", "content": "hi"}]}],
                     key_facts=["fact 1"], gold_answer=["ans"], meta={"question": "q?"})
        ])
    io.write_all(config.Paths("E4").summaries, [
        {"exp": "E4", "condition": analyses.SC_DEFAULT, "task": "alfworld", "instance_id": "alfworld-1",
         "writer": "M1", "budget": "medium", "text": "some notes"}
    ])
    io.write_all(config.Paths("E4").runs, [
        {"exp": "E4", "condition": "default", "task": "alfworld", "instance_id": "alfworld-1",
         "writer": "M1", "reader": "M1", "budget": "medium", "sample": 0, "success": 0.0, "transcript": []}
    ])

    class BoomLLM:
        def chat(self, *a, **kw):
            raise RuntimeError("boom")
        def prompt_logprobs(self, *a, **kw):
            raise RuntimeError("boom")

    monkeypatch.setattr(analyses, "LLM", BoomLLM)
    with pytest.raises(RuntimeError, match="E8 labels"):
        analyses.E8(stage="label", workers=2)
    with pytest.raises(RuntimeError, match="E9 content"):
        analyses.E9(stage="content", workers=2)
    with pytest.raises(RuntimeError, match="E12 logprobs"):
        analyses.E12(stage="logprobs", workers=2)


def test_e9_blinding_100_pair_gate_and_all6_writers_check(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    M = config.model_group("matrix")

    # Seed 20 test instances on alfworld + 1 each on other tasks
    for t in config.TASKS:
        n_inst = 20 if t == "alfworld" else 1
        io.write_all(config.instances_path(t, "test"), [
            Instance(task=t, instance_id=f"{t}-{i}", split="test", task_statement="ts",
                     prefix=[Step("t", "a", "o")],
                     history=[{"session_id": "1", "date": "2024", "turns": [{"role": "user", "content": "hi"}]}],
                     key_facts=["fact 1"], gold_answer=["ans"],
                     meta={"cut": "early", "hops": 3, "group": "Information extraction"})
            for i in range(n_inst)
        ])

    # Build complete E4 summaries & runs for all 6 writers/readers
    sm_rows, run_rows = [], []
    for t in config.TASKS:
        n_inst = 20 if t == "alfworld" else 1
        for i in range(n_inst):
            for w in M:
                sm_rows.append({"exp": "E4", "condition": analyses.SC_DEFAULT, "task": t,
                                "instance_id": f"{t}-{i}", "writer": w, "budget": "medium", "text": f"notes {w}"})
                for r in M:
                    run_rows.append({"exp": "E4", "condition": "default", "task": t, "instance_id": f"{t}-{i}",
                                     "writer": w, "reader": r, "budget": "medium", "sample": 0, "success": 1.0})
    io.write_all(config.Paths("E4").summaries, sm_rows)
    io.write_all(config.Paths("E4").runs, run_rows)

    class StubJudgeLLM:
        def chat(self, mid, messages, **kw):
            c = messages[-1]["content"]
            if "Split the NOTES" in c:
                return ""  # empty claims on non-empty notes -> hall must be None, not 0.0
            # Alternate yes/no by writer so judge labels have both classes (valid Cohen's kappa = 1.0)
            return "yes" if ("notes M1" in c or "notes M2" in c or "notes M3" in c) else "no"

    monkeypatch.setattr(analyses, "LLM", StubJudgeLLM)
    analyses.E9(stage="content", workers=2)

    # Check hall is None (not 0.0) when claims() returned empty on non-empty text
    cont_rows = list(io.read(config.RESULTS / "E9" / "content.jsonl"))
    assert all(r["hall"] is None for r in cont_rows)

    # Check human_facts.csv is blinded (no judge/writer columns) and key exists separately
    sheet = pd.read_csv(config.RESULTS / "E9" / "human_facts.csv")
    key = pd.read_csv(config.RESULTS / "E9" / "human_facts_key.csv")
    assert "judge" not in sheet.columns and "writer" not in sheet.columns
    assert list(sheet.columns) == ["item_id", "fact", "summary", "human"]
    assert len(sheet) == 100 and len(key) == 100

    # Partial human annotation (only 10 rows filled, even with perfect kappa=1.0) must NOT pass
    sheet.loc[:9, "human"] = key.loc[:9, "judge"].values
    sheet.to_csv(config.RESULTS / "E9" / "human_facts.csv", index=False)
    analyses.E9(stage="score")
    kappa_meta = json.loads((config.RESULTS / "E9" / "human_facts_kappa.json").read_text())
    assert kappa_meta["n"] == 10 and kappa_meta["kappa"] == pytest.approx(1.0) and kappa_meta["passed"] is False
    t17 = tables.read_cells("T17")
    assert "n=10/100, N" in t17[(analyses.T17_VAL_ROW, "KFR T1 ALF (%)")]
    assert not (config.RESULTS / "cells" / "T00.csv").exists()  # T00 never touched by E9

    # Full 100-row annotation with kappa=1.0 MUST pass
    sheet["human"] = key["judge"].values
    sheet.to_csv(config.RESULTS / "E9" / "human_facts.csv", index=False)
    analyses.E9(stage="score")
    kappa_meta = json.loads((config.RESULTS / "E9" / "human_facts_kappa.json").read_text())
    assert kappa_meta["n"] == 100 and kappa_meta["kappa"] == pytest.approx(1.0) and kappa_meta["passed"] is True
    t17 = tables.read_cells("T17")
    assert "n=100/100, Y" in t17[(analyses.T17_VAL_ROW, "KFR T1 ALF (%)")]

    # Unblinded legacy sheet (containing judge/writer columns) MUST be rejected
    unblinded = sheet.assign(judge=key["judge"].values)
    unblinded.to_csv(config.RESULTS / "E9" / "human_facts.csv", index=False)
    with pytest.raises(ValueError, match="blinded"):
        analyses.E9(stage="score")

    # Missing blinding key MUST be rejected (never fall back)
    sheet.to_csv(config.RESULTS / "E9" / "human_facts.csv", index=False)
    (config.RESULTS / "E9" / "human_facts_key.csv").unlink()
    with pytest.raises(RuntimeError, match="missing blinding key"):
        analyses.E9(stage="score")


# ---- A9: glmm.R E11 rank check -----------------------------------------------------------------
def test_glmm_e11_formula_is_full_rank():
    glmm_text = (config.ROOT / "analysis" / "glmm.R").read_text()
    assert "task:writer + task:reader" not in glmm_text
    assert "task * (writer + reader)" in glmm_text
    rscript = shutil.which("Rscript") or "/home/user/.local/share/machine-idiolects/r-env/bin/Rscript"
    if Path(rscript).exists():
        out = subprocess.check_output([
            rscript, "-e",
            "suppressPackageStartupMessages(library(data.table)); options(contrasts=c('contr.sum','contr.poly')); "
            "dt <- CJ(task=factor(c('a','b','c')), writer=factor(paste0('M',1:6)), reader=factor(paste0('M',1:6))); "
            "X <- model.matrix(~ task * (writer + reader), dt); cat(ncol(X), qr(X)$rank)"
        ], text=True).strip()
        ncols, rank = map(int, out.split())
        assert ncols == rank == 33


# ---- A10: split_list & set_f1 on MuSiQue titles ------------------------------------------------
def test_split_list_preserves_titles_with_and_digits_and_parens():
    gold = [
        "1969 Mexican Grand Prix",
        "Snow White and the Huntsman",
        "Green Lake (Chisago City, Minnesota)",
        "Richmond, Virginia",
        "And Then There Were None",
        "2,000-yard club",
        "Federal Food, Drug, and Cosmetic Act",
    ]
    comma_joined = ", ".join(gold)
    assert set_f1(split_list(comma_joined), gold) == pytest.approx(1.0)
    assert set_f1(split_list("\n".join(f"{i}. {t}" for i, t in enumerate(gold, 1))), gold) == pytest.approx(1.0)
    assert set_f1(split_list("; ".join(gold)), gold) == pytest.approx(1.0)
    assert set_f1(split_list("2,000-yard club"), ["2,000-yard club"]) == pytest.approx(1.0)
    assert set_f1(split_list("Federal Food, Drug, and Cosmetic Act"), ["Federal Food, Drug, and Cosmetic Act"]) == pytest.approx(1.0)
    assert set_f1(split_list("Judge Not; or The Woman of Mona Diggings"), ["Judge Not; or The Woman of Mona Diggings"]) == pytest.approx(1.0)
    # Reordered/broken fragments must NOT falsely match
    assert set_f1(split_list("Virginia, Richmond"), ["Richmond, Virginia"]) == pytest.approx(0.0)
    # ALFWorld comma-separated + 'and'-joined + bulleted lists all work
    assert split_list("fridge 1, countertop 1, and sinkbasin 1") == ["fridge 1", "countertop 1", "sinkbasin 1"]
    assert set_f1(split_list("drawer 1 and drawer 2"), ["drawer 1", "drawer 2"]) == pytest.approx(1.0)
    assert split_list("- drawer 1\n- drawer 2") == ["drawer 1", "drawer 2"]


# ---- A11: mediation.py respects IDIOLECTS_RESULTS ----------------------------------------------
def test_mediation_uses_config_results(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(config.ROOT))
    from analysis import mediation

    monkeypatch.setattr(config, "RESULTS", tmp_path / "custom_results")
    rows = []
    rng = np.random.default_rng(7)
    M = config.model_group("matrix")
    for t in config.TASKS:
        for i in range(25):
            for w in M:
                for r in M:
                    self_f = int(w == r)
                    xsur = -0.5 * self_f + rng.normal(0, 0.5)
                    succ = float(rng.random() < (0.6 if self_f else 0.4))
                    rows.append({"task": t, "instance_id": f"{t}-{i}", "writer": w, "reader": r,
                                 "self": self_f, "xsur": xsur, "success": succ})
    e12_dir = config.RESULTS / "E12"
    e12_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(e12_dir / "mediation_input.csv", index=False)
    mediation.main(n_boot=20, seed=13)
    t23 = tables.read_cells("T23")
    assert ("T1 ALF", "Total self effect (pp)") in t23


# ---- A5: paraphrase module C3 retry & truncation flagging --------------------------------------
def test_paraphrase_c3_retry_and_truncation():
    class ScriptedLLM:
        def __init__(self, replies):
            self.replies = list(replies)
            self.calls = []

        def chat(self, mid, messages, **kw):
            self.calls.append(messages)
            return self.replies.pop(0)

    # Case 1: within 1.10 tolerance on first try (budget=10 -> limit=11)
    llm1 = ScriptedLLM([" ".join(["w"] * 11)])
    text, raw, first_ok, trunc = paraphrase.paraphrase(llm1, "P1", "orig text", budget=10)
    assert first_ok is True and trunc is False and count_words(text) == 11 and len(llm1.calls) == 1

    # Case 2: over budget first try, fits on retry #2; retry stays bounded to 3 messages
    llm2 = ScriptedLLM([" ".join(["a"] * 15), " ".join(["b"] * 14), " ".join(["c"] * 10)])
    text, raw, first_ok, trunc = paraphrase.paraphrase(llm2, "P1", "orig text", budget=10)
    assert first_ok is False and trunc is False and count_words(text) == 10
    assert len(llm2.calls) == 3
    assert all(len(msgs) <= 3 for msgs in llm2.calls)
    assert count_words(raw) == 15

    # Case 3: still over budget after 2 retries -> hard truncate to budget & flag truncated=True
    llm3 = ScriptedLLM([" ".join(["a"] * 16), " ".join(["b"] * 15), " ".join(["c"] * 14)])
    text, raw, first_ok, trunc = paraphrase.paraphrase(llm3, "P1", "orig text", budget=10)
    assert first_ok is False and trunc is True and count_words(text) == 10 and len(llm3.calls) == 3


# ---- C4 cohort consistency in T12 (E6) & T14 (E7) ----------------------------------------------
def test_c4_lme_abs_excluded_in_e6_and_e7_t14_mean(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    M = config.model_group("matrix")
    for t in config.TASKS:
        ids = [f"{t}-1", f"{t}-2_abs"] if t == "longmemeval" else [f"{t}-1"]
        io.write_all(config.instances_path(t, "test"), [
            Instance(task=t, instance_id=iid, split="test", task_statement="ts", prefix=[],
                     meta={"cut": "early", "hops": 3, "group": "Abstention" if iid.endswith("_abs") else "Information extraction"})
            for iid in ids
        ])
    e3_rows, e4_rows, e7_rows = [], [], []
    for t in config.TASKS:
        ids = [f"{t}-1", f"{t}-2_abs"] if t == "longmemeval" else [f"{t}-1"]
        for iid in ids:
            for r in M:
                e3_rows.append({"exp": "E3", "condition": "none", "task": t, "instance_id": iid,
                                "writer": None, "reader": r, "budget": None, "sample": 0, "success": 0.0})
                e3_rows.append({"exp": "E3", "condition": "full", "task": t, "instance_id": iid,
                                "writer": None, "reader": r, "budget": None, "sample": 0, "success": 1.0})
                for w in M:
                    # Plant +100pp self-bump ONLY on non-_abs, and -100pp inverse bump on _abs
                    is_abs = iid.endswith("_abs")
                    val = float(w != r) if is_abs else float(w == r)
                    e4_rows.append({"exp": "E4", "condition": "default", "task": t, "instance_id": iid,
                                    "writer": w, "reader": r, "budget": "medium", "sample": 0, "success": val})
                    for b in ("tight", "loose"):
                        e7_rows.append({"exp": "E7", "condition": "default", "task": t, "instance_id": iid,
                                        "writer": w, "reader": r, "budget": b, "sample": 0, "success": val})
    io.write_all(config.Paths("E3").runs, e3_rows)
    io.write_all(config.Paths("E4").runs, e4_rows)
    io.write_all(config.Paths("E7").runs, e7_rows)

    analyses.E6()
    cells.E7()
    t14 = tables.read_cells("T14")
    # Every task has +100 pp self bump on non-_abs, so Mean Δ_self(r) must match +100.0 (not diluted by _abs!)
    for name in tables.MNAMES:
        assert t14[(name, "Δ_self(r) T3 LME (pp)")] == "+100.0"
        assert t14[(name, "Mean Δ_self(r) (pp)")] == "+100.0"


def test_c4_e12_zscore_and_e14_instance_id_pairing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    M = config.model_group("matrix")

    # E12: extreme _abs xsur outlier must NOT shift primary xsur_z standardization
    sm4, run4, xsur_rows = [], [], []
    for t in config.TASKS:
        ids = [f"{t}-1", f"{t}-2", f"{t}-3_abs"] if t == "longmemeval" else [f"{t}-1", f"{t}-2"]
        for iid in ids:
            for w in M:
                sm4.append({"exp": "E4", "condition": analyses.SC_DEFAULT, "task": t, "instance_id": iid,
                            "writer": w, "budget": "medium", "text": "x", "n_words": 999 if iid.endswith("_abs") else 50})
                for r in M:
                    run4.append({"exp": "E4", "condition": "default", "task": t, "instance_id": iid,
                                 "writer": w, "reader": r, "budget": "medium", "sample": 0,
                                 "success": 0.0 if iid.endswith("-1") else 1.0})
                    val = 10000.0 if iid.endswith("_abs") else (1.0 if w == r else 2.0)
                    xsur_rows.append({"task": t, "instance_id": iid, "writer": w, "reader": r, "xsur": val})
    io.write_all(config.Paths("E4").summaries, sm4)
    io.write_all(config.Paths("E4").runs, run4)
    io.write_all(config.RESULTS / "E12" / "xsur.jsonl", xsur_rows)

    analyses.E12(stage="score")
    med = pd.read_csv(config.Paths("E12").dir / "mediation_input.csv")
    assert not med["instance_id"].str.endswith("_abs").any()
    # Since primary xsur values are strictly {1.0, 2.0} (mean ~1.833, std ~0.373), self xsur_z must be strongly negative (~-2.2)
    assert med.loc[med["self"] == 1, "xsur"].mean() < -1.5

    # E14: subset arm (only "-2" instance, NOT "-1") must pair with E4's "-2" by instance_id (gain = 0.0 pp, not +100 pp!)
    sm10, run10, sm14, run14 = [], [], [], []
    for t in config.TASKS:
        iid = f"{t}-2"
        for w in M:
            sm10.append({"exp": "E10", "condition": "default|P1|S|words|t0.0", "task": t, "instance_id": iid,
                         "writer": w, "budget": "medium", "text": "x", "n_words": 50})
            for cond_s in ("stranger|-|S|words|t0.0", "schema|-|S|words|t0.0"):
                sm14.append({"exp": "E14", "condition": cond_s, "task": t, "instance_id": iid,
                             "writer": w, "budget": "medium", "text": "x", "n_words": 50})
            for r in M:
                run10.append({"exp": "E10", "condition": "para_P1", "task": t, "instance_id": iid,
                              "writer": w, "reader": r, "budget": "medium", "sample": 0, "success": 1.0})
                for cond_r in ("stranger", "schema"):
                    run14.append({"exp": "E14", "condition": cond_r, "task": t, "instance_id": iid,
                                  "writer": w, "reader": r, "budget": "medium", "sample": 0, "success": 1.0})
    io.write_all(config.Paths("E10").summaries, sm10)
    io.write_all(config.Paths("E10").runs, run10)
    io.write_all(config.Paths("E14").summaries, sm14)
    io.write_all(config.Paths("E14").runs, run14)
    cells.E14()
    t25 = tables.read_cells("T25")
    # Default words on LME must exclude _abs (50.0, not diluted by 999)
    assert t25[("T3 LME | Default", "Words (mean)")] == "50.0"
    # Paired gain on overlapping instance "-2" (both Default and Stranger = 1.0) must be +0.0 pp
    assert t25[("T3 LME | Stranger prompt", "Off-diagonal gain vs Default (pp) [95% CI]")].startswith("+0.0 ")

