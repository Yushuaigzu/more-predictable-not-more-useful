"""Unit tests for standalone Tier-2 queue generators and wrappers (E7, E10, E14, E17)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from idiolects import config, judge, protocol, run
from idiolects.experiments import analyses
from idiolects.schemas import Instance, Step, io
import idle_pool as pool
from scripts import (
    enqueue_e7,
    enqueue_e10,
    enqueue_e14,
    enqueue_e17,
    run_e7_seed,
    run_e10_paraphrase,
    run_e11_post_e10_safe,
    run_e17_seed,
    tier1_common,
    tier2_common,
)


def _fake_instance(task: str, iid: str) -> Instance:
    meta: dict = {}
    if task == "alfworld":
        meta = {"cut": "early"}
    elif task == "musique":
        meta = {"hops": 3}
    elif task == "longmemeval":
        meta = {
            "question": f"What happened in {iid}?",
            "question_type": "single-session-user",
            "abstention": False,
            "group": "Information extraction",
            "bounded_haystack": {"version": protocol.component_versions("longmemeval")["lme_variant"]},
        }
    history = (
        [{"date": "2023-05-01", "session_id": "s1", "turns": [{"role": "user", "content": f"Fact alpha for {iid}."}]}]
        if task == "longmemeval"
        else None
    )
    prefix = [] if task == "longmemeval" else [Step("think", "look", f"Observed fact alpha in {iid}.")]
    return Instance(
        task=task,
        split="test",
        instance_id=iid,
        task_statement=f"Solve {task} {iid}",
        prefix=prefix,
        history=history,
        gold_answer=["alpha"],
        key_facts=["fact alpha"],
        meta=meta,
    )


def _stamp_summary(
    exp: str,
    task: str,
    iid: str,
    writer: str,
    *,
    condition: str = "default|-|S|words|t0.0",
    budget: str = "medium",
    text: str | None = None,
    transform: str | None = None,
    first_try_ok: bool = True,
) -> dict:
    body = text if text is not None else f"{writer} notes for {task} {iid}: key entity alpha confirmed."
    return {
        "exp": exp,
        "condition": condition,
        "task": task,
        "instance_id": iid,
        "writer": writer,
        "budget": budget,
        "budget_words": config.budget_words(task, budget),
        "text": body,
        "raw_text": body,
        "n_words": len(body.split()),
        "first_try_ok": first_try_ok,
        "truncated": False,
        "transform": transform,
        "sample": 0,
        "component_versions": protocol.component_versions(task),
    }


def _stamp_run(
    exp: str,
    task: str,
    iid: str,
    writer: str | None,
    reader: str,
    *,
    condition: str = "default",
    budget: str | None = "medium",
    success: float | None = 1.0,
    stamp_lme_judge: bool = True,
) -> dict:
    meta: dict = {}
    if task == "longmemeval" and success is not None and stamp_lme_judge:
        meta["judge"] = judge.lme_fingerprint()
    return {
        "exp": exp,
        "condition": condition,
        "task": task,
        "instance_id": iid,
        "writer": writer,
        "reader": reader,
        "budget": budget,
        "sample": 0,
        "success": success,
        "answer": "alpha",
        "transcript": [{"action": "look", "observation": "ok"}],
        "meta": meta,
        "component_versions": protocol.component_versions(task),
    }


def _stamp_kfr(task: str, iid: str, writer: str, *, condition: str, kfr: float) -> dict:
    return {
        "condition": condition,
        "task": task,
        "instance_id": iid,
        "writer": writer,
        "budget": "medium",
        "fact_hits": [kfr >= 0.5],
        "kfr": kfr,
        "hall": 0.0,
        "n_claims": 1,
        "component_versions": protocol.component_versions(task),
    }


def _setup_synthetic_workspace(tmp_path: Path, monkeypatch, n_total: int = 4):
    """Populate frozen test instances, E3 bounds, and E4 summaries/runs for fast offline tests."""
    res = tmp_path / "results"
    inst_root = tmp_path / "instances"
    res.mkdir(parents=True)
    monkeypatch.setattr(config, "RESULTS", res)
    monkeypatch.setattr(tier1_common, "SERVER_RUNTIME_PATH", tmp_path / "nonexistent_runtime.json")

    by_task: dict[str, list[Instance]] = {}
    for t in config.TASKS:
        tdir = inst_root / t
        tdir.mkdir(parents=True)
        insts = [_fake_instance(t, f"{t[:3]}-{i:03d}") for i in range(n_total)]
        by_task[t] = insts
        p = tdir / "test.jsonl"
        p.write_text("\n".join(json.dumps(asdict(x)) for x in insts) + "\n")

    orig_inst_path = config.instances_path

    def fake_inst_path(task: str, split: str = "test") -> Path:
        if split == "test":
            return inst_root / task / "test.jsonl"
        return orig_inst_path(task, split)

    monkeypatch.setattr(config, "instances_path", fake_inst_path)

    matrix = config.model_group("matrix")

    # E3 bounds (Full > None for every reader on both test[:2] and full split)
    e3_dir = res / "E3"
    e3_dir.mkdir(parents=True)
    for t in config.TASKS:
        for idx, inst in enumerate(by_task[t]):
            for rd in matrix:
                io.append(
                    e3_dir / "runs.jsonl",
                    _stamp_run("E3", t, inst.instance_id, None, rd, condition="none", budget=None, success=0.0),
                )
                io.append(
                    e3_dir / "runs.jsonl",
                    _stamp_run("E3", t, inst.instance_id, None, rd, condition="full", budget=None, success=1.0),
                )

    # E4 Medium summaries & runs + manifests
    e4_dir = res / "E4"
    e4_dir.mkdir(parents=True)
    e4_cfg = run.exp_cfg("E4")
    for t in config.TASKS:
        protocol.guard("E4", e4_cfg, t, by_task[t], None)
        for idx, inst in enumerate(by_task[t]):
            for w in matrix:
                style_tok = {
                    "M1": "- bullet",
                    "M2": "Note:",
                    "M3": "1. item",
                    "M4": "Key: val",
                    "M5": "Summary --",
                    "M6": "Status;",
                }[w]
                io.append(
                    e4_dir / "summaries.jsonl",
                    _stamp_summary(
                        "E4",
                        t,
                        inst.instance_id,
                        w,
                        text=f"{style_tok} {w} found alpha in {t} item {idx}.",
                        first_try_ok=(w != "M3"),
                    ),
                )
                for rd in matrix:
                    ok = 1.0 if ((idx + matrix.index(w) + matrix.index(rd)) % 2 == 0) else 0.0
                    io.append(e4_dir / "runs.jsonl", _stamp_run("E4", t, inst.instance_id, w, rd, success=ok))

    return res, by_task


def test_validate_run_row_and_server_lme_fingerprint(tmp_path, monkeypatch):
    # Rejects stringified numeric success ("1.0"), bool, None, NaN
    base = _stamp_run("E7", "alfworld", "alf-000", "M1", "M1", success=1.0)
    assert tier2_common.validate_run_row(base) == (True, None)
    for bad_val in ("1.0", True, None, float("nan"), float("inf")):
        ok, _ = tier2_common.validate_run_row(dict(base, success=bad_val))
        assert ok is False

    # server_lme_fingerprint picks up J execution_id from server-runtime.json even when env var is unset
    rt = tmp_path / "server-runtime.json"
    rt.write_text(json.dumps({"J": {"execution_id": "vllm_0.10.2_server_J_test"}}) + "\n")
    monkeypatch.delenv("IDIOLECTS_MODEL_RUNTIME", raising=False)
    monkeypatch.setattr(tier1_common, "SERVER_RUNTIME_PATH", rt)
    fp_with_rt = tier2_common.server_lme_fingerprint()
    assert fp_with_rt["execution_id"] == "vllm_0.10.2_server_J_test"
    monkeypatch.setattr(tier1_common, "SERVER_RUNTIME_PATH", tmp_path / "missing.json")
    fp_without_rt = tier2_common.server_lme_fingerprint()
    assert fp_with_rt != fp_without_rt


def test_parse_n_items():
    assert tier2_common.parse_n_items("150") == 150
    assert tier2_common.parse_n_items(300) == 300
    assert tier2_common.parse_n_items("full") is None
    assert tier2_common.parse_n_items("ALL") is None
    assert tier2_common.parse_n_items("0") is None
    assert tier2_common.parse_n_items(0) is None
    assert tier2_common.parse_n_items(None) is None
    with pytest.raises(ValueError):
        tier2_common.parse_n_items(-5)
    with pytest.raises(ValueError):
        tier2_common.parse_n_items("-10")


def test_all_tier2_queue_specs_validate_against_idle_pool_c18_and_rule_r1(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)
    monkeypatch.setattr(tier1_common, "SERVER_RUNTIME_PATH", tmp_path / "no_runtime.json")

    e7_all = enqueue_e7.enqueue_e7(stage="all", n_items=150, write=False, queue_dir=qdir)
    e10_all = enqueue_e10.enqueue_e10(stage="all", n_items=150, write=False, queue_dir=qdir)
    e14_all = enqueue_e14.enqueue_e14(stage="all", n_items=150, write=False, queue_dir=qdir)
    e17_all = enqueue_e17.enqueue_e17(stage="all", write=False, queue_dir=qdir)

    # Dry-run writes zero files
    assert list(qdir.glob("*.json")) == []

    # Exact spec counts (including per-condition judge specs & E10 KFR shards)
    assert len(e7_all) == 18 + 93 + 1  # 112
    assert len(e10_all) == 2 + 6 + 18 + (93 * 2) + 2  # 214
    assert len(e14_all) == 36 + (93 * 2) + 2  # 224
    assert len(e17_all) == (93 * 2) + 2  # 188 (0 writes!)

    # Per-condition judge names never collide across split runs
    assert [s["name"] for s in enqueue_e10.build_e10_judge_specs()] == ["e10_judge_lme_para_P1", "e10_judge_lme_para_P2"]
    assert [s["name"] for s in enqueue_e14.build_e14_judge_specs()] == ["e14_judge_lme_stranger", "e14_judge_lme_schema"]
    assert [s["name"] for s in enqueue_e17.build_e17_judge_specs()] == ["e17_judge_lme_frame_self", "e17_judge_lme_frame_other"]

    # Det specs carry seq cap in name and omit done_file so replacement runs aren't masked
    det_specs = enqueue_e10.build_e10_det_specs(max_num_seqs_overrides={"P1": 4})
    assert [s["name"] for s in det_specs] == ["e10_det_P1_seq4", "e10_det_P2_seq8"]
    assert all("done_file" not in s and "done_key" not in s for s in det_specs)

    # P1-only fast path for E10
    e10_p1 = enqueue_e10.enqueue_e10(stage="all", conditions=("para_P1",), n_items=150, write=False, queue_dir=qdir)
    assert len(e10_p1) == 1 + 3 + 18 + 93 + 1

    # Full-split mode drops --limit on E7/E10/E14
    e7_full_writes = enqueue_e7.build_e7_write_specs(n_items=None)
    assert all("--limit" not in s["cmd"] for s in e7_full_writes)
    e7_150_writes = enqueue_e7.build_e7_write_specs(n_items=150)
    assert all("--limit" in s["cmd"] and "150" in s["cmd"] for s in e7_150_writes)
    assert all("--limit" not in s["cmd"] for s in e17_all)

    all_specs = e7_all + e10_all + e14_all + e17_all
    assert len(all_specs) == 738

    # Global Rule R1 check across all 738 Tier-2 specs combined
    tier1_common.assert_unique_caches(all_specs)

    # Every spec validates under idle_pool.read_queue_spec AND respects C18 (M4=4, M5=1, M6=2)
    for spec in all_specs:
        pool.write(qdir / f"{spec['name']}.json", spec)
        parsed = pool.read_queue_spec(spec["name"])
        assert parsed is not None, f"idle_pool rejected spec {spec['name']}"
        if spec["model"] == "M4":
            assert spec["max_num_seqs"] == 4
            assert "--workers" in spec["cmd"] and spec["cmd"][spec["cmd"].index("--workers") + 1] == "4"
        elif spec["model"] == "M5":
            assert spec["max_num_seqs"] == 1
            assert "--workers" in spec["cmd"] and spec["cmd"][spec["cmd"].index("--workers") + 1] == "1"
        elif spec["model"] == "M6":
            assert spec["max_num_seqs"] == 2
            assert "--workers" in spec["cmd"] and spec["cmd"][spec["cmd"].index("--workers") + 1] == "2"

    # Refusing --write with stage='all' across all 4 enqueue scripts
    for fn in (enqueue_e7.enqueue_e7, enqueue_e10.enqueue_e10, enqueue_e14.enqueue_e14, enqueue_e17.enqueue_e17):
        with pytest.raises(RuntimeError, match="stage='all'"):
            fn(stage="all", write=True, queue_dir=qdir)


def test_e7_medium_seed_cohort_alignment_and_strict_validation(tmp_path, monkeypatch):
    res, by_task = _setup_synthetic_workspace(tmp_path, monkeypatch, n_total=4)
    qdir = tmp_path / "queue"
    monkeypatch.setattr(enqueue_e7, "verify_release_gates", lambda: None)

    # Seed E7 Medium reference at n_items=2
    rep = run_e7_seed.seed_e7_medium_from_e4(n_items=2)
    assert rep["summaries_seeded"] == 3 * 2 * 6
    assert rep["runs_seeded"] == 3 * 2 * 36
    assert not (res / "E7" / "runs.jsonl").exists()
    assert not (res / "E7" / "summaries.jsonl").exists()

    # Read gate refuses before E7 Tight+Loose summaries exist
    with pytest.raises(RuntimeError, match="Missing E7 summaries"):
        enqueue_e7.enqueue_e7(stage="read", n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)

    # Populate E7 Tight+Loose summaries & runs for test[:2] (LME unjudged initially)
    matrix = config.model_group("matrix")
    e7_cfg = run.exp_cfg("E7")
    for t in config.TASKS:
        sub = by_task[t][:2]
        protocol.guard("E7", e7_cfg, t, sub, 2)
        for inst in sub:
            for b in ("tight", "loose"):
                for w in matrix:
                    io.append(res / "E7" / "summaries.jsonl", _stamp_summary("E7", t, inst.instance_id, w, budget=b))
                    for rd in matrix:
                        ok = None if t == "longmemeval" else 1.0
                        io.append(res / "E7" / "runs.jsonl", _stamp_run("E7", t, inst.instance_id, w, rd, budget=b, success=ok))

    written_read = enqueue_e7.enqueue_e7(stage="read", n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert len(written_read) == 93
    written_judge = enqueue_e7.enqueue_e7(stage="judge", n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert len(written_judge) == 1

    # Rejects unjudged LME runs
    with pytest.raises(RuntimeError, match="unjudged_or_non_numeric"):
        run_e7_seed.score_e7_paired(n_items=2)

    # Rejects LME judged WITHOUT judge fingerprint!
    no_fp = []
    for row in io.read(res / "E7" / "runs.jsonl"):
        if row["success"] is None:
            row["success"] = 1.0
        no_fp.append(row)
    (res / "E7" / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in no_fp) + "\n")
    with pytest.raises(RuntimeError, match="outdated_or_missing_lme_judge_fingerprint"):
        run_e7_seed.score_e7_paired(n_items=2)

    # Rejects NaN success!
    fp = judge.lme_fingerprint()
    nan_rows = []
    for i, row in enumerate(no_fp):
        if row["task"] == "longmemeval":
            row["meta"] = dict(row.get("meta") or {}, judge=fp)
        if i == 0:
            row = dict(row, success=float("nan"))
        nan_rows.append(row)
    (res / "E7" / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in nan_rows) + "\n")
    with pytest.raises(RuntimeError, match="non_finite_success"):
        run_e7_seed.score_e7_paired(n_items=2)

    # Fix row 0 -> valid finite runs with LME judge fingerprint
    nan_rows[0] = dict(nan_rows[0], success=1.0)
    (res / "E7" / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in nan_rows) + "\n")

    # Duplicate row in medium_from_e4_runs.jsonl is caught!
    med_path = res / "E7" / "medium_from_e4_runs.jsonl"
    orig_med_text = med_path.read_text()
    first_line = orig_med_text.splitlines()[0]
    med_path.write_text(orig_med_text + first_line + "\n")
    with pytest.raises(RuntimeError, match="Duplicate run keys"):
        run_e7_seed.score_e7_paired(n_items=2)
    med_path.write_text(orig_med_text)

    # Clean paired score succeeds with strict cohort alignment (n=2, NOT n=4!)
    score_rep = run_e7_seed.score_e7_paired(n_items=2)
    assert score_rep["glmm_rows"] == 3 * 3 * 2 * 36
    assert score_rep["cohort_counts"] == {"alfworld": 2, "musique": 2, "longmemeval": 2}
    glmm_df = pd.read_csv(res / "E7" / "glmm_input.csv")
    assert len(glmm_df) == 648
    assert sorted(glmm_df["budget"].unique()) == ["loose", "medium", "tight"]
    # T15 Instances column reflects the exact n=2 cohort matching glmm_input.csv!
    t15_df = pd.read_csv(res / "cells" / "T15.csv")
    inst_vals = set(t15_df[t15_df["col"] == "Instances"]["value"].astype(str))
    assert inst_vals == {"2"}
    assert (res / "cells" / "T13.csv").is_file()
    assert (res / "cells" / "T14.csv").is_file()


def test_e10_strict_det_single_model_paraphrase_kfr_gate_and_e11_safe(tmp_path, monkeypatch):
    res, by_task = _setup_synthetic_workspace(tmp_path, monkeypatch, n_total=4)
    qdir = tmp_path / "queue"
    monkeypatch.setattr(enqueue_e10, "verify_release_gates", lambda: None)

    # Write gate refuses before E0 det passes
    with pytest.raises(RuntimeError, match="Missing determinism check"):
        enqueue_e10.enqueue_e10(stage="write", conditions=("para_P1",), n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)

    # Mock LLM for determinism check (200/200 identical)
    class DetLLM:
        def __init__(self, cache=None):
            pass

        def chat(self, model, messages, **kwargs):
            return f"det-{model}-{messages[0]['content'][:20]}"

    monkeypatch.setattr(tier2_common, "LLM", DetLLM)
    det_rec = run_e10_paraphrase.run_e10_determinism("P1", workers=2, max_num_seqs=4)
    assert det_rec["passed"] is True
    assert det_rec["max_num_seqs"] == 4

    det_path = res / "E0" / "model_P1_det.json"
    # Rejects missing/None max_num_seqs
    bad_det = dict(det_rec, max_num_seqs=None)
    det_path.write_text(json.dumps(bad_det) + "\n")
    with pytest.raises(RuntimeError, match="missing positive integer max_num_seqs"):
        tier2_common.verify_model_det_passed(("P1",), results_dir=res)

    # Rejects mismatched execution_id
    bad_exec = dict(det_rec, execution_id="stale_exec_v0")
    det_path.write_text(json.dumps(bad_exec) + "\n")
    with pytest.raises(RuntimeError, match="execution_id mismatch"):
        tier2_common.verify_model_det_passed(("P1",), results_dir=res)

    # Restore valid det_rec
    det_path.write_text(json.dumps(det_rec) + "\n")

    # Write gate refuses if spec max_num_seqs (8) > verified det max_num_seqs (4)
    with pytest.raises(RuntimeError, match="verified det max_num_seqs=4"):
        enqueue_e10.enqueue_e10(stage="write", conditions=("para_P1",), n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)

    # Passes when override matches det max_num_seqs=4
    w_specs = enqueue_e10.enqueue_e10(
        stage="write",
        conditions=("para_P1",),
        n_items=2,
        write=True,
        queue_dir=qdir,
        results_dir=res,
        check_ops=False,
        max_num_seqs_overrides={"P1": 4},
    )
    assert len(w_specs) == 3

    # Single-model paraphrase shard: verify ONLY P1 is called & first_try_ok preserves E4 source!
    seen_models: set[str] = set()

    class ParaLLM:
        def chat(self, model, messages, **kwargs):
            seen_models.add(model)
            return f"Neutral rewrite of notes by {model}: alpha fact preserved."

    monkeypatch.setattr(run_e10_paraphrase, "LLM", ParaLLM)
    for t in config.TASKS:
        rep = run_e10_paraphrase.run_e10_paraphrase_shard("P1", t, n_items=2, workers=2)
        assert rep["newly_written"] == 2 * 6
        rep2 = run_e10_paraphrase.run_e10_paraphrase_shard("P1", t, n_items=2, workers=2)
        assert rep2["newly_written"] == 0
        run._guard_task("E10", None, run.exp_cfg("E10"), t, limit=2)

    assert seen_models == {"P1"}
    e10_summs = list(io.read(res / "E10" / "summaries.jsonl"))
    # M3 had first_try_ok=False in E4; preserved cleanly per writer.py:172
    assert all(r["first_try_ok"] is False for r in e10_summs if r["writer"] == "M3")
    assert all(r["first_try_ok"] is True for r in e10_summs if r["writer"] != "M3")

    # KFR and Read gates pass for para_P1, and every KFR spec uses `--stage content` matching run_e9_shard.py
    kfr_specs = enqueue_e10.enqueue_e10(stage="kfr", conditions=("para_P1",), n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert len(kfr_specs) == 18
    for s in kfr_specs:
        assert s["cmd"][:5] == ["$PYTHON", "-u", "scripts/run_e9_shard.py", "--stage", "content"]
        assert s["cmd"][-2:] == ["--exps", "E10"]
    r_specs = enqueue_e10.enqueue_e10(stage="read", conditions=("para_P1",), n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert len(r_specs) == 93

    # Populate E10 para_P1 runs + per-condition judge gate
    matrix = config.model_group("matrix")
    for t in config.TASKS:
        for inst in by_task[t][:2]:
            for w in matrix:
                for rd in matrix:
                    io.append(res / "E10" / "runs.jsonl", _stamp_run("E10", t, inst.instance_id, w, rd, condition="para_P1", success=1.0))

    j_specs = enqueue_e10.enqueue_e10(stage="judge", conditions=("para_P1",), n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert [s["name"] for s in j_specs] == ["e10_judge_lme_para_P1"]

    # Populate E9 KFR with 10 pp drop -> prereg within +/-3 pp gate FAILS BEFORE writing T19.csv!
    e9_path = res / "E9" / "content.jsonl"
    e9_path.parent.mkdir(parents=True, exist_ok=True)
    for t in config.TASKS:
        for inst in by_task[t][:2]:
            for w in matrix:
                io.append(e9_path, _stamp_kfr(t, inst.instance_id, w, condition="default|-|S|words|t0.0", kfr=1.0))
                io.append(e9_path, _stamp_kfr(t, inst.instance_id, w, condition="default|P1|S|words|t0.0", kfr=0.90))
    with pytest.raises(RuntimeError, match="E10 KFR gate FAILED"):
        run_e10_paraphrase.score_e10_paired(conditions=("para_P1",), n_items=2, enforce_kfr_gate=True)
    assert not (res / "cells" / "T19.csv").exists()  # failed BEFORE mutating T19!

    # Two-sided check: +5 pp increase (> 3 pp) ALSO fails KFR gate!
    up_kfr = []
    for row in io.read(e9_path):
        if row["condition"] == "default|-|S|words|t0.0":
            row["kfr"] = 0.90
        elif row["condition"] == "default|P1|S|words|t0.0":
            row["kfr"] = 0.95
        up_kfr.append(row)
    e9_path.write_text("\n".join(json.dumps(r) for r in up_kfr) + "\n")
    with pytest.raises(RuntimeError, match="E10 KFR gate FAILED"):
        run_e10_paraphrase.score_e10_paired(conditions=("para_P1",), n_items=2, enforce_kfr_gate=True)
    assert not (res / "cells" / "T19.csv").exists()

    # Fix KFR to within +/-2 pp (0.90 vs 0.92), with one kfr=None item handled cleanly (matching run_e9_shard.py)
    fixed_kfr = []
    for idx, row in enumerate(io.read(e9_path)):
        if row["condition"] == "default|P1|S|words|t0.0":
            row["kfr"] = 0.92
        if idx == 0:
            row["kfr"] = None
        fixed_kfr.append(row)
    e9_path.write_text("\n".join(json.dumps(r) for r in fixed_kfr) + "\n")

    # Duplicate E9 content key is rejected rather than masking missing keys
    dup_line = e9_path.read_text().splitlines()[0]
    e9_path.write_text(e9_path.read_text() + dup_line + "\n")
    with pytest.raises(RuntimeError, match="Duplicate E9 content key"):
        run_e10_paraphrase.check_e10_kfr_gate(conditions=("para_P1",), n_items=2, results_dir=res)
    e9_path.write_text("\n".join(json.dumps(r) for r in fixed_kfr) + "\n")

    srep = run_e10_paraphrase.score_e10_paired(conditions=("para_P1",), n_items=2, enforce_kfr_gate=True)
    assert srep["kfr_gate"]["all_passed"] is True
    t19_df = pd.read_csv(res / "cells" / "T19.csv")
    t19_rows = set(t19_df["row"])
    assert "T1 ALF | Original" in t19_rows
    assert "T1 ALF | Paraphrased by P1" in t19_rows
    assert "T1 ALF | Paraphrased by P2" not in t19_rows  # absent arm skipped!

    # Verify upstream analyses.E11 handles para["transform"] cleanly and matches run_e11_post_e10_safe
    mock_cv = lambda texts, labels, groups, test_texts=None: (
        {
            "accuracy": 0.5,
            "macro_f1": 0.5,
            "recall": {m: 0.5 for m in matrix},
            "confused": "M1/M2",
            "extra": {k: {"accuracy": 0.25} for k in (test_texts or {})},
        },
        None,
    )
    monkeypatch.setattr(run_e11_post_e10_safe.attribution, "char_ngram_cv", mock_cv)
    analyses.E11(stage="ngram")
    upstream_attr = json.loads((res / "E11" / "attribution_by_condition.json").read_text())
    assert upstream_attr["alfworld|default|P1|S|words|t0.0"] == 0.25
    analyses.E11(stage="style")
    t21_upstream = pd.read_csv(res / "cells" / "T21.csv")
    assert "P1 paraphrases (reference)" in set(t21_upstream["row"])

    safe_rep = run_e11_post_e10_safe.run_e11_post_e10_safe(stage="all")
    assert safe_rep["p1_style_rows"] == 3 * 2 * 6
    attr_json = json.loads((res / "E11" / "attribution_by_condition.json").read_text())
    assert attr_json == upstream_attr
    t21_df = pd.read_csv(res / "cells" / "T21.csv")
    assert "P1 paraphrases (reference)" in set(t21_df["row"])
    assert dict(zip(zip(t21_df["row"], t21_df["col"]), t21_df["value"])) == dict(
        zip(zip(t21_upstream["row"], t21_upstream["col"]), t21_upstream["value"])
    )


def test_e14_strict_cohort_verification_and_paired_t25(tmp_path, monkeypatch):
    res, by_task = _setup_synthetic_workspace(tmp_path, monkeypatch, n_total=4)
    qdir = tmp_path / "queue"
    monkeypatch.setattr(enqueue_e14, "verify_release_gates", lambda: None)

    with pytest.raises(RuntimeError, match="Missing E14 summaries"):
        enqueue_e14.enqueue_e14(stage="read", n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)

    matrix = config.model_group("matrix")
    e14_cfg = run.exp_cfg("E14")
    for t in config.TASKS:
        sub = by_task[t][:2]
        protocol.guard("E14", e14_cfg, t, sub, 2)
        for inst in sub:
            for cond, scond in (("stranger", "stranger|-|S|words|t0.0"), ("schema", "schema|-|S|words|t0.0")):
                for w in matrix:
                    io.append(res / "E14" / "summaries.jsonl", _stamp_summary("E14", t, inst.instance_id, w, condition=scond))
                    for rd in matrix:
                        io.append(res / "E14" / "runs.jsonl", _stamp_run("E14", t, inst.instance_id, w, rd, condition=cond, success=1.0))

    r_specs = enqueue_e14.enqueue_e14(stage="read", n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert len(r_specs) == 186
    j_specs = enqueue_e14.enqueue_e14(stage="judge", n_items=2, write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert [s["name"] for s in j_specs] == ["e14_judge_lme_stranger", "e14_judge_lme_schema"]

    # Populate E10/para_P1 with EXTRA item (3 items instead of 2) -> rejected for cohort mismatch!
    for t in config.TASKS:
        for inst in by_task[t][:3]:
            for w in matrix:
                io.append(res / "E10" / "summaries.jsonl", _stamp_summary("E10", t, inst.instance_id, w, condition="default|P1|S|words|t0.0", transform="P1"))
                for rd in matrix:
                    io.append(res / "E10" / "runs.jsonl", _stamp_run("E10", t, inst.instance_id, w, rd, condition="para_P1", success=1.0))

    with pytest.raises(RuntimeError, match="Mismatched E10/para_P1 cohort"):
        enqueue_e14.verify_e14_complete(n_items=2, require_e10_p1=True, results_dir=res)

    # Restrict E10/para_P1 to exact test[:2] -> verify_e14_complete & score_e14_paired pass cleanly!
    keep2 = {inst.instance_id for t in config.TASKS for inst in by_task[t][:2]}
    for fname in ("summaries.jsonl", "runs.jsonl"):
        p = res / "E10" / fname
        kept = [r for r in io.read(p) if r["instance_id"] in keep2]
        p.write_text("\n".join(json.dumps(r) for r in kept) + "\n")

    vrep = enqueue_e14.verify_e14_complete(n_items=2, require_e10_p1=True, results_dir=res)
    assert vrep["e4_default_paired_verified"] == 3 * 2 * 36
    assert vrep["e14_runs_verified"] == 2 * 3 * 2 * 36
    assert vrep["e10_para_P1_runs_verified"] == 3 * 2 * 36

    t25_rep = enqueue_e14.score_e14_paired(n_items=2, require_e10_p1=True, results_dir=res)
    assert t25_rep["arms"] == ["Default", "Stranger prompt", "Neutral rewrite (P1)", "Schema"]
    t25_df = pd.read_csv(res / "cells" / "T25.csv")
    assert "T1 ALF | Stranger prompt" in set(t25_df["row"])
    assert "T1 ALF | Neutral rewrite (P1)" in set(t25_df["row"])
    assert "T1 ALF | Schema" in set(t25_df["row"])


def test_e17_zero_write_seed_split_judge_and_validate_complete(tmp_path, monkeypatch):
    res, by_task = _setup_synthetic_workspace(tmp_path, monkeypatch, n_total=4)
    qdir = tmp_path / "queue"
    monkeypatch.setattr(enqueue_e17, "verify_release_gates", lambda: None)

    orig_exp_cfg = run.exp_cfg

    def fake_exp_cfg(exp: str, variant=None):
        cfg = orig_exp_cfg(exp, variant)
        if exp == "E17":
            cfg = dict(cfg, n_per_task=2)
        return cfg

    monkeypatch.setattr(run, "exp_cfg", fake_exp_cfg)

    with pytest.raises(RuntimeError, match="Missing E17 protocol manifest"):
        enqueue_e17.enqueue_e17(stage="read", write=True, queue_dir=qdir, results_dir=res, check_ops=False)

    rep = run_e17_seed.seed_e17_from_e4()
    assert rep["summaries_seeded"] == 3 * 2 * 6
    assert rep["summaries_added"] == 3 * 2 * 6
    rep2 = run_e17_seed.seed_e17_from_e4()
    assert rep2["summaries_added"] == 0

    r_specs = enqueue_e17.enqueue_e17(stage="read", write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert len(r_specs) == 186

    with pytest.raises(RuntimeError, match="Missing E17 runs"):
        enqueue_e17.enqueue_e17(stage="judge", write=True, queue_dir=qdir, results_dir=res, check_ops=False)

    matrix = config.model_group("matrix")
    for t in config.TASKS:
        for inst in by_task[t][:2]:
            for cond in ("frame_self", "frame_other"):
                for w in matrix:
                    for rd in matrix:
                        io.append(res / "E17" / "runs.jsonl", _stamp_run("E17", t, inst.instance_id, w, rd, condition=cond, success=1.0))

    # Split judge specs per condition never collide
    j_self = enqueue_e17.enqueue_e17(stage="judge", conditions=("frame_self",), write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    j_other = enqueue_e17.enqueue_e17(stage="judge", conditions=("frame_other",), write=True, queue_dir=qdir, results_dir=res, check_ops=False)
    assert [s["name"] for s in j_self] == ["e17_judge_lme_frame_self"]
    assert [s["name"] for s in j_other] == ["e17_judge_lme_frame_other"]

    protocol.validate_complete("E17")
