"""Unit tests for standalone Tier-1 downstream scripts (E5, E8, E9, E11, E12, E15)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import types

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from idiolects import config, protocol, run
from idiolects.experiments import analyses, cells
from idiolects.schemas import Instance, RUN_KEY, SUMMARY_KEY, Step, io
import idle_pool as pool
from scripts import (
    enqueue_e5,
    enqueue_e8_e9,
    enqueue_e11_e12,
    enqueue_e15,
    run_e5_medium,
    run_e8_shard,
    run_e9_shard,
    run_e11_modernbert,
    run_e12_reader,
    run_e15_prep,
    smoke_prompt_logprobs,
    tier1_common,
)


def _fake_instance(task: str, iid: str) -> Instance:
    meta = {"question": f"What happened in {iid}?"} if task == "longmemeval" else {}
    if task == "longmemeval":
        meta["bounded_haystack"] = {"version": protocol.component_versions("longmemeval")["lme_variant"]}
    history = (
        [{"date": "2023-05-01", "session_id": "s1", "turns": [{"role": "user", "content": f"Session text for {iid} with fact alpha."}]}]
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


def _stamp_summary(exp: str, task: str, iid: str, writer: str, text: str = "summary text") -> dict:
    return {
        "exp": exp,
        "condition": "default|-|S|words|t0.0",
        "task": task,
        "instance_id": iid,
        "writer": writer,
        "budget": "medium",
        "sample": 0,
        "text": text,
        "component_versions": protocol.component_versions(task),
    }


def _stamp_run(
    exp: str,
    task: str,
    iid: str,
    writer: str,
    reader: str,
    *,
    condition: str = "default",
    success: float | None = 1.0,
) -> dict:
    return {
        "exp": exp,
        "condition": condition,
        "task": task,
        "instance_id": iid,
        "writer": writer,
        "reader": reader,
        "budget": "medium",
        "sample": 0,
        "success": success,
        "answer": "alpha",
        "transcript": [{"action": "look", "observation": "ok"}],
        "component_versions": protocol.component_versions(task),
    }


def test_all_tier1_queue_specs_validate_against_idle_pool_and_rule_r1(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)

    e5_specs = enqueue_e5.enqueue_e5(write=False, queue_dir=qdir)
    e8_e9_smoke = enqueue_e8_e9.enqueue_e8_e9(stage="smoke", write=False, queue_dir=qdir)
    e8_e9_all = enqueue_e8_e9.enqueue_e8_e9(stage="all", write=False, queue_dir=qdir)
    e11_e12_all = enqueue_e11_e12.enqueue_e11_e12(stage="all", write=False, queue_dir=qdir)
    e12_smoke = enqueue_e11_e12.enqueue_e11_e12(stage="smoke", write=False, queue_dir=qdir)
    e15_det = enqueue_e15.enqueue_e15(stage="det", write=False, queue_dir=qdir)
    e15_write = enqueue_e15.enqueue_e15(stage="write", write=False, queue_dir=qdir)
    e15_read = enqueue_e15.enqueue_e15(stage="read", write=False, queue_dir=qdir)
    e15_judge = enqueue_e15.enqueue_e15(stage="judge", write=False, queue_dir=qdir)

    # Dry-run writes zero files
    assert list(qdir.glob("*.json")) == []

    # Exact spec counts (E8/E9 smoke split cleanly from the 21 E8+E9 shards)
    assert len(e5_specs) == 72
    assert len(e8_e9_smoke) == 1
    assert len(e8_e9_all) == 3 + 18
    assert len(e11_e12_all) == 1 + 6
    assert len(e12_smoke) == 6
    assert len(e15_det) == 2
    assert len(e15_write) == 6
    assert len(e15_read) == 24 + 4
    assert len(e15_judge) == 1

    all_specs = (
        e5_specs + e8_e9_smoke + e8_e9_all + e11_e12_all + e12_smoke
        + e15_det + e15_write + e15_read + e15_judge
    )
    assert len(all_specs) == 144

    # Global Rule R1 check across all Tier-1 specs combined
    tier1_common.assert_unique_caches(all_specs)

    # Every spec validates under idle_pool.read_queue_spec + C18 (M5=1, M6=4)
    for spec in all_specs:
        pool.write(qdir / f"{spec['name']}.json", spec)
        parsed = pool.read_queue_spec(spec["name"])
        assert parsed is not None, f"idle_pool rejected spec {spec['name']}"
        if spec.get("model") == "M5":
            assert spec["max_num_seqs"] == 1
            if "--workers" in spec["cmd"]:
                assert spec["cmd"][spec["cmd"].index("--workers") + 1] == "1"
        elif spec.get("model") == "M6":
            assert spec["max_num_seqs"] == 2
            if "--workers" in spec["cmd"]:
                assert spec["cmd"][spec["cmd"].index("--workers") + 1] == "2"
        if spec.get("done_file"):
            assert not spec["done_file"].startswith("idiolects/"), f"done_file must be relative to ROOT: {spec['done_file']}"

    # E11 raw_gpu invariants
    e11_spec = next(s for s in e11_e12_all if s["name"] == "e11_modernbert")
    assert e11_spec["raw_gpu"] is True
    assert e11_spec["cmd"][0] == "{PROJECT}/environments/e11/bin/python"
    assert "{PROJECT}/models/modernbert_base" in e11_spec["cmd"]
    assert e11_spec["env"]["HF_HUB_OFFLINE"] == "1"
    assert e11_spec["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert "CUDA_VISIBLE_DEVICES" not in e11_spec["env"]

    # Verify done_file toggles queue_spec_done relative to pool.ROOT
    for name, payload in [
        ("e9_judge_smoke", {"all_ok": True}),
        ("e11_modernbert", {"confusion": [[1, 0], [0, 1]], "accuracy": 1.0}),
        ("e12_plp_smoke_M1", {"all_ok": True}),
        ("e15_det_X2", {"passed": True}),
    ]:
        spec = pool.read_queue_spec(name)
        assert not pool.queue_spec_done(spec)
        target = tmp_path / spec["done_file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload))
        assert pool.queue_spec_done(spec)


def test_enqueue_scripts_refuse_write_when_e4_incomplete(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    monkeypatch.setattr(enqueue_e5, "verify_release_gates", lambda: None)
    monkeypatch.setattr(enqueue_e8_e9, "verify_release_gates", lambda: None)
    monkeypatch.setattr(enqueue_e11_e12, "verify_release_gates", lambda: None)
    monkeypatch.setattr(enqueue_e15, "verify_release_gates", lambda: None)

    with pytest.raises(RuntimeError, match="E4 jobs finish"):
        enqueue_e5.enqueue_e5(write=True, queue_dir=qdir, ops_dir=ops, results_dir=tmp_path / "results")
    with pytest.raises(RuntimeError, match="E4 jobs finish"):
        enqueue_e8_e9.enqueue_e8_e9(stage="all", write=True, queue_dir=qdir, ops_dir=ops, results_dir=tmp_path / "results")
    with pytest.raises(RuntimeError, match="E4 jobs finish"):
        enqueue_e11_e12.enqueue_e11_e12(stage="all", write=True, queue_dir=qdir, ops_dir=ops, results_dir=tmp_path / "results")
    with pytest.raises(RuntimeError, match="E4 jobs finish"):
        enqueue_e15.enqueue_e15(stage="write", write=True, queue_dir=qdir, ops_dir=ops, results_dir=tmp_path / "results")
    assert not qdir.exists()


def test_e5_seed_probe_shard_and_validate_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "model_group", lambda g: ["M1", "M2"])
    fake_insts = {
        "alfworld": [_fake_instance("alfworld", "a1")],
        "musique": [_fake_instance("musique", "m1")],
    }
    monkeypatch.setattr(run, "instances", lambda t, split, src, limit=None: fake_insts[t])

    e4_paths = config.Paths("E4")
    e4_paths.dir.mkdir(parents=True, exist_ok=True)
    for t, insts in fake_insts.items():
        for inst in insts:
            for w in ("M1", "M2"):
                io.append(e4_paths.summaries, _stamp_summary("E4", t, inst.instance_id, w, f"text-{t}-{w}"))

    rep1 = run_e5_medium.seed_summaries_from_e4()
    assert rep1 == {"seeded_total": 4, "added": 4, "already_present": 0}
    rep2 = run_e5_medium.seed_summaries_from_e4()
    assert rep2 == {"seeded_total": 4, "added": 0, "already_present": 4}

    # Stub reader.probe + LLM to run all 2 tasks x 2x2 pairs
    monkeypatch.setattr(run_e5_medium, "LLM", lambda: object())
    monkeypatch.setattr(
        run_e5_medium.reader,
        "probe",
        lambda llm, t, inst, rid, text, cond, exp, writer, budget: {
            "exp": exp,
            "condition": cond.name,
            "task": inst.task,
            "instance_id": inst.instance_id,
            "writer": writer,
            "reader": rid,
            "budget": budget,
            "sample": 0,
            "success": 1.0,
        },
    )
    for t in ("alfworld", "musique"):
        for r in ("M1", "M2"):
            for w in ("M1", "M2"):
                assert run_e5_medium.run_probe_shard(t, r, w, workers=1) == 1
                # Second call skips already-done keys
                assert run_e5_medium.run_probe_shard(t, r, w, workers=1) == 0

    # Lock filename matches run.py:253 convention ({task}_{reader}_{condition}_{writer}.lock)
    assert (config.RESULTS / "E5" / "reader_locks" / "alfworld_M1_probe_M1.lock").is_file()
    assert run_e5_medium.validate_e5_medium_complete() == 8

    # Duplicate destination summary in E5 is rejected on re-seed
    io.append(config.Paths("E5").summaries, _stamp_summary("E5", "alfworld", "a1", "M1", "text-alfworld-M1"))
    with pytest.raises(RuntimeError, match="Duplicate existing E5 summary"):
        run_e5_medium.seed_summaries_from_e4()


def test_e8_and_e9_sharded_runners_smoke_and_blinded_export(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "model_group", lambda g: ["M1", "M2"])
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir()
    for t in config.TASKS:
        p = inst_dir / f"{t}.jsonl"
        io.append(p, asdict(_fake_instance(t, f"{t}-1")))
    monkeypatch.setattr(config, "instances_path", lambda t, s="test": inst_dir / f"{t}.jsonl")

    e4 = config.Paths("E4")
    e4.dir.mkdir(parents=True, exist_ok=True)
    for t in config.TASKS:
        for w in ("M1", "M2"):
            io.append(e4.summaries, _stamp_summary("E4", t, f"{t}-1", w, f"Fact alpha in {t} by {w}."))
            io.append(e4.runs, _stamp_run("E4", t, f"{t}-1", w, "M1", success=0.0))
            io.append(e4.runs, _stamp_run("E4", t, f"{t}-1", w, "M2", success=1.0))

    monkeypatch.setattr(run_e8_shard, "LLM", lambda: object())
    monkeypatch.setattr(run_e9_shard, "LLM", lambda: object())
    monkeypatch.setattr(run_e8_shard.judge, "error_label", lambda *a, **k: "OMISSION")
    monkeypatch.setattr(run_e9_shard.judge, "error_label", lambda *a, **k: "OMISSION")
    monkeypatch.setattr(run_e9_shard.judge, "fact_in_text", lambda *a, **k: True)
    monkeypatch.setattr(run_e9_shard.judge, "claims", lambda *a, **k: ["Fact alpha"])
    monkeypatch.setattr(run_e9_shard.judge, "supported", lambda *a, **k: True)

    # Stale/unversioned row in E8/errors.jsonl must NOT suppress re-labeling
    e8_out = config.RESULTS / "E8" / "errors.jsonl"
    e8_out.parent.mkdir(parents=True, exist_ok=True)
    io.append(e8_out, {"task": "alfworld", "instance_id": "alfworld-1", "writer": "M1", "reader": "M1", "label": "STALE"})

    # E8 task shard labels only failed runs for alfworld and stamps component_versions
    assert run_e8_shard.run_e8_task_shard("alfworld", workers=1) == 2
    assert run_e8_shard.run_e8_task_shard("alfworld", workers=1) == 0
    e8_rows = [r for r in io.read(e8_out) if protocol.matches_versions(r)]
    assert len(e8_rows) == 2 and all(r["task"] == "alfworld" for r in e8_rows)

    # enqueue_e8_e9(stage="all", write=True) refuses before judge_smoke.json exists
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    monkeypatch.setattr(enqueue_e8_e9, "verify_release_gates", lambda: None)
    monkeypatch.setattr(enqueue_e8_e9, "verify_e4_complete", lambda **k: None)
    with pytest.raises(RuntimeError, match="judge smoke report"):
        enqueue_e8_e9.enqueue_e8_e9(stage="all", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)

    # E9 smoke passes and writes judge_smoke.json -> unblocks stage="all"
    smoke = run_e9_shard.run_judge_smoke(limit=3)
    assert smoke["all_ok"] is True and smoke["n_checked"] == 3
    assert (config.RESULTS / "E9" / "judge_smoke.json").is_file()
    written = enqueue_e8_e9.enqueue_e8_e9(stage="all", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)
    assert len(written) == 3 + 3 * 2  # 3 E8 + 3 tasks x 2 monkeypatched writers

    # E9 smoke fails fast when claims returns [] on non-empty summary
    monkeypatch.setattr(run_e9_shard.judge, "claims", lambda *a, **k: [])
    with pytest.raises(RuntimeError, match="0 claims"):
        run_e9_shard.run_judge_smoke(limit=1)
    monkeypatch.setattr(run_e9_shard.judge, "claims", lambda *a, **k: ["Fact alpha"])

    # E9 shard checks only requested (task, writer) and refuses partial blinded export
    assert run_e9_shard.run_e9_shard("musique", "M1", workers=1) == 1
    assert run_e9_shard.run_e9_shard("musique", "M1", workers=1) == 0
    with pytest.raises(RuntimeError, match="before content checks finish"):
        run_e9_shard.export_blinded_sheet_if_missing()
    assert not (config.RESULTS / "E9" / "human_facts.csv").exists()

    # Complete all remaining (task, writer) shards -> blinded export succeeds with versions stamped
    for t in config.TASKS:
        for w in ("M1", "M2"):
            run_e9_shard.run_e9_shard(t, w, workers=1)
    e9_rows = list(io.read(config.RESULTS / "E9" / "content.jsonl"))
    assert len(e9_rows) == 6 and all(protocol.matches_versions(r) for r in e9_rows)
    run_e9_shard.export_blinded_sheet_if_missing()
    sheet = pd.read_csv(config.RESULTS / "E9" / "human_facts.csv")
    key = pd.read_csv(config.RESULTS / "E9" / "human_facts_key.csv")
    assert "judge" not in sheet.columns and "human" in sheet.columns
    assert "judge" in key.columns and len(sheet) == len(key) == 6


def test_e11_modernbert_verify_and_checkpoint_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "model_group", lambda g: ["M1", "M2"])
    acfg = config.load("analysis")["attribution"]
    mdir = tmp_path / "modernbert_base"
    mdir.mkdir()

    with pytest.raises(RuntimeError, match="VERIFIED.json"):
        run_e11_modernbert.verify_local_modernbert(mdir)

    (mdir / "VERIFIED.json").write_text(json.dumps({"hf_id": acfg["model"], "revision": "badrev"}))
    with pytest.raises(RuntimeError, match="mismatch"):
        run_e11_modernbert.verify_local_modernbert(mdir)

    (mdir / "VERIFIED.json").write_text(json.dumps({"hf_id": acfg["model"], "revision": acfg["revision"]}))
    assert run_e11_modernbert.verify_local_modernbert(mdir)["revision"] == acfg["revision"]

    e4 = config.Paths("E4")
    e4.dir.mkdir(parents=True, exist_ok=True)
    e10 = config.Paths("E10")
    e10.dir.mkdir(parents=True, exist_ok=True)
    for t in config.TASKS:
        for i in range(5):
            for w in ("M1", "M2"):
                io.append(e4.summaries, _stamp_summary("E4", t, f"{t}-{i}", w, f"text {w} {i}"))
    # Add paraphrased P1 rows to verify para["transform"] indexing (not DataFrame.transform method!)
    io.append(e10.summaries, {**_stamp_summary("E10", "alfworld", "alfworld-0", "M1", "para text"), "transform": "P1"})

    calls = []
    seen_extras = []
    def fake_mbert_cv(texts, writers, groups, model, epochs, seed, test_texts=None, revision=None):
        assert model == str(mdir) and revision is None
        calls.append((len(texts), epochs))
        if test_texts:
            seen_extras.extend(sorted(test_texts))
        rep = {"accuracy": 0.9, "macro_f1": 0.88, "recall": {"M1": 0.9, "M2": 0.9}, "confused": "M1–M2", "confusion": [[4, 1], [1, 4]], "labels": ["M1", "M2"]}
        out = {"cv": rep}
        for k in (test_texts or {}):
            out[k] = rep
        return out

    monkeypatch.setattr(run_e11_modernbert.attribution, "modernbert_cv", fake_mbert_cv)

    # If write_cells("T20") fails, modernbert_confusion.json (done_file) must NOT be created
    def fail_t20(tid, d):
        raise RuntimeError("disk full writing T20")
    monkeypatch.setattr(run_e11_modernbert, "write_cells", fail_t20)
    with pytest.raises(RuntimeError, match="T20"):
        run_e11_modernbert.run_modernbert(mdir, epochs=1)
    assert not (config.RESULTS / "E11" / "modernbert_confusion.json").exists()
    assert seen_extras == ["para_P1"]

    # Subsequent run resumes from checkpoints (0 training calls), writes T20, then modernbert_confusion.json
    calls.clear()
    written_t20 = {}
    monkeypatch.setattr(run_e11_modernbert, "write_cells", lambda tid, d: written_t20.update({tid: d}))
    res1 = run_e11_modernbert.run_modernbert(mdir, epochs=1)
    assert calls == []
    assert (config.RESULTS / "E11" / "modernbert_confusion.json").is_file()
    assert "T20" in written_t20 and res1["all"]["accuracy"] == 0.9

    # Changing epochs invalidates checkpoints and retrains all 4 CV runs
    run_e11_modernbert.run_modernbert(mdir, epochs=2)
    assert len(calls) == 4 and all(ep == 2 for _, ep in calls)


def test_e12_smoke_reader_shard_and_e11_score_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "model_group", lambda g: ["M1", "M2"])

    e4 = config.Paths("E4")
    e4.dir.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        io.append(e4.summaries, _stamp_summary("E4", "alfworld", f"a{i}", "M1", f"summary {i}"))

    cache_paths = []
    class RecordingLLM:
        def __init__(self, cache=None):
            cache_paths.append(cache.path if cache is not None else None)

    monkeypatch.setattr(smoke_prompt_logprobs, "LLM", RecordingLLM)
    monkeypatch.setattr(run_e12_reader, "LLM", lambda: object())
    monkeypatch.setattr(smoke_prompt_logprobs.surprisal, "xsur", lambda llm, m, txt: 1.5)
    monkeypatch.setattr(run_e12_reader.surprisal, "xsur", lambda llm, m, txt: 1.5)

    rep = smoke_prompt_logprobs.run_smoke("M1", n=5)
    assert rep["all_ok"] is True and rep["n_checked"] == 5
    # Fresh temporary SQLite cache used for live smoke
    assert cache_paths and cache_paths[-1] is not None and "plp_smoke_M1_" in str(cache_paths[-1])

    # Reject non-positive / NaN XSUR
    monkeypatch.setattr(smoke_prompt_logprobs.surprisal, "xsur", lambda llm, m, txt: float("nan"))
    with pytest.raises(RuntimeError, match="Invalid XSUR"):
        smoke_prompt_logprobs.run_smoke("M1", n=2)
    monkeypatch.setattr(smoke_prompt_logprobs.surprisal, "xsur", lambda llm, m, txt: 1.5)

    # Reader-sharded scoring writes only M1 rows with component_versions and resumes cleanly
    assert run_e12_reader.run_e12_reader("M1", workers=1) == 3
    assert run_e12_reader.run_e12_reader("M1", workers=1, skip_smoke=True) == 0
    rows = list(io.read(config.RESULTS / "E12" / "xsur.jsonl"))
    assert len(rows) == 3 and all(r["reader"] == "M1" and protocol.matches_versions(r) for r in rows)

    # Score stage refuses before E11 modernbert_confusion.json exists
    with pytest.raises(RuntimeError, match="modernbert_confusion.json"):
        run_e12_reader.score_e12_gated()

    conf = config.RESULTS / "E11" / "modernbert_confusion.json"
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text(json.dumps({"confusion": [[1, 0], [0, 1]], "labels": ["M1", "M2"]}))
    called = []
    monkeypatch.setattr(analyses, "E12", lambda stage="score": called.append(stage))
    run_e12_reader.score_e12_gated()
    assert called == ["score"]


def test_e15_det_seed_and_staged_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")

    # Determinism pass (>=98%) and fail (<98%)
    class FakeDetLLM:
        def __init__(self, cache=None):
            self.cache = cache
        def chat(self, model, msgs, max_tokens=64):
            return f"fixed-{msgs[0]['content'][:15]}"

    monkeypatch.setattr(run_e15_prep, "LLM", FakeDetLLM)
    rec = run_e15_prep.run_e15_determinism("X2", workers=1)
    assert rec["passed"] is True and rec["determinism"] == 1.0
    assert (config.RESULTS / "E0" / "model_X2_det.json").is_file()

    counter = {"n": 0}
    class FlakyDetLLM:
        def __init__(self, cache=None):
            pass
        def chat(self, model, msgs, max_tokens=64):
            counter["n"] += 1
            return f"diff-{counter['n']}"

    monkeypatch.setattr(run_e15_prep, "LLM", FlakyDetLLM)
    with pytest.raises(RuntimeError, match="< 98%"):
        run_e15_prep.run_e15_determinism("X3", workers=1)
    assert json.loads((config.RESULTS / "E0" / "model_X3_det.json").read_text())["passed"] is False

    # Seed E15 from E4 for tiny n_per_task=2
    cfg = dict(run.exp_cfg("E15"), n_per_task=2)
    monkeypatch.setattr(run, "exp_cfg", lambda name: cfg if name == "E15" else run.exp_cfg(name))
    fake_insts = {t: [_fake_instance(t, f"{t}-{i}") for i in range(2)] for t in config.TASKS}
    monkeypatch.setattr(run, "instances", lambda t, split, src, limit=None: fake_insts[t][:limit])

    e4 = config.Paths("E4")
    e4.dir.mkdir(parents=True, exist_ok=True)
    for t in config.TASKS:
        for inst in fake_insts[t]:
            for w in ("M1", "M3"):
                io.append(e4.summaries, _stamp_summary("E4", t, inst.instance_id, w, f"e4-{t}-{w}"))
                for r in ("M1", "M3"):
                    io.append(e4.runs, _stamp_run("E4", t, inst.instance_id, w, r, success=1.0))

    s1 = run_e15_prep.seed_e15_from_e4()
    assert s1["summaries_seeded"] == 12 and s1["summaries_added"] == 12
    assert s1["runs_seeded"] == 24 and s1["runs_added"] == 24
    # Idempotent on second call
    s2 = run_e15_prep.seed_e15_from_e4()
    assert s2["summaries_added"] == 0 and s2["runs_added"] == 0

    # enqueue_e15 refuses write while X3 det is failed or has wrong metadata/n_pairs
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    monkeypatch.setattr(enqueue_e15, "verify_release_gates", lambda: None)
    monkeypatch.setattr(enqueue_e15, "verify_e4_complete", lambda **k: None)
    with pytest.raises(RuntimeError, match="determinism check failed for X3"):
        enqueue_e15.enqueue_e15(stage="write", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)

    # Metadata mismatch (wrong revision) is rejected even if passed=True
    (config.RESULTS / "E0" / "model_X3_det.json").write_text(
        json.dumps({"model": "X3", "revision": "wrong", "n_pairs": 200, "determinism": 1.0, "passed": True})
    )
    with pytest.raises(RuntimeError, match="metadata mismatch"):
        enqueue_e15.enqueue_e15(stage="write", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)

    # Non-finite determinism is rejected even if passed=True
    x3_rev = config.models()["X3"]["revision"]
    (config.RESULTS / "E0" / "model_X3_det.json").write_text(
        json.dumps({"model": "X3", "revision": x3_rev, "n_pairs": 200, "determinism": float("nan"), "passed": True})
    )
    with pytest.raises(RuntimeError, match="determinism check failed for X3"):
        enqueue_e15.enqueue_e15(stage="write", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)

    # Mark X3 det passed with exact pinned revision & n_pairs=200 -> write succeeds & enqueues 6 jobs
    (config.RESULTS / "E0" / "model_X3_det.json").write_text(
        json.dumps({"model": "X3", "revision": x3_rev, "n_pairs": 200, "determinism": 1.0, "passed": True})
    )
    written = enqueue_e15.enqueue_e15(stage="write", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)
    assert len(written) == 6

    # Read refuses before writers done
    with pytest.raises(RuntimeError, match="before writers finish"):
        enqueue_e15.enqueue_e15(stage="read", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)

    # Mark writers done, remove E15 seed -> read refuses because M1/M3 seed is missing
    for spec in written:
        st_dir = ops / spec["name"]
        st_dir.mkdir(parents=True, exist_ok=True)
        (st_dir / "status.json").write_text(json.dumps({"state": "done"}))
    (config.RESULTS / "E15" / "runs.jsonl").unlink()
    with pytest.raises(RuntimeError, match="seeded summaries/runs"):
        enqueue_e15.enqueue_e15(stage="read", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)

    # Re-seed -> read succeeds & enqueues 28 jobs
    run_e15_prep.seed_e15_from_e4()
    read_specs = enqueue_e15.enqueue_e15(stage="read", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)
    assert len(read_specs) == 28

    # Judge refuses before LME reads done
    with pytest.raises(RuntimeError, match="LME read jobs pending"):
        enqueue_e15.enqueue_e15(stage="judge", write=True, queue_dir=qdir, ops_dir=ops, results_dir=config.RESULTS)


def test_verify_e4_complete_runtime_default_and_exact_summary_set(tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("IDIOLECTS_MODEL_RUNTIME", raising=False)
    fake_rt = tmp_path / "server-runtime.json"
    fake_rt.write_text("{}\n")
    monkeypatch.setattr(tier1_common, "SERVER_RUNTIME_PATH", fake_rt)
    monkeypatch.setattr(config, "model_group", lambda g: ["M1"])

    inst_dir = tmp_path / "instances"
    inst_dir.mkdir()
    for t in config.TASKS:
        io.append(inst_dir / f"{t}.jsonl", asdict(_fake_instance(t, f"{t}-1")))
    monkeypatch.setattr(config, "instances_path", lambda t, s="test": inst_dir / f"{t}.jsonl")

    res_dir = tmp_path / "results"
    e4_dir = res_dir / "E4"
    e4_dir.mkdir(parents=True)
    for t in config.TASKS:
        io.append(e4_dir / "summaries.jsonl", _stamp_summary("E4", t, f"{t}-1", "M1"))

    seen_env = []
    monkeypatch.setattr(
        protocol,
        "validate_complete",
        lambda exp: seen_env.append(os.environ.get("IDIOLECTS_MODEL_RUNTIME")),
    )

    tier1_common.verify_e4_complete(results_dir=res_dir, check_ops=False)
    assert seen_env == [str(fake_rt)]
    assert "IDIOLECTS_MODEL_RUNTIME" not in os.environ

    # Extra out-of-split summary must be rejected
    io.append(e4_dir / "summaries.jsonl", _stamp_summary("E4", "alfworld", "out-of-split", "M1"))
    with pytest.raises(RuntimeError, match="unexpected=1"):
        tier1_common.verify_e4_complete(results_dir=res_dir, check_ops=False)

    # default_server_runtime context manager sets and restores IDIOLECTS_MODEL_RUNTIME cleanly
    with tier1_common.default_server_runtime():
        assert os.environ.get("IDIOLECTS_MODEL_RUNTIME") == str(fake_rt)
    assert "IDIOLECTS_MODEL_RUNTIME" not in os.environ


def test_e8_label_with_retry_on_finish_reason_length(monkeypatch):
    seen_max_tokens = []

    class FakeRetryLLM:
        def __init__(self, succeed_at_16k: bool = True):
            self.succeed_at_16k = succeed_at_16k

        def chat(self, model, msgs, max_tokens=8192):
            seen_max_tokens.append((model, max_tokens))
            if self.succeed_at_16k and max_tokens >= 16384:
                return "missing-in-summary"
            raise RuntimeError("J returned no final text (finish_reason=length)")

    monkeypatch.setattr(
        run_e8_shard.judge,
        "error_label",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("J returned no final text (finish_reason=length)")),
    )

    lab, retry_tok = run_e8_shard._label_with_retry(FakeRetryLLM(True), "task", ["f1"], "sum", "tr")
    assert lab == "missing-in-summary" and retry_tok == 16384
    assert seen_max_tokens == [("J", 16384)]

    # Still raises if 16384 also hits finish_reason=length
    with pytest.raises(RuntimeError, match="finish_reason=length"):
        run_e8_shard._label_with_retry(FakeRetryLLM(False), "task", ["f1"], "sum", "tr")

    # Unrelated errors re-raise immediately without retry
    seen_max_tokens.clear()
    monkeypatch.setattr(
        run_e8_shard.judge,
        "error_label",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("connection reset")),
    )
    with pytest.raises(RuntimeError, match="connection reset"):
        run_e8_shard._label_with_retry(FakeRetryLLM(True), "task", ["f1"], "sum", "tr")
    assert seen_max_tokens == []


def test_read_jsonl_resilient_and_e9_exps_isolation_and_retry(tmp_path, monkeypatch):
    # 1. read_jsonl_resilient recovers from transient JSONDecodeError
    p = tmp_path / "sample.jsonl"
    p.write_text('{"a": 1}\n')
    attempts = {"n": 0}
    orig_read = io.read

    def flaky_read(path):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise json.JSONDecodeError("Expecting value", "", 0)
        return orig_read(path)

    monkeypatch.setattr(tier1_common.io, "read", flaky_read)
    rows = tier1_common.read_jsonl_resilient(p, retries=3, backoff=0.0)
    assert rows == [{"a": 1}] and attempts["n"] == 3

    monkeypatch.setattr(tier1_common.io, "read", lambda path: (_ for _ in ()).throw(json.JSONDecodeError("bad", "", 0)))
    with pytest.raises(json.JSONDecodeError):
        tier1_common.read_jsonl_resilient(p, retries=2, backoff=0.0)
    monkeypatch.setattr(tier1_common.io, "read", orig_read)

    # 2. enqueue_e8_e9 passes --exps E4 so Tier-1 E9 ignores live E7/E10/E14 files
    for spec in enqueue_e8_e9.build_e9_specs():
        assert "--exps" in spec["cmd"] and spec["cmd"][spec["cmd"].index("--exps") + 1] == "E4"

    # 3. run_e9_shard(exps=("E4",)) ignores corrupt E7/summaries.jsonl and retries finish_reason=length at 16384
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "model_group", lambda g: ["M1"])
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir()
    io.append(inst_dir / "musique.jsonl", asdict(_fake_instance("musique", "m-1")))
    monkeypatch.setattr(config, "instances_path", lambda t, s="test": inst_dir / f"{t}.jsonl")

    e4 = config.Paths("E4")
    e4.dir.mkdir(parents=True, exist_ok=True)
    io.append(e4.summaries, _stamp_summary("E4", "musique", "m-1", "M1", "Fact alpha."))
    e7 = config.Paths("E7")
    e7.dir.mkdir(parents=True, exist_ok=True)
    e7.summaries.write_text("corrupt line without json\n")

    seen_tokens = []
    class FakeE9LLM:
        def chat(self, model, msgs, max_tokens=8192):
            seen_tokens.append(max_tokens)
            content = msgs[0]["content"]
            if "Extract" in content or "bullet" in content.lower() or "claims" in content.lower():
                return "- Fact alpha."
            return "Yes"

    monkeypatch.setattr(run_e9_shard, "LLM", FakeE9LLM)
    monkeypatch.setattr(run_e9_shard.judge, "fact_in_text", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("J returned no final text (finish_reason=length)")))
    monkeypatch.setattr(run_e9_shard.judge, "claims", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("J returned no final text (finish_reason=length)")))
    monkeypatch.setattr(run_e9_shard.judge, "supported", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("J returned no final text (finish_reason=length)")))

    assert run_e9_shard.run_e9_shard("musique", "M1", workers=1, exps=("E4",)) == 1
    assert seen_tokens == [16384, 16384, 16384]
    out_rows = list(io.read(config.RESULTS / "E9" / "content.jsonl"))
    assert len(out_rows) == 1 and out_rows[0]["meta"]["e9_max_tokens_retry"] == 16384

    # 4. ValueError("Judge returned no yes/no label") triggers 16384 retry in both fact & supported helpers
    seen_tokens.clear()
    monkeypatch.setattr(run_e9_shard.judge, "fact_in_text", lambda *a, **k: (_ for _ in ()).throw(ValueError("Judge returned no yes/no label: 'we need...'")))
    monkeypatch.setattr(run_e9_shard.judge, "supported", lambda *a, **k: (_ for _ in ()).throw(ValueError("Judge returned no yes/no label: 'we need...'")))
    ok_f, rt_f, err_f = run_e9_shard._fact_in_text_with_retry(FakeE9LLM(), "f1", "sum")
    ok_s, rt_s, err_s = run_e9_shard._supported_with_retry(FakeE9LLM(), "c1", "src")
    assert ok_f is True and rt_f == 16384 and err_f is None
    assert ok_s is True and rt_s == 16384 and err_s is None
    assert seen_tokens == [16384, 16384]

    # 5. C23b: persistent unparseable judge outputs return None (never fabricate) and enforce max(5, 1%) safety cap
    class BadYesNoLLM:
        def chat(self, model, msgs, max_tokens=8192):
            return "we need to answer yes or no..."

    ok_bad, rt_bad, err_bad = run_e9_shard._supported_with_retry(BadYesNoLLM(), "c1", "src")
    assert ok_bad is None and rt_bad == 16384 and "no yes/no label" in (err_bad or "")

    class EmptyStopLLM:
        def chat(self, model, msgs, max_tokens=8192):
            raise RuntimeError("J returned no final text (finish_reason=stop)")

    monkeypatch.setattr(run_e9_shard.judge, "claims", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("J returned no final text (finish_reason=stop)")))
    cl_bad, rt_cl, err_cl = run_e9_shard._claims_with_retry(EmptyStopLLM(), "No notes yet.")
    assert cl_bad is None and rt_cl == 16384 and "finish_reason=stop" in (err_cl or "")

    # Verify shard-level safety cap (max(5, 1%) = 5) aborts loudly if 6 items are unparseable
    inst_dir2 = tmp_path / "inst_cap"
    inst_dir2.mkdir()
    e4_cap = tmp_path / "res_cap" / "E4"
    e4_cap.mkdir(parents=True)
    for idx in range(6):
        io.append(inst_dir2 / "musique.jsonl", asdict(_fake_instance("musique", f"cap-{idx}")))
        io.append(e4_cap / "summaries.jsonl", _stamp_summary("E4", "musique", f"cap-{idx}", "M1", "No notes yet."))
    monkeypatch.setattr(config, "RESULTS", tmp_path / "res_cap")
    monkeypatch.setattr(config, "instances_path", lambda t, s="test": inst_dir2 / f"{t}.jsonl")
    monkeypatch.setattr(run_e9_shard, "LLM", EmptyStopLLM)
    monkeypatch.setattr(run_e9_shard.judge, "fact_in_text", lambda *a, **k: True)
    with pytest.raises(RuntimeError, match="exceeded safety cap 5"):
        run_e9_shard.run_e9_shard("musique", "M1", workers=1, exps=("E4",))





