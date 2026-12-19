"""Unit tests for MuSiQue train-split E1 expansion (Decision D2)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiolects import config, tasks
from idiolects.agent import Episode, Step
from idiolects.schemas import io
import scripts.run_musique_train_expansion as exp


def _make_raw(qid: str, hops: int = 3, answerable: bool = True, question: str | None = None) -> dict:
    paras = [
        {"title": f"P{i}_{qid}", "paragraph_text": f"fact_{qid}_{i} token_{i}"}
        for i in range(6)
    ]
    subqs = [
        {"question": f"subq {i}?", "answer": f"ans{i}", "paragraph_support_idx": i}
        for i in range(hops)
    ]
    return {
        "id": qid,
        "question": question or f"Question for {qid}?",
        "answer": f"ans{hops - 1}",
        "answer_aliases": [],
        "answerable": answerable,
        "paragraphs": paras,
        "question_decomposition": subqs,
    }


def _eligible_episode(ex: dict) -> Episode:
    steps = []
    for i, sq in enumerate(ex["question_decomposition"]):
        q = f"fact_{ex['id']}_{sq['paragraph_support_idx']} token_{sq['paragraph_support_idx']}"
        steps.append(Step(thought=f"hop {i}", action=f"search[{q}]", observation="obs"))
    steps.append(Step(thought="done", action=f"answer[{ex['answer']}]", observation="Answer submitted."))
    return Episode(steps=steps, won=True, answer=ex["answer"], parse_failures=0)


def test_contiguous_shard_slice_covers_exact_order():
    ids = [f"id_{i}" for i in range(25)]
    parts = [exp.shard_slice(ids, k, 4) for k in range(4)]
    assert [len(p) for p in parts] == [6, 6, 6, 7]
    assert [x for p in parts for x in p] == ids


def test_make_plan_excludes_dev_overlap_enforces_execution_id_and_auto_extracts(tmp_path, monkeypatch):
    dev_path = tmp_path / "dev.jsonl"
    train_path = tmp_path / "musique_ans_v1.0_train.jsonl"
    dev_rows = [_make_raw("d1", 3, question="Shared Q?"), _make_raw("d2", 4)]
    train_rows = [
        _make_raw("d1", 3, question="Other Q?"),          # ID overlap -> excluded
        _make_raw("t_dupq", 3, question="shared q"),       # normalized Q overlap -> excluded
        _make_raw("t_2hop", 2),                            # 2-hop -> excluded
        _make_raw("t_unans", 3, answerable=False),         # unanswerable -> excluded
        _make_raw("t1", 3),
        _make_raw("t2", 4),
        _make_raw("t3", 3),
        _make_raw("t4", 4),
    ]
    dev_path.write_text("\n".join(json.dumps(r) for r in dev_rows) + "\n")
    # Put train file inside official_data.zip to verify auto-extraction
    with zipfile.ZipFile(tmp_path / "official_data.zip", "w") as zf:
        zf.writestr("data/musique_ans_v1.0_train.jsonl", "\n".join(json.dumps(r) for r in train_rows) + "\n")

    task = tasks.get("musique")
    monkeypatch.setattr(exp, "DEV_AREA", tmp_path / "dev_area")

    # Missing raw dev file must raise, never silently skip overlap filtering
    with pytest.raises(FileNotFoundError):
        exp.load_train_rows(task, train_path=train_path, dev_path=tmp_path / "missing_dev.jsonl")

    # Missing execution_id must raise when require_execution_id=True
    models = config.models()
    models["S"].pop("execution_id", None)
    monkeypatch.setattr(config, "models", lambda: models)
    with pytest.raises(RuntimeError, match="execution_id"):
        exp.make_plan(task, candidates=4, shards=2, train_path=train_path, dev_path=dev_path)

    models["S"]["execution_id"] = "vllm-fp16-test"
    p1 = exp.make_plan(task, candidates=4, shards=2, train_path=train_path, dev_path=dev_path)
    p2 = exp.make_plan(task, candidates=4, shards=2, train_path=train_path, dev_path=dev_path)
    assert train_path.is_file()
    assert p1 == p2
    assert set(p1["ordered_ids"]) == {"t1", "t2", "t3", "t4"}
    assert p1["selected_by_hops"] == {"3": 2, "4": 2}
    assert p1["source_split"] == "official_train"


def test_train_shard_and_aggregate_require_dev_and_gap_free_prefix(tmp_path, monkeypatch):
    dev_raw = [_make_raw("dev_f", 3), _make_raw("dev_r", 3)]
    train_raw = [_make_raw("tr_1", 3), _make_raw("tr_2", 4), _make_raw("tr_3", 3)]
    dev_path = tmp_path / "dev.jsonl"
    train_path = tmp_path / "train.jsonl"
    dev_path.write_text("\n".join(json.dumps(r) for r in dev_raw) + "\n")
    train_bytes = ("\n".join(json.dumps(r) for r in train_raw) + "\n").encode("utf-8")
    train_path.write_bytes(train_bytes)

    area = tmp_path / "results/E1/musique_source_train"
    dev_area = tmp_path / "results/E1/musique_source_v2"
    area.mkdir(parents=True)
    dev_area.mkdir(parents=True)
    monkeypatch.setattr(exp, "AREA", area)
    monkeypatch.setattr(exp, "DEV_AREA", dev_area)
    monkeypatch.setattr(exp, "PLAN", area / "plan.json")
    monkeypatch.setattr(exp, "EPISODES", area / "source_episodes_train_S.jsonl")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")

    task = tasks.get("musique")
    monkeypatch.setitem(task.cfg, "n_dev", 1)
    monkeypatch.setattr(exp, "load_train_rows", lambda t, *a, **k: train_raw)
    plan = dict(
        source_split="official_train",
        dataset_path=str(train_path),
        dataset_sha256=hashlib.sha256(train_bytes).hexdigest(),
        revision="revS",
        execution_id="execS",
        protocol=task.source_protocol("S"),
        shards=2,
        target_test_capacity=3,
        ordered_ids=["tr_1", "tr_2", "tr_3"],
    )
    (area / "plan.json").write_text(json.dumps(plan))
    (dev_area / "plan.json").write_text(json.dumps({"protocol": plan["protocol"]}))

    # Missing frozen dev.jsonl must fail loudly (preventing pilot leakage)
    with pytest.raises(FileNotFoundError):
        exp.aggregate()

    def make_inst(ex, split=""):
        ep = _eligible_episode(ex)
        _, _, _, _, env = task.source_episode(None, ex, "S", cached=ep)
        reason, inst = task.evaluate_episode(ex, [ex["answer"]], f"Question: {ex['question']}", ep, env, source_split="dev")
        assert reason == "eligible" and inst is not None
        inst.split = split
        return inst

    dev_frozen_inst = make_inst(dev_raw[0], split="dev")
    dev_res_inst = make_inst(dev_raw[1], split="")
    io.write_all(config.instances_path("musique", "dev"), [dev_frozen_inst])
    io.write_all(dev_area / "eligible.jsonl", [dev_frozen_inst, dev_res_inst])

    monkeypatch.setattr(exp, "LLM", lambda offline=False: SimpleNamespace(calls=0))
    orig_source_ep = task.source_episode

    def fake_source_ep(llm, ex, source, cached=None):
        if cached is not None:
            return orig_source_ep(llm, ex, source, cached=cached)
        ep = _eligible_episode(ex)
        return orig_source_ep(llm, ex, source, cached=ep)

    monkeypatch.setattr(task, "source_episode", fake_source_ep)
    monkeypatch.setattr(exp.tasks, "get", lambda name: task)

    # Complete shard 1 BEFORE shard 0 -> gap at index 0 -> must NOT be marked ready or skip gap!
    exp.source_shard(1, workers=2)
    partial = exp.aggregate()
    assert partial["has_gaps"] is True
    assert partial["contiguous_prefix_completed"] == 0
    assert partial["train_eligible"] == 0
    assert partial["ready_for_400_test"] is False

    # Now complete shard 0 -> gap-free prefix covers all 3 -> ready!
    exp.source_shard(0, workers=2)
    summary = exp.aggregate()
    assert summary["has_gaps"] is False
    assert summary["contiguous_prefix_completed"] == 3
    assert summary["contiguous_finished_shards"] == 2
    assert summary["train_eligible"] == 3
    assert summary["combined_test_reserve"] == 4
    assert summary["combined_by_split"] == {"dev": 1, "train": 3}
    assert summary["ready_for_400_test"] is True

    pool_rows = list(io.read(area / "test_reserve_pool.jsonl"))
    assert [(r["instance_id"], r["meta"]["source_split"]) for r in pool_rows] == [
        ("msq-dev_r", "dev"),
        ("msq-tr_1", "train"),
        ("msq-tr_2", "train"),
        ("msq-tr_3", "train"),
    ]

    # Tampering with dataset SHA-256 must fail verify_pinned_inputs
    train_path.write_text("tampered\n")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        exp.aggregate()
