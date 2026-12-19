"""Regression tests for the December 8 scoring and attribution audit."""
from collections import defaultdict
import fcntl
from functools import partial
import json
import random
import subprocess
import sys
import threading

import pytest

from idiolects import attribution, config, metrics, protocol, run, tables
from idiolects.experiments import analyses, cells
from idiolects.schemas import Instance, io
from scripts import enqueue_e14, run_e9_shard


SUMMARY_CONDITIONS = {
    "default": analyses.SC_DEFAULT,
    "para_P1": "default|P1|S|words|t0.0",
    "para_P2": "default|P2|S|words|t0.0",
    "stranger": "stranger|-|S|words|t0.0",
    "schema": "schema|-|S|words|t0.0",
}


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(metrics, "bootstrap", partial(metrics.bootstrap, n_boot=24))
    monkeypatch.setattr(metrics, "bootstrap_diff", partial(metrics.bootstrap_diff, n_boot=24))


def _runs(exp, task, iid, condition, success):
    versions = protocol.component_versions(task)
    return [
        {"exp": exp, "task": task, "instance_id": iid, "condition": condition, "budget": "medium",
         "sample": 0, "writer": w, "reader": r, "success": float(success(w, r)), "component_versions": versions}
        for w in cells.M for r in cells.M
    ]


@pytest.fixture
def attribution_rows():
    originals, paraphrases = [], []
    styles = ["ledger", "bulletin", "checklist", "memo", "journal", "digest"]
    for task in config.TASKS:
        for i in range(6):  # five held-out folds, with all six writers on each instance
            for j, writer in enumerate(cells.M):
                style = styles[(j + (i == 0)) % len(styles)]
                row = {"task": task, "instance_id": f"item-{i}", "writer": writer, "budget": "medium"}
                text = f"{style}. {style} entry {i}."
                originals.append({**row, "condition": analyses.SC_DEFAULT, "text": text})
                for tr, para_text in [("P1", text), ("P2", "A neutral note.")]:
                    paraphrases.append({**row, "transform": tr, "condition": SUMMARY_CONDITIONS[f"para_{tr}"],
                                        "text": para_text})
    return originals, paraphrases


def test_e11_ngram_paraphrases_and_metrics_survive_shuffled_jsonl(attribution_rows, monkeypatch):
    originals, paraphrases = attribution_rows
    real_cv = attribution.char_ngram_cv
    reports = []

    def checked_cv(texts, writers, groups, test_texts):
        for _, labels, group_ids in [(texts, writers, groups), *test_texts.values()]:
            keys = list(zip(group_ids, labels))
            assert keys == sorted(keys)
        report, predictions = real_cv(texts, writers, groups, test_texts=test_texts)
        reports.append(report)
        return report, predictions

    monkeypatch.setattr(attribution, "char_ngram_cv", checked_cv)
    results = []
    for seed in (73, 19):
        rng = random.Random(seed)
        io.write_all(config.Paths("E4").summaries, rng.sample(originals, len(originals)))
        io.write_all(config.Paths("E10").summaries, rng.sample(paraphrases, len(paraphrases)))
        reports.clear()
        analyses.E11(stage="ngram")
        by_condition = json.loads((config.Paths("E11").dir / "attribution_by_condition.json").read_text())
        for task, report in zip(config.TASKS, reports):
            for tr in ("P1", "P2"):
                scond = SUMMARY_CONDITIONS[f"para_{tr}"]
                assert by_condition[f"{task}|{scond}"] == report["extra"][tr]["accuracy"]
            assert report["extra"]["P1"]["accuracy"] > report["extra"]["P2"]["accuracy"]
        results.append((reports.copy(), by_condition, tables.read_cells("T20")))
    assert results[0] == results[1]


@pytest.mark.parametrize("transforms", [("P1", "P2"), ("P2",)])
def test_e11_modernbert_and_style_use_available_medium_paraphrases(attribution_rows, transforms, monkeypatch):
    originals, paraphrases = attribution_rows
    io.write_all(config.Paths("E4").summaries, reversed(originals))
    io.write_all(config.Paths("E4").runs, [
        {**row, "condition": "default", "reader": row["writer"], "success": 1.0} for row in originals
    ])
    io.write_all(config.Paths("E10").summaries, [
        {**row, "budget": "medium" if row["transform"] in transforms else "tight"} for row in reversed(paraphrases)
    ])
    extras = []

    def modernbert(texts, writers, groups, *, test_texts, **kwargs):
        for _, labels, group_ids in [(texts, writers, groups), *test_texts.values()]:
            keys = list(zip(group_ids, labels))
            assert keys == sorted(keys)
        extras.append({k: len(v[0]) for k, v in test_texts.items()})
        report = {"accuracy": 0.5, "macro_f1": 0.5, "recall": {}, "confused": "M1–M2"}
        return {"cv": report, **dict.fromkeys(test_texts, report)}

    monkeypatch.setattr(attribution, "modernbert_cv", modernbert)
    analyses.E11(stage="modernbert")
    assert extras == [{} for _ in config.TASKS] + [{f"para_{tr}": len(originals) for tr in transforms}]
    analyses.E11(stage="style")
    reference = ("P1 paraphrases (reference)", "Words per sentence")
    if "P1" in transforms:
        assert tables.read_cells("T21")[reference] == "2.00"
    else:
        assert reference not in tables.read_cells("T21")


def test_e9_t17_and_t18_share_primary_lme_instances():
    summaries, runs, content = [], [], []
    for task in config.TASKS:
        instances = []
        specs = [
            ("primary", lambda w: (1.0, 0.25, [True])),
            ("partial_none", lambda w: (None, None, [None]) if w == "M1" else (1.0, 0.25, [True])),
            ("all_none", lambda w: (None, None, [None])),
            ("stray_abs", lambda w: (0.0, 1.0, [False])),
            ("full_abs", lambda w: (1.0, 1.0, [True])),
        ]
        for suffix, by_writer in specs:
            iid = f"{task}-{suffix}"
            instances.append(Instance(task=task, instance_id=iid, split="test", task_statement="", prefix=[],
                                      key_facts=["one fact"]))
            runs.extend(_runs("E4", task, iid, "default", lambda w, r: w == r))
            for w in cells.M:
                kfr, hall, hits = by_writer(w)
                row = {"task": task, "instance_id": iid, "writer": w, "condition": analyses.SC_DEFAULT, "budget": "medium"}
                summaries.append({**row, "text": "notes"})
                content.append({**row, "kfr": kfr, "hall": hall, "fact_hits": hits})
        io.write_all(config.instances_path(task, "test"), instances)
    io.write_all(config.Paths("E4").summaries, summaries)
    io.write_all(config.Paths("E4").runs, runs)
    io.write_all(config.Paths("E9").dir / "content.jsonl", content)
    analyses.E9(stage="score")
    t17, t18 = tables.read_cells("T17"), tables.read_cells("T18")
    for task in config.TASKS:
        label = cells.LBL[task]
        lme = task == "longmemeval"
        for idx, name in enumerate(tables.MNAMES):
            is_m1 = idx == 0
            assert t17[(name, f"KFR {label} (%)")] == ("100.0" if lme else ("66.7" if is_m1 else "75.0"))
            assert t17[(name, f"HALL {label} (%)")] == ("25.0" if lme else ("75.0" if is_m1 else "62.5"))
        assert t18[(label, "Instances where all 6 writers have KFR = 100%")] == ("1" if lme else "2")


@pytest.mark.parametrize("subset", [False, True], ids=["full-split", "different-arm-subsets"])
def test_t19_and_t25_score_all_columns_on_paired_ids(subset):
    runs, summaries, content = defaultdict(list), defaultdict(list), []
    for i, task in enumerate(config.TASKS):
        shared = [f"item-{i}", "shared-mid", "common"]
        a, b = [f"item-{(i + offset) % 3}" for offset in (1, 2)]
        extra = {"default": [a, b, "baseline-only"], "para_P1": [a], "para_P2": [b], "stranger": [a], "schema": [b]}
        for exp, cond in [("E4", "default"), ("E10", "para_P1"), ("E10", "para_P2"),
                          ("E14", "stranger"), ("E14", "schema")]:
            scond = SUMMARY_CONDITIONS[cond]
            ids = shared + (extra[cond] + ["unfinished"] if subset else [])
            if task == "longmemeval":
                ids.append("all-arms_abs")
            for iid in ids:
                def payoff(w, r, *, _iid=iid, _cond=cond):
                    if _iid not in shared:
                        return 1.0 if _cond == "default" else 0.0
                    if _iid == "common":
                        return 1.0
                    if _iid == "shared-mid":
                        return 1.0 if (_cond != "default" or w == r) else 0.0
                    return 1.0 if w == r else 0.0

                rows = _runs(exp, task, iid, cond, payoff)
                if iid == "unfinished" and cond in ("para_P2", "schema"):
                    rows[-1]["success"] = None
                runs[exp].extend(rows)
                for w in cells.M:
                    row = {"task": task, "instance_id": iid, "writer": w, "budget": "medium", "condition": scond}
                    summaries[exp].append({**row, "n_words": 30 if iid in shared else 500})
                    content.append({**row, "kfr": 0.8 if iid in shared else 0.0})
    for exp in runs:
        random.Random(41).shuffle(runs[exp])
        io.write_all(config.Paths(exp).runs, runs[exp])
        io.write_all(config.Paths(exp).summaries, summaries[exp])
    io.write_all(config.Paths("E9").dir / "content.jsonl", content)
    cells.E10()
    cells.E14()
    t19, t25 = tables.read_cells("T19"), tables.read_cells("T25")
    for task in config.TASKS:
        orig_row = f"{cells.LBL[task]} | Original"
        assert t19[orig_row, "Mean success, all cells (%)"] == "44.4"
        assert t19[orig_row, "Diagonal mean (%)"] == "100.0"
        assert t19[orig_row, "KFR (%)"] == "80.0"
        for arm in ("Paraphrased by P1", "Paraphrased by P2"):
            row = f"{cells.LBL[task]} | {arm}"
            assert t19[row, "Mean success, all cells (%)"] == "72.2"
            assert t19[row, "Diagonal mean (%)"] == "100.0"
            assert t19[row, "KFR (%)"] == "80.0"
            assert t19[row, "Δ_self kept (% of original)"] == "50"
        default_row = f"{cells.LBL[task]} | Default"
        assert t25[default_row, "Mean success, all cells (%)"] == "44.4"
        assert t25[default_row, "Off-diagonal mean (%)"] == "33.3"
        assert t25[default_row, "Words (mean)"] == "30.0"
        assert t25[default_row, "KFR (%)"] == "80.0"
        for arm in ("Stranger prompt", "Neutral rewrite (P1)", "Schema"):
            row = f"{cells.LBL[task]} | {arm}"
            assert t25[row, "Mean success, all cells (%)"] == "72.2"
            assert t25[row, "Off-diagonal mean (%)"] == "66.7"
            assert t25[row, "Words (mean)"] == "30.0"
            assert t25[row, "KFR (%)"] == "80.0"
            assert t25[row, "Off-diagonal gain vs Default (pp) [95% CI]"].startswith("+33.3 [")


@pytest.mark.parametrize("p2_has_one_complete", [False, True], ids=["p2-incomplete-only", "p2-complete-on-alfworld-only"])
def test_e10_partial_p2_on_one_task_does_not_crash_or_shrink_p1(p2_has_one_complete):
    e4_runs, e10_runs = [], []
    for task in config.TASKS:
        for iid, val in [("item-0", 1.0), ("item-1", 0.0)]:
            e4_runs.extend(_runs("E4", task, iid, "default", lambda w, r, _v=val: _v))
            e10_runs.extend(_runs("E10", task, iid, "para_P1", lambda w, r, _v=val: _v))
    p2_item0 = _runs("E10", "alfworld", "item-0", "para_P2", lambda w, r: 0.25)
    if p2_has_one_complete:
        e10_runs.extend(p2_item0)
        e10_runs.extend(_runs("E10", "alfworld", "item-1", "para_P2", lambda w, r: 0.25)[:-1])
    else:
        e10_runs.extend(p2_item0[:-1])

    io.write_all(config.Paths("E4").runs, e4_runs)
    io.write_all(config.Paths("E10").runs, e10_runs)
    cells.E10()
    t19 = tables.read_cells("T19")

    for task in ("musique", "longmemeval"):
        L = cells.LBL[task]
        assert t19[f"{L} | Original", "Mean success, all cells (%)"] == "50.0"
        assert t19[f"{L} | Paraphrased by P1", "Mean success, all cells (%)"] == "50.0"
        assert (f"{L} | Paraphrased by P2", "Mean success, all cells (%)") not in t19

    if p2_has_one_complete:
        assert t19["T1 ALF | Original", "Mean success, all cells (%)"] == "100.0"
        assert t19["T1 ALF | Paraphrased by P1", "Mean success, all cells (%)"] == "100.0"
        assert t19["T1 ALF | Paraphrased by P2", "Mean success, all cells (%)"] == "25.0"
    else:
        assert t19["T1 ALF | Original", "Mean success, all cells (%)"] == "50.0"
        assert t19["T1 ALF | Paraphrased by P1", "Mean success, all cells (%)"] == "50.0"
        assert ("T1 ALF | Paraphrased by P2", "Mean success, all cells (%)") not in t19


def test_e10_p1_only_uses_sample_zero_and_needs_a_shared_id(monkeypatch):
    task = "alfworld"
    monkeypatch.setattr(config, "TASKS", [task])
    base = _runs("E4", task, "paired", "default", lambda w, r: True)
    other = _runs("E4", task, "other", "default", lambda w, r: False)
    io.write_all(config.Paths("E4").runs, other + base)
    p1 = _runs("E10", task, "paired", "para_P1", lambda w, r: True)
    io.write_all(config.Paths("E10").runs, p1 + [
        {**row, "sample": 1, "success": 0.0} for row in p1
    ] + [{**row, "condition": "para_P2", "budget": "tight"} for row in p1])
    cells.E10()
    t19 = tables.read_cells("T19")
    assert {row for row, col in t19} == {"T1 ALF | Original", "T1 ALF | Paraphrased by P1"}
    assert t19["T1 ALF | Original", "Mean success, all cells (%)"] == "100.0"
    assert t19["T1 ALF | Paraphrased by P1", "Mean success, all cells (%)"] == "100.0"

    io.write_all(config.Paths("E4").runs, other)
    with pytest.raises(RuntimeError, match="No complete paired primary instances"):
        cells.E10()
    assert tables.read_cells("T19") == t19


def test_e14_cli_scores_completed_subset(monkeypatch, capsys, tmp_path):
    orig_tasks = config.TASKS
    task = "musique"
    monkeypatch.setattr(config, "TASKS", [task])
    items = [Instance(task=task, instance_id=iid, split="test", task_statement="", prefix=[]) for iid in ("z", "a")]
    io.write_all(config.instances_path(task, "test"), items)
    protocol.guard("E14", run.exp_cfg("E14"), task, items[:1], 1)
    for exp, cond in [("E4", "default"), ("E10", "para_P1"), ("E14", "schema")]:
        rows, summaries = [], []
        selected = items if exp == "E4" else items[:1]
        for item in selected:
            iid = item.instance_id
            rows.extend(_runs(exp, task, iid, cond, lambda w, r: iid == "z"))
            summaries.extend({"task": task, "instance_id": iid, "writer": w, "condition": SUMMARY_CONDITIONS[cond],
                              "budget": "medium", "n_words": 45} for w in cells.M)
        io.write_all(config.Paths(exp).runs, rows)
        io.write_all(config.Paths(exp).summaries, summaries)
    queue = tmp_path / "queue"
    options = ["--n-items", "1", "--conditions", "schema", "--queue-dir", str(queue)]

    # (i) --stage score defaults to dry-run without --write (does NOT write T25.csv)
    monkeypatch.setattr(sys, "argv", ["enqueue_e14.py", "--stage", "score", *options])
    enqueue_e14.main()
    preview = json.loads(capsys.readouterr().out)
    assert preview["mode"] == "dry-run"
    assert preview["n_items"] == 1
    assert preview["e14_runs_verified"] == 36
    assert not (config.RESULTS / "cells" / "T25.csv").exists()
    assert not queue.exists()

    # (ii) --stage score --write writes T25.csv
    monkeypatch.setattr(sys, "argv", ["enqueue_e14.py", "--stage", "score", "--write", *options])
    enqueue_e14.main()
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "write"
    assert report["n_items"] == 1
    assert report["arms"] == ["Default", "Neutral rewrite (P1)", "Schema"]
    assert tables.read_cells("T25")["T2 MSQ | Default", "Mean success, all cells (%)"] == "100.0"
    assert not queue.exists()

    # (iii) --stage all previews 224 dry-run specs, and --stage all --write exits non-zero refusing stage='all'
    monkeypatch.setattr(config, "TASKS", orig_tasks)
    monkeypatch.setattr(sys, "argv", ["enqueue_e14.py", "--stage", "all", "--queue-dir", str(queue)])
    enqueue_e14.main()
    all_preview = json.loads(capsys.readouterr().out)
    assert all_preview["mode"] == "dry-run"
    assert all_preview["n_specs"] == 224
    assert not queue.exists()

    monkeypatch.setattr(sys, "argv", ["enqueue_e14.py", "--stage", "all", "--write", *options])
    with pytest.raises(RuntimeError, match="stage='all'"):
        enqueue_e14.main()
    proc = subprocess.run(
        [sys.executable, str(config.ROOT / "scripts" / "enqueue_e14.py"), "--stage", "all", "--write", *options],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "stage='all'" in proc.stderr


def test_run_e9_shard_locks_are_per_exp(tmp_path, monkeypatch):
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    io.append(inst_dir / "musique.jsonl", {
        "task": "musique", "instance_id": "m-1", "split": "test", "task_statement": "ts",
        "prefix": [], "history": None, "key_facts": ["Fact alpha"], "probes": [],
        "gold_answer": ["alpha"], "meta": {},
    })
    monkeypatch.setattr(config, "instances_path", lambda t, s="test": inst_dir / f"{t}.jsonl")

    versions = protocol.component_versions("musique")
    for exp_name, scond in [("E4", analyses.SC_DEFAULT), ("E10", "default|P1|S|words|t0.0")]:
        io.append(config.Paths(exp_name).summaries, {
            "exp": exp_name, "condition": scond, "task": "musique", "instance_id": "m-1",
            "writer": "M1", "budget": "medium", "budget_words": 80, "text": "Fact alpha.",
            "raw_text": "Fact alpha.", "n_words": 2, "first_try_ok": True, "truncated": False,
            "transform": "P1" if exp_name == "E10" else None, "sample": 0,
            "component_versions": versions,
        })

    monkeypatch.setattr(run_e9_shard, "LLM", lambda: object())
    monkeypatch.setattr(run_e9_shard.judge, "fact_in_text", lambda *a, **k: True)
    monkeypatch.setattr(run_e9_shard.judge, "claims", lambda *a, **k: ["Fact alpha."])
    monkeypatch.setattr(run_e9_shard.judge, "supported", lambda *a, **k: True)

    lock_dir = config.RESULTS / "E9" / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    e10_lock_path = lock_dir / "content_E10_musique_M1.lock"
    e4_lock_path = lock_dir / "content_E4_musique_M1.lock"

    with e10_lock_path.open("a") as held_e10_lock:
        fcntl.flock(held_e10_lock, fcntl.LOCK_EX)

        e4_out: dict = {}

        def _run_e4():
            try:
                e4_out["n"] = run_e9_shard.run_e9_shard("musique", "M1", workers=1, exps=("E4",))
            except BaseException as exc:  # pragma: no cover
                e4_out["exc"] = exc

        t_e4 = threading.Thread(target=_run_e4, daemon=True)
        t_e4.start()
        t_e4.join(timeout=3.0)
        assert not t_e4.is_alive(), "E4 shard deadlocked behind held E10 lock"
        assert e4_out == {"n": 1}
        assert e4_lock_path.exists()

        e10_out: dict = {}

        def _run_e10():
            try:
                e10_out["n"] = run_e9_shard.run_e9_shard("musique", "M1", workers=1, exps=("E10",))
            except BaseException as exc:  # pragma: no cover
                e10_out["exc"] = exc

        t_e10 = threading.Thread(target=_run_e10, daemon=True)
        t_e10.start()
        t_e10.join(timeout=0.15)
        assert t_e10.is_alive(), "E10 shard did not acquire content_E10 lock"

        fcntl.flock(held_e10_lock, fcntl.LOCK_UN)
        t_e10.join(timeout=3.0)
        assert not t_e10.is_alive()
        assert e10_out == {"n": 1}

    rows = list(io.read(config.RESULTS / "E9" / "content.jsonl"))
    assert {r["condition"] for r in rows} == {analyses.SC_DEFAULT, "default|P1|S|words|t0.0"}


def test_matrix_titles_show_primary_cell_counts():
    assert tables.SPECS["T07"].title == "T2 MSQ success matrix (EM, Medium budget, n = 400 per cell)"
    assert tables.SPECS["T08"].title == "T3 LME success matrix (judge-correct, Medium budget, n = 282 per cell)"
