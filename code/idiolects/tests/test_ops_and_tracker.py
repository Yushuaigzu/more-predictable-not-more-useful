"""Unit tests for A6 ops fixes (run_pilot_queue, server_dev_power) and Dashboard tracker formulas."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_tracker
import enqueue_e3
import enqueue_e4
import run_pilot_queue as rpq
import server_dev_power as sdp


def test_run_pilot_queue_derives_c15_maxseq_for_M5_and_M6(monkeypatch):
    # Test live models.yaml behavior dynamically (held at 1 during E2) AND post-C15 flip (M5=2, M6=4)
    assert rpq.execution_id_for("M1") == rpq.EXECUTION
    assert rpq.execution_id_for("M3") == rpq.EXECUTION
    cur_m5 = rpq.max_num_seqs_for("M5")
    cur_m6 = rpq.max_num_seqs_for("M6")
    assert rpq.execution_id_for("M5") == f"{rpq.EXECUTION}_maxseq{cur_m5}"
    assert rpq.execution_id_for("M6") == f"{rpq.EXECUTION}_maxseq{cur_m6}"
    assert rpq.max_num_seqs_for("M1") == 8

    c15_roster = {k: dict(v) for k, v in rpq.config.models().items()}
    c15_roster["M5"]["max_num_seqs"] = 2
    c15_roster["M6"]["max_num_seqs"] = 4
    monkeypatch.setattr(rpq.config, "models", lambda: c15_roster)
    assert rpq.execution_id_for("M5") == f"{rpq.EXECUTION}_maxseq2"
    assert rpq.execution_id_for("M6") == f"{rpq.EXECUTION}_maxseq4"
    assert rpq.max_num_seqs_for("M5") == 2
    assert rpq.max_num_seqs_for("M6") == 4


def test_server_dev_power_handles_na_and_detects_changed_input_sha(tmp_path, monkeypatch):
    # NA power from C5 degenerate fit -> needs_review, never crashes
    parsed_na = sdp.parse_power_rows(
        [{"task": "longmemeval", "n": "300", "nsim": "500", "power": "NA"}],
        "longmemeval",
        [300],
    )
    assert parsed_na == {"state": "needs_review", "estimates": {"300": None}}

    parsed_ok = sdp.parse_power_rows(
        [{"task": "alfworld", "n": "300", "nsim": "500", "power": "0.848"}],
        "alfworld",
        [300],
    )
    assert parsed_ok == {"state": "done", "estimates": {"300": 0.848}}

    # Stale final.json with outdated input_sha256 must NOT silently return early
    ops = tmp_path / "operations"
    area = tmp_path / "E2/calibration/power_feasibility"
    e1 = tmp_path / "E1/musique_source_v2"
    e2 = tmp_path / "E2"
    for d in (ops, area, e1, e2):
        d.mkdir(parents=True, exist_ok=True)
    (ops / "continuous_reported.json").write_text(json.dumps({"scored": True}))
    (e1 / "final.json").write_text(json.dumps({"unique_questions": 152, "dev_frozen": 60}))
    (e2 / "glmm_input.csv").write_text("task,y\nalfworld,1\n")

    monkeypatch.setattr(sdp.config, "RESULTS", tmp_path)
    monkeypatch.setattr(sdp, "OPS", ops)
    monkeypatch.setattr(sdp, "AREA", area)
    monkeypatch.setattr(sdp.protocol, "validate_complete", lambda exp: 1)

    old_plan = dict(sdp.build_plan(e2 / "glmm_input.csv"), input_sha256="stale_sha")
    (area / "plan.json").write_text(json.dumps(old_plan))
    (area / "final.json").write_text(json.dumps(dict(phase="done", **old_plan)))

    with pytest.raises(RuntimeError, match="Scored pilot inputs changed"):
        sdp.main()

    # Matching full plan (incl. power_r_sha256, C9 LME sizes & musique_capacity) returns cleanly
    fresh_plan = sdp.build_plan(e2 / "glmm_input.csv")
    assert fresh_plan["power_r_sha256"]
    assert fresh_plan["sizes"]["longmemeval"] == [282, 376, 414]
    (area / "plan.json").write_text(json.dumps(fresh_plan))
    (area / "final.json").write_text(json.dumps(dict(phase="done", **fresh_plan)))
    sdp.main()

    # Changing power_r_sha256 (e.g. post-C5 power.R) must NOT silently return stale final.json
    stale_r = dict(fresh_plan, power_r_sha256="old_power_r")
    (area / "plan.json").write_text(json.dumps(stale_r))
    (area / "final.json").write_text(json.dumps(dict(phase="done", **stale_r)))
    with pytest.raises(RuntimeError, match="Scored pilot inputs changed"):
        sdp.main()


def test_dashboard_status_formula_propagates_sheet_blocked_and_gate_n():
    f = build_tracker.dashboard_status_formula(6, "E1", 14, 17)
    assert 'COUNTIF(\'E1\'!C14:C17,"Blocked")>0' in f
    assert 'COUNTIF(\'E1\'!C14:C17,"In progress")>0' in f
    assert 'N6="N"' in f
    assert 'LEN(P6)>0' in f
    assert 'AND(I6=J6,K6=L6,N6="Y")' in f


def test_enqueue_e3_specs_and_prereg_gate(tmp_path, monkeypatch):
    # Test live models.yaml (C18/C18b/C18c: M4=4, M5=1, M6=2) AND dynamic roster override
    c15_roster = {k: dict(v) for k, v in enqueue_e3.config.models().items()}
    c15_roster["M4"].pop("max_num_seqs", None)
    c15_roster["M5"]["max_num_seqs"] = 2
    c15_roster["M6"]["max_num_seqs"] = 4
    monkeypatch.setattr(enqueue_e3.config, "models", lambda: c15_roster)

    specs = enqueue_e3.build_e3_specs(priority=20, include_judge=False)
    assert len(specs) == 36  # 6 matrix readers x 3 tasks x 2 bounds (none, full)
    names = {s["name"] for s in specs}
    assert len(names) == 36
    assert "e3_bounds_alfworld_full_M5" in names
    assert "e3_bounds_musique_none_M1" in names

    by_name = {s["name"]: s for s in specs}
    # C15: M5 uses max_num_seqs=2 (--workers 2), M6 uses max_num_seqs=4 (--workers 4)
    for m, want_seqs in (("M5", 2), ("M6", 4)):
        s = by_name[f"e3_bounds_alfworld_full_{m}"]
        assert s["max_num_seqs"] == want_seqs
        assert s["cmd"][s["cmd"].index("--workers") + 1] == str(want_seqs)
        assert s["reuse_group"] == f"e3_bounds_{m}"
        assert "--defer-judge" in s["cmd"]
    # Batched models use max_num_seqs=8, --workers 8
    s_m1 = by_name["e3_bounds_musique_full_M1"]
    assert s_m1["max_num_seqs"] == 8
    assert s_m1["cmd"][s_m1["cmd"].index("--workers") + 1] == "8"
    # Rule R1: all 36 E3 specs have distinct SQLite caches
    assert len({s["env"]["IDIOLECTS_CACHE"] for s in specs}) == 36

    # Server runtime sync check requires file to exist and all 6 matrix models to match exact execution_id
    with pytest.raises(RuntimeError, match="Missing required server runtime manifest"):
        enqueue_e3.verify_server_runtime_synced(repo_root=tmp_path)
    (tmp_path / "operations").mkdir(parents=True, exist_ok=True)
    base_eid = enqueue_e3.BASE_EXECUTION_ID
    (tmp_path / "operations/server-runtime.json").write_text(json.dumps({
        "M1": {"execution_id": base_eid},
        "M2": {"execution_id": base_eid},
        "M3": {"execution_id": base_eid},
        "M4": {"execution_id": base_eid},
        "M5": {"execution_id": f"{base_eid}_maxseq1"},
        "M6": {"execution_id": f"{base_eid}_maxseq4"},
    }))
    with pytest.raises(RuntimeError, match="_maxseq2"):
        enqueue_e3.verify_server_runtime_synced(repo_root=tmp_path)
    (tmp_path / "operations/server-runtime.json").write_text(json.dumps({
        "M1": {"execution_id": base_eid},
        "M2": {"execution_id": base_eid},
        "M3": {"execution_id": base_eid},
        "M4": {"execution_id": base_eid},
        "M5": {"execution_id": f"{base_eid}_maxseq2"},
        "M6": {"execution_id": f"{base_eid}_maxseq4"},
    }))
    enqueue_e3.verify_server_runtime_synced(repo_root=tmp_path)

    # Also verify live C18/C18b/C18c roster (M4=4, M5=1, M6=2)
    monkeypatch.undo()
    assert enqueue_e3.expected_execution_id("M4") == f"{base_eid}_maxseq4"
    assert enqueue_e3.expected_execution_id("M5") == f"{base_eid}_maxseq1"
    assert enqueue_e3.expected_execution_id("M6") == f"{base_eid}_maxseq2"
    monkeypatch.setattr(enqueue_e3.config, "models", lambda: c15_roster)

    # Judge option adds 1 spec
    specs_with_j = enqueue_e3.build_e3_specs(priority=20, include_judge=True)
    assert len(specs_with_j) == 37
    assert specs_with_j[-1]["name"] == "e3_judge_lme" and specs_with_j[-1]["model"] == "J"

    # Gate blocks --write when prereg-v1 tag is absent
    monkeypatch.setattr(enqueue_e3, "has_git_tag", lambda tag, repo_root=None: False)
    with pytest.raises(RuntimeError, match="prereg-v1"):
        enqueue_e3.enqueue_e3(write=True, queue_dir=tmp_path / "q")
    assert not (tmp_path / "q").exists()

    # Gate blocks --write when test splits have wrong count or wrong SHA-256
    monkeypatch.setattr(enqueue_e3, "has_git_tag", lambda tag, repo_root=None: True)
    monkeypatch.setattr(enqueue_e3.config, "DATA", tmp_path / "data")
    for t in enqueue_e3.config.TASKS:
        p = enqueue_e3.config.instances_path(t, "test")
        p.parent.mkdir(parents=True, exist_ok=True)
        need = int(enqueue_e3.config.task_cfg(t)["n_test"])
        p.write_text('{"instance_id":"x"}\n' * need)
    with pytest.raises(RuntimeError, match="SHA-256"):
        enqueue_e3.enqueue_e3(write=True, queue_dir=tmp_path / "q")

    # --include-judge blocks when LME reader jobs are not all done
    monkeypatch.setattr(enqueue_e3, "verify_release_gates", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="before all 12 LME E3 reader jobs finish"):
        enqueue_e3.enqueue_e3(write=True, include_judge=True, queue_dir=tmp_path / "q", ops_dir=tmp_path / "ops")

    # Dry-run succeeds without touching disk
    dry = enqueue_e3.enqueue_e3(write=False, queue_dir=tmp_path / "q")
    assert len(dry) == 36
    assert not (tmp_path / "q").exists()


def test_enqueue_e4_specs_sharding_r1_caches_and_gates(tmp_path, monkeypatch):
    c15_roster = {k: dict(v) for k, v in enqueue_e4.config.models().items()}
    c15_roster["M5"]["max_num_seqs"] = 2
    c15_roster["M6"]["max_num_seqs"] = 4
    monkeypatch.setattr(enqueue_e4.config, "models", lambda: c15_roster)

    # Write wave: 6 writers x 3 tasks = 18 specs
    w_specs = enqueue_e4.build_e4_write_specs()
    assert len(w_specs) == 18
    assert len({s["env"]["IDIOLECTS_CACHE"] for s in w_specs}) == 18
    w_by = {s["name"]: s for s in w_specs}
    assert w_by["e4_write_longmemeval_M5"]["max_num_seqs"] == 2
    assert w_by["e4_write_longmemeval_M5"]["cmd"][w_by["e4_write_longmemeval_M5"]["cmd"].index("--workers") + 1] == "2"
    assert w_by["e4_write_longmemeval_M6"]["max_num_seqs"] == 4
    assert w_by["e4_write_alfworld_M1"]["max_num_seqs"] == 8

    # Read wave: ALF (36) + MSQ (36) + LME (12 M5/M6 sharded + 4 M1-M4 whole) = 88 specs
    r_specs = enqueue_e4.build_e4_read_specs()
    assert len(r_specs) == 88
    assert len({s["env"]["IDIOLECTS_CACHE"] for s in r_specs}) == 88
    r_by = {s["name"]: s for s in r_specs}
    assert "--writer" in r_by["e4_read_alfworld_M5_wM1"]["cmd"]
    assert "--writer" in r_by["e4_read_longmemeval_M6_wM3"]["cmd"]
    assert "--writer" not in r_by["e4_read_longmemeval_M1"]["cmd"]
    assert r_by["e4_read_musique_M5_wM2"]["max_num_seqs"] == 2
    assert r_by["e4_read_musique_M6_wM2"]["max_num_seqs"] == 4

    # Judge wave: 1 spec
    j_specs = enqueue_e4.build_e4_judge_specs()
    assert len(j_specs) == 1 and j_specs[0]["name"] == "e4_judge_lme"
    # Across all three E4 waves, all 107 caches are globally distinct (Rule R1)
    all_caches = [s["env"]["IDIOLECTS_CACHE"] for s in w_specs + r_specs + j_specs]
    assert len(set(all_caches)) == 107

    # Dry-run never writes to disk
    dry = enqueue_e4.enqueue_e4(stage="write", write=False, queue_dir=tmp_path / "q")
    assert len(dry) == 18 and not (tmp_path / "q").exists()

    # Gate blocks --write when E3 is incomplete
    monkeypatch.setattr(enqueue_e4, "verify_release_gates", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="before all 37 E3 jobs finish"):
        enqueue_e4.enqueue_e4(stage="write", write=True, queue_dir=tmp_path / "q", ops_dir=tmp_path / "ops", results_dir=tmp_path / "res")

    # Mark all 37 E3 jobs done -> still blocked until validate_complete("E3") & passing bounds_gate.json
    ops = tmp_path / "ops"
    for s in enqueue_e3.build_e3_specs(include_judge=True):
        d = ops / s["name"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps({"state": "done"}))
    monkeypatch.setattr(enqueue_e4.protocol, "validate_complete", lambda exp: 12000)
    with pytest.raises(RuntimeError, match="bounds_gate.json"):
        enqueue_e4.enqueue_e4(stage="write", write=True, queue_dir=tmp_path / "q", ops_dir=ops, results_dir=tmp_path / "res")

    # Failing bounds_gate.json still blocks E4
    e3_dir = tmp_path / "res/E3"
    e3_dir.mkdir(parents=True, exist_ok=True)
    (e3_dir / "bounds_gate.json").write_text(json.dumps({"all_full_gt_none": False, "n_failures": 1, "failures": [{"task": "alfworld", "reader": "M3"}]}))
    with pytest.raises(RuntimeError, match="Full > None gate did not pass"):
        enqueue_e4.enqueue_e4(stage="write", write=True, queue_dir=tmp_path / "q", ops_dir=ops, results_dir=tmp_path / "res")

    # Passing bounds_gate.json unlocks E4 write wave
    (e3_dir / "bounds_gate.json").write_text(json.dumps({"all_full_gt_none": True, "n_failures": 0, "failures": []}))
    written = enqueue_e4.enqueue_e4(stage="write", write=True, queue_dir=tmp_path / "q", ops_dir=ops, results_dir=tmp_path / "res")
    assert len(written) == 18 and len(list((tmp_path / "q").glob("*.json"))) == 18

    # Read wave blocked until writers done
    with pytest.raises(RuntimeError, match="before writers finish"):
        enqueue_e4.enqueue_e4(stage="read", write=True, tasks=("alfworld",), queue_dir=tmp_path / "q2", ops_dir=ops, results_dir=tmp_path / "res")

    # Judge wave blocked until all 16 LME readers done AND all expected LME run keys exist in E4/runs.jsonl
    with pytest.raises(RuntimeError, match="before all 16 LME E4 reader jobs finish"):
        enqueue_e4.enqueue_e4(stage="judge", write=True, queue_dir=tmp_path / "q3", ops_dir=ops, results_dir=tmp_path / "res")

    for s in enqueue_e4.build_e4_read_specs(tasks=("longmemeval",)):
        d = ops / s["name"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps({"state": "done"}))
    monkeypatch.setattr(enqueue_e4.config, "DATA", tmp_path / "data")
    lme_p = enqueue_e4.config.instances_path("longmemeval", "test")
    lme_p.parent.mkdir(parents=True, exist_ok=True)
    lme_p.write_text('{"instance_id":"lme_1"}\n')
    e4_runs = tmp_path / "res/E4/runs.jsonl"
    e4_runs.parent.mkdir(parents=True, exist_ok=True)
    e4_runs.write_text("")
    with pytest.raises(RuntimeError, match="36/36 expected E4 LME run keys missing"):
        enqueue_e4.enqueue_e4(stage="judge", write=True, queue_dir=tmp_path / "q3", ops_dir=ops, results_dir=tmp_path / "res")

    # Populate all 36 versioned LME run keys -> judge wave succeeds
    ver = enqueue_e4.protocol.component_versions("longmemeval")
    matrix = enqueue_e4.config.model_group("matrix")
    rows = [
        json.dumps({
            "condition": "default", "task": "longmemeval", "instance_id": "lme_1",
            "writer": w, "reader": r, "budget": "medium", "sample": 0,
            "component_versions": ver,
        })
        for w in matrix for r in matrix
    ]
    e4_runs.write_text("\n".join(rows) + "\n")
    j_written = enqueue_e4.enqueue_e4(stage="judge", write=True, queue_dir=tmp_path / "q3", ops_dir=ops, results_dir=tmp_path / "res")
    assert len(j_written) == 1 and (tmp_path / "q3/e4_judge_lme.json").is_file()


def test_c20b_x2_x3_serving_config():
    import shlex
    from scripts import enqueue_e15, run_pilot_queue, tier1_common

    roster = enqueue_e15.config.models()
    assert roster["X2"]["max_num_seqs"] == 1
    assert roster["X3"]["max_num_seqs"] == 1
    assert tier1_common.model_max_num_seqs("X2", roster) == 1
    assert tier1_common.model_max_num_seqs("X3", roster) == 1
    x2_flags = shlex.split(roster["X2"]["vllm_args"])
    assert "--no-enable-prefix-caching" in x2_flags
    assert x2_flags[x2_flags.index("--generation-config") + 1] == "vllm"
    assert run_pilot_queue.execution_id_for("X2").endswith("_maxseq1_nopc_vllmcfg")
    assert run_pilot_queue.execution_id_for("X3").endswith("_maxseq1")
    for s in enqueue_e15.build_e15_det_specs() + enqueue_e15.build_e15_write_specs():
        assert s["max_num_seqs"] == 1
        assert s["cmd"][s["cmd"].index("--workers") + 1] == "1"



