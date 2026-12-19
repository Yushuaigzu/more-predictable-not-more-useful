"""Offline E16 and Tier-2 coordinator tests. All mutable paths live under tmp_path."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from functools import partial
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import pytest

from idiolects import agent, config, judge, metrics, protocol, reader, run, tables, writer
from idiolects.conditions import Condition
from idiolects.llm import Cache, LLM
from idiolects.schemas import Instance, Step, io, load_instances
from scripts import advance_tier2_stages as advance, enqueue_e16 as queue, idle_pool
from scripts import run_e16_prep as prep, tier1_common, tier2_common


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.delenv("IDIOLECTS_MODEL_RUNTIME", raising=False)
    monkeypatch.setattr(tier1_common, "SERVER_RUNTIME_PATH", tmp_path / "runtime.json")
    monkeypatch.setattr(metrics, "bootstrap", partial(metrics.bootstrap, n_boot=8))


@pytest.mark.parametrize("chunk_size", [None, 8191], ids=["single-write", "short-writes"])
def test_io_append_large_records(tmp_path, monkeypatch, chunk_size):
    path = tmp_path / "records.jsonl"
    records = [{"id": i, "text": "記録\n" * 6000} for i in range(2)]
    lines = [(json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8") for rec in records]
    write = os.write
    sizes = []

    def write_chunk(fd, data):
        sizes.append(len(data))
        return write(fd, data[:chunk_size])

    monkeypatch.setattr(os, "write", write_chunk)
    for rec, line in zip(records, lines):
        assert len(line) > 32 * 1024
        sizes.clear()
        io.append(path, rec)
        assert sizes == list(range(len(line), 0, -(chunk_size or len(line))))
    assert path.read_bytes() == b"".join(lines)
    assert list(io.read(path)) == records


def test_all_chat_entry_points_keep_native_caps_and_cache_keys(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "model.sqlite")
    llm = LLM(cache=cache)
    sent = []
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content="<think>private</think>Thought: done\nAction: look"), finish_reason="stop")], model_dump=lambda: {})

    def create(**kwargs):
        sent.append(deepcopy(kwargs))
        return reply

    endpoint = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "_client", lambda mid: endpoint)
    monkeypatch.setenv("IDIOLECTS_DEFER_JUDGE", "1")
    mem = Instance("longmemeval", "lme1", "test", "", [], meta={"question_date": "today", "question": "Where?"})
    task = SimpleNamespace(name="longmemeval", kind="memory")
    env = SimpleNamespace(step=lambda action: ("ok", True), won=lambda: True, final_answer="done")
    before = config.models()
    for mid in ["X1", *config.model_group("matrix"), "S", "J", "P1", "P2", "X2", "X3"]:
        writer._generate(llm, mid, "Write in 120 words.", 120, "words", Condition(), 0)
        ans = reader.read(llm, task, mem, mid, "notes", Condition(), exp="E16", writer=mid, budget="medium").answer
        assert ans.startswith("Thought:") and agent.run_react(llm, mid, "system", "act", env, 2).won
        for actual, native in zip(sent[-3:], [360, 128, 256]):
            limit = 8192 if mid == "X1" else native
            assert actual["max_tokens"] == limit
            model = before[mid]
            extra = dict(model.get("extra_body") or {})
            if model.get("chat_kwargs"):
                extra["chat_template_kwargs"] = model["chat_kwargs"]
            payload = dict(kind="chat", messages=actual["messages"], max_tokens=limit, temperature=0.0,
                           top_p=1.0, stop=None, extra=extra, sample=0)
            historical_key = hashlib.sha256(json.dumps(dict(hf_id=model["hf_id"], rev=model["revision"],
                                              execution_id=model.get("execution_id"), **payload), sort_keys=True).encode()).hexdigest()
            assert cache.get(historical_key)["request"] == payload
    llm.chat("X1", [{"role": "user", "content": "long"}], max_tokens=9000)
    assert sent[-1]["max_tokens"] == 9000


def _instances(t, n):
    out = []
    for i in range(n):
        meta = {}
        iid = f"{t}-{i}"
        if t == prep.LME:
            if i == 0:
                iid += "_abs"
            meta = {"question": iid, "question_type": "single-session-user", "abstention": i == 0,
                    "group": "Abstention" if i == 0 else "Information extraction", "question_date": "today"}
        if t == "alfworld":
            meta = {"cut": "early" if i % 2 == 0 else "late"}
        if t == "musique":
            meta = {"hops": 3}
        out.append(Instance(t, iid, "test", "task", [], gold_answer=["gold"], meta=meta))
    return out


def _populate_e4(n, prefix):
    matrix = config.model_group("matrix")
    fp = judge.lme_fingerprint()
    sums, runs = [], []
    for t in config.TASKS:
        items = _instances(t, n)
        io.write_all(config.instances_path(t, "test"), items)
        for i, inst in enumerate(items):
            for w in matrix:
                common = dict(exp="E4", task=t, instance_id=inst.instance_id, writer=w, sample=0,
                              budget="medium", component_versions=protocol.component_versions(t))
                sums.append(dict(common, condition=prep.DEFAULT_SUMMARY, text="notes"))
                for r in matrix:
                    success = float((w == r) == (i < prefix and not inst.meta.get("abstention")))
                    runs.append(dict(common, condition="default", reader=r, success=success, answer="gold",
                                     meta={"judge": fp} if t == prep.LME else {}))
    io.write_all(config.RESULTS / "E4/summaries.jsonl", sums)
    io.write_all(config.RESULTS / "E4/runs.jsonl", runs)


def _limit(monkeypatch, n):
    native = run.exp_cfg

    def cfg(exp, variant=None):
        value = native(exp, variant)
        return dict(value, n_per_task=n) if exp in ("E16", "E17") else value
    monkeypatch.setattr(run, "exp_cfg", cfg)


def _arg(spec, name):
    cmd = spec["cmd"]
    return cmd[cmd.index(name) + 1]


def test_r6_seed_frontier_native_judge_and_paired_t27(monkeypatch):
    n = 150
    _populate_e4(n + 1, prefix=n)
    root = config.RESULTS / "E16_R6"
    preview = prep.seed_e16_from_e4("R6")
    assert (preview["summaries_seeded"], preview["runs_seeded"]) == (2700, 16200)
    assert not root.exists()
    actual = prep.seed_e16_from_e4("R6", write=True)
    assert (actual["summaries_added"], actual["runs_added"]) == (2700, 16200)
    again = prep.seed_e16_from_e4("R6", write=True)
    assert (again["summaries_added"], again["runs_added"]) == (0, 0)
    for t in config.TASKS:
        run._guard_task("E16", "R6", run.exp_cfg("E16", "R6"), t, n)
        assert json.loads((root / f"protocol_{t}.json").read_text())["smoke_limit"] == n
    specs = queue.build_e16_read_specs("R6", x1_max_seqs=2)
    matrix = run.exp_cfg("E16", "R6")["writers"]
    assert len(specs) == 39
    for t in config.TASKS:
        pairs = {(_arg(s, "--writer"), s["model"]) for s in specs if s["task"] == t}
        assert pairs == {(w, r) for w in matrix for r in matrix if "X1" in (w, r)}
    assert all(_arg(s, "--limit") == "150" and "--defer-judge" in s["cmd"] for s in specs)
    assert all(s["max_num_seqs"] == 2 for s in specs if s["model"] == "X1")
    assert [s["model"] for s in queue.build_e16_write_specs("R6")] == ["X1"] * 3
    with pytest.raises(RuntimeError, match="Incomplete"):
        queue.score_e16("R6", write=True)
    assert not (config.RESULTS / "cells/T27.csv").exists()

    old_s = list(io.read(root / "summaries.jsonl"))
    old_r = list(io.read(root / "runs.jsonl"))
    new_s, new_r = [], []
    for t in config.TASKS:
        for item in run.instances(t, "test", n=n):
            shared = dict(exp="E16", task=t, instance_id=item.instance_id, budget="medium", sample=0,
                          component_versions=protocol.component_versions(t))
            new_s.append(dict(shared, writer="X1", text="notes", condition=prep.DEFAULT_SUMMARY))
            for w in matrix:
                for r in matrix:
                    if "X1" in (r, w):
                        new_r.append(dict(shared, writer=w, reader=r, condition="default", answer=str(int(w == r)),
                                          success=None if t == prep.LME else float(w == r), meta={}))
    io.write_all(root / "summaries.jsonl", [*old_s, *new_s])
    io.write_all(root / "runs.jsonl", [*old_r, *new_r])
    assert len(new_s) == 450 and len(new_r) == 5850
    with pytest.raises(RuntimeError, match="unjudged"):
        queue.score_e16("R6", write=True)
    judged = []

    def label(llm, q, gold, answer, kind, abstain):
        judged.append(q)
        return answer == "1"
    monkeypatch.setattr(run, "LLM", lambda: object())
    monkeypatch.setattr(judge, "lme_correct", label)
    run.stage_judge("E16", "R6", 1)
    assert len(judged) == 1950
    preview = queue.enqueue_e16(variant="R6", stage="score")
    assert preview["primary_items"] == {"alfworld": 150, "musique": 150, prep.LME: 149}
    assert not (config.RESULTS / "cells/T27.csv").exists()
    queue.enqueue_e16(variant="R6", stage="score", write=True)
    values = tables.read_cells("T27")
    for t in config.TASKS:
        for lab in (queue.REFERENCE_ROW, queue.cells.R_ROWS["R6"]):
            assert values[lab, config.TASK_LABEL[t]] == "+100.0 [+100.0, +100.0]"
    assert values[queue.cells.R_ROWS["R6"], queue.SIGN_COLUMN] == "Y"


def test_all_specs_r2_full_and_lme_reuse(tmp_path, monkeypatch):
    det, = queue.build_e16_det_specs()
    assert (det["name"], det["max_num_seqs"]) == ("e16_r6_det_X1", 4)
    assert queue.build_e16_det_specs(x1_max_seqs=1)[0]["max_num_seqs"] == 1
    pool_specs = [det]
    sources = queue.enqueue_e16(variant="R2", stage="source", source_shards=3)
    assert [s["name"] for s in sources] == ["e16_r2_source_alfworld", *[f"e16_r2_source_musique_shard_{i:02d}" for i in range(3)]]
    assert all(s["model"] == "M2" and "--write" in s["cmd"] for s in sources)
    pool_specs.extend(sources)
    ops = tmp_path / "pool"
    for v, n_write, n_read in [("R2", 18, 93), ("R4", 18, 93), ("R5", 0, 93), ("R6", 3, 39), ("R7", 18, 93)]:
        writes = queue.enqueue_e16(variant=v, stage="write", ops_dir=ops)
        reads = queue.enqueue_e16(variant=v, stage="read", ops_dir=ops)
        judges = queue.enqueue_e16(variant=v, stage="judge", ops_dir=ops)
        assert len(writes) == n_write and len(reads) == n_read
        assert [s["name"] for s in judges] == [f"e16_{v.lower()}_judge_lme"]
        assert all(_arg(s, "--variant") == v and _arg(s, "--exp") == "E16" for s in writes + reads + judges)
        pool_specs.extend(writes + reads + judges)
    assert not ops.exists() and not config.RESULTS.exists() and not config.DATA.exists()
    tier1_common.assert_unique_caches(pool_specs)
    monkeypatch.setattr(idle_pool, "OPS", ops)
    tier1_common.write_specs(pool_specs, ops / "queue")
    assert all(idle_pool.read_queue_spec(s["name"]) == s for s in pool_specs)
    for opt in (dict(tasks=prep.AGENT_TASKS), dict(reuse_lme=True)):
        assert len(queue.enqueue_e16(variant="R2", stage="write", **opt)) == 12
        assert len(queue.enqueue_e16(variant="R2", stage="read", **opt)) == 72
        assert queue.enqueue_e16(variant="R2", stage="judge", **opt) == []


def test_r2_seed_and_source_cohorts_r5_reuses_only_summaries(monkeypatch):
    _limit(monkeypatch, 3)
    _populate_e4(5, prefix=3)
    r2 = config.RESULTS / "E16_R2"
    prep.seed_e16_from_e4("R2", write=True)
    assert len(list(io.read(r2 / "runs.jsonl"))) == 3 * 36
    cond, = run.exp_cfg("E16", "R2")["conditions"]
    srows = list(io.read(r2 / "summaries.jsonl"))
    assert len(srows) == 18 and {s["condition"] for s in srows} == {cond.summary_condition}
    assert cond.summary_condition == "default|-|M2|words|t0.0"
    sums = list(srows)
    runs = list(io.read(r2 / "runs.jsonl"))
    assert all(r["condition"] == "src_M2" and r["meta"]["judge"] == judge.lme_fingerprint() for r in runs)
    assert not (r2 / "protocol_musique.json").exists()
    for t in prep.AGENT_TASKS:
        items = _instances(t, 3)
        for it in items:
            it.instance_id = "M2-" + it.instance_id
        io.write_all(config.instances_path(t, "test_srcM2"), items)
        run._guard_task("E16", "R2", run.exp_cfg("E16", "R2"), t, 3)
        for it in items:
            for w in queue.cells.M:
                sm = dict(exp="E16", task=t, instance_id=it.instance_id, writer=w, sample=0, budget="medium",
                          component_versions=protocol.component_versions(t))
                sums.append(dict(sm, condition=cond.summary_condition, text="M2 trace"))
                runs.extend(dict(sm, condition=cond.name, reader=r, success=float(w == r)) for r in queue.cells.M)
    io.write_all(r2 / "runs.jsonl", runs)
    io.write_all(r2 / "summaries.jsonl", sums)
    rep = queue.score_e16("R2", write=True)
    assert rep["shared_ids_with_e4"] == {"alfworld": 0, "musique": 0, prep.LME: 3}
    assert all(s["task"] != prep.LME for s in queue.enqueue_e16(variant="R2", stage="read"))
    run._guard_task("E16", "R5", run.exp_cfg("E16", "R5"), "alfworld", None)
    r5 = prep.seed_e16_from_e4("R5", write=True)
    assert r5["summaries_added"] == 3 * 3 * 6 and r5["runs_seeded"] == 0
    assert not (config.RESULTS / "E16_R5/runs.jsonl").exists()
    assert all(("--limit" in s["cmd"]) == (s["task"] != "alfworld") for s in queue.build_e16_read_specs("R5"))
    # Replacing a selected E4 judgment with another rubric must never re-seed an arm.
    io.update_all(config.RESULTS / "E4/runs.jsonl", lambda r: dict(r, meta={}) if r["task"] == prep.LME else r)
    with pytest.raises(RuntimeError, match="fingerprint"):
        prep.seed_e16_from_e4("R2", write=True)


def test_source_workers_resume_disjoint_shards_and_publish_atomically(monkeypatch):
    _limit(monkeypatch, 4)
    # Real source selection and publication with a deterministic stand-in for model episodes.
    get_task = prep.tasks.get
    source_tasks = {t: get_task(t) for t in prep.AGENT_TASKS}
    for task in source_tasks.values():
        task.cfg = dict(task.cfg, n_dev=1)
    monkeypatch.setattr(prep.tasks, "get", source_tasks.__getitem__)
    games = [f"/new/json_2.1.1/valid_seen/game{i}/game.tw-pddl" for i in range(5)]
    monkeypatch.setattr(source_tasks["alfworld"], "gamefiles", lambda: games)
    alf_pilot = Instance("alfworld", "pilot-c1", "dev", "goal", [], meta={"gamefile": games[0].replace("/new/", "/old/")})
    io.write_all(config.instances_path("alfworld", "dev"), [alf_pilot])
    dev = [{"id": f"d{i}", "question": q} for i, q in enumerate(["Pilot?", "question A", "question B"])]
    train = [{"id": f"t{i}", "question": q} for i, q in enumerate(["PILOT!", "question A", "question C", "question D", "question E"])]
    msq_pilot = Instance("musique", "msq-d0", "dev", "question", [], meta={"raw": dev[0]})
    io.write_all(config.instances_path("musique", "dev"), [msq_pilot])
    monkeypatch.setattr(source_tasks["musique"], "load_raw", lambda: list(dev))
    monkeypatch.setattr(prep, "_train_candidates", lambda task: list(train))
    monkeypatch.setattr(prep, "LLM", lambda: object())
    solved = []

    def solve(task, llm, candidate):
        assert candidate != games[0]
        solved.append(candidate)
        ep = agent.Episode(steps=[Step("thought", "look", "ok")] * 12, won=True)
        if task.name == "alfworld":
            items = [Instance(task.name, f"{candidate}-{cut}", "", "goal", [],
                              meta={"gamefile": candidate, "cut": cut}) for cut in ("early", "late")]
        else:
            split, raw = candidate
            assert prep.norm_question(raw["question"]) != "pilot"
            items = [Instance(task.name, f"msq-{raw['id']}", "", "question", [],
                              meta={"raw": raw, "hops": 3, "source_split": split})]
        return "eligible", ep, items

    monkeypatch.setattr(prep, "_solve", solve)
    prep.source_shard("alfworld", workers=2)
    prep.source_shard("musique", index=1, shards=2, workers=2)
    with pytest.raises(FileNotFoundError):
        prep.finalize_source(write=True)
    assert not config.instances_path("alfworld", "test_srcM2").exists()
    before = len(solved)
    prep.source_shard("musique", index=1, shards=2, workers=2)
    assert len(solved) == before
    prep.source_shard("musique", index=0, shards=2, workers=2)
    prep.finalize_source()
    assert not config.instances_path("musique", "test_srcM2").exists()
    report = prep.finalize_source(write=True)
    files = {t: config.instances_path(t, "test_srcM2") for t in prep.AGENT_TASKS}
    stamps = [p.stat().st_mtime_ns for p in files.values()]
    assert prep.finalize_source(write=True) == report
    assert [p.stat().st_mtime_ns for p in files.values()] == stamps
    assert len({i.meta["gamefile"] for i in load_instances(files["alfworld"])}) == 2
    msq = load_instances(files["musique"])
    assert len({i.meta["raw"]["question"] for i in msq}) == 4
    assert {i.meta["source_split"] for i in msq} == {"dev", "train"}
    assert all(i.split == "test" and i.meta["source"] == "M2" for i in msq)
    bad = [asdict(i) for i in msq]
    bad[0]["task_statement"] = "Previously frozen output"
    io.write_all(files["musique"], bad)
    with pytest.raises(RuntimeError, match="conflicts"):
        prep.finalize_source(write=True)
    assert list(io.read(files["musique"])) == bad


def test_m2_musique_worker_uses_real_eligibility_and_split():
    task = prep.tasks.get("musique")
    facts = ["Mercury", "Venus", "Saturn", "Uranus"]
    ex = {"id": "test", "question": "Where?", "answer": "Albion",
          "paragraphs": [{"title": fact, "paragraph_text": fact} for fact in facts],
          "question_decomposition": [{"question": fact, "answer": fact, "paragraph_support_idx": i}
                                     for i, fact in enumerate(facts[:3])]}
    actions = iter(["search[Mercury]", "search[Saturn]", "answer[Albion]"])
    def chat(model, messages, **kwargs):
        assert model == "M2"
        return "Thought: continue\nAction: " + next(actions)

    why, ep, items = prep._solve(task, SimpleNamespace(chat=chat), ("train", ex))
    assert why == "eligible" and ep.won and not ep.parse_failures
    assert len(items) == 1 and items[0].instance_id == "msq-test"
    assert items[0].meta["source_split"] == "train" and items[0].meta["hops"] == 3


def _status(ops, specs, state="done"):
    for s in specs:
        prep.write_json(ops / s["name"] / "status.json", {"state": state})


def _fill(tid, rows=None):
    spec = tables.SPECS[tid]
    labels = [spec.row_key(r) for r in spec.rows] if rows is None else rows
    tables.write_cells(tid, {(r, c): "1" for r in labels for c in spec.cols[spec.n_label_cols:]})


def test_find_rscript_search_order_and_glmm(tmp_path, monkeypatch):
    monkeypatch.setattr(advance, "ROOT", tmp_path / "idiolects")
    override = tmp_path / "override/Rscript"
    server = tmp_path / "environments/r/bin/Rscript"
    workstation = tmp_path / "workstation/Rscript"
    on_path = tmp_path / "bin/Rscript"
    monkeypatch.setattr(tier2_common, "_WORKSTATION_RSCRIPT", workstation)
    monkeypatch.setenv("RSCRIPT_BIN", str(override))
    monkeypatch.setenv("PATH", str(on_path.parent))
    candidates = [override, server, workstation, on_path]
    for path in candidates:
        path.parent.mkdir(parents=True)
        path.touch(mode=0o755)

    commands = []
    monkeypatch.setattr(advance, "_external", commands.append)
    advance.glmm("E7")
    assert commands == [[str(override), "analysis/glmm.R", "E7"]]
    for path in candidates:
        assert advance._find_rscript() == path
        path.unlink()
    with pytest.raises(FileNotFoundError, match="RSCRIPT_BIN"):
        advance._find_rscript()


def test_advancer_e7_full_split(tmp_path, monkeypatch):
    assert advance.N == 150
    root = config.RESULTS / "E7"
    assert advance._e7_n_items() is None
    prep.write_json(root / "medium_seed_manifest.json", {"n_items": 2})
    assert advance._e7_n_items() == 2

    matrix = config.model_group("matrix")
    rows = []
    for task in config.TASKS:
        items = _instances(task, 151 if task == "musique" else 2)
        if task == "musique":
            items[-1].meta["hops"] = 4
        io.write_all(config.instances_path(task, "test"), items)
        protocol.guard("E7", run.exp_cfg("E7"), task, items, None)
        common = dict(exp="E7", task=task, condition="default", sample=0, success=1.0,
                      component_versions=protocol.component_versions(task),
                      meta={"judge": judge.lme_fingerprint()} if task == prep.LME else {})
        rows.extend(dict(common, instance_id=i.instance_id, writer=w, reader=r, budget=b)
                    for i in items for w in matrix for r in matrix for b in advance.e7.E7_BUDGETS)
    io.write_all(root / "runs.jsonl", rows)
    _fill("T13")
    _fill("T14")
    # The only missing T15 row belongs to the 151st MuSiQue item.
    spec = tables.SPECS["T15"]
    _fill("T15", [spec.row_key(r) for r in spec.rows if r != ("T2 MSQ", "4-hop")])

    ops = tmp_path / "ops"
    _status(ops, advance.e7.build_e7_read_specs(tasks=(prep.LME,), n_items=None))
    preview = advance.Coordinator(ops, ops / "queue", write=False)
    preview.e7()
    assert preview.actions == [{"action": "enqueue", "jobs": ["e7_judge_lme"]}]
    _status(ops, advance.e7.build_e7_judge_specs())
    preview.e7()
    assert preview.actions[-1] == {"action": "score", "stage": "E7"}

    scores, fits = [], []
    monkeypatch.setattr(advance, "score_e7_paired", lambda *, n_items: scores.append(n_items))
    monkeypatch.setattr(advance, "glmm", fits.append)
    advance.Coordinator(ops, ops / "queue", write=True).e7()
    assert scores == [None] and fits == ["E7"]


def test_advancer_dry_write_idempotence_e9_e10_e14_e7(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    invoke = partial(advance.advance_tier2_stages, ops_dir=ops)
    assert invoke() == {"mode": "dry-run", "actions": [], "errors": []}
    assert not ops.exists() and not config.RESULTS.exists() and not config.DATA.exists()
    _populate_e4(3, prefix=2)
    monkeypatch.setattr(advance, "N", 2)
    task_cfg = config.task_cfg
    monkeypatch.setattr(config, "task_cfg", lambda t: dict(task_cfg(t), n_test=3))
    monkeypatch.setattr(advance, "verify_release_gates", lambda: None)
    monkeypatch.setattr(advance, "verify_e4_complete", lambda **kw: None)
    monkeypatch.setattr(advance, "verify_model_det_passed", lambda models: None)
    content = [{**s, "kfr": 1.0, "hall": 0.0} for s in io.read(config.RESULTS / "E4/summaries.jsonl")]
    io.write_all(config.RESULTS / "E9/content.jsonl", [*content[:-1], content[0]])
    assert not advance.e9_content_complete()  # right count, wrong keys
    io.write_all(config.RESULTS / "E9/content.jsonl", content)
    assert advance.e9_content_complete()
    # Existing, partial CSVs are not completion evidence.
    tables.write_cells("T17", {(tables.MNAMES[0], "KFR T1 ALF (%)"): "100"})
    calls = []
    def e9_score(stage):
        calls.append(("E9", stage))
        _fill("T17")
        _fill("T18")
    def fit(exp):
        calls.append(("Rscript", exp))
        if exp == "E9" and calls.count(("Rscript", "E9")) == 1:
            raise RuntimeError("interrupted GLMM")
    def render():
        calls.append(("make_tables",))
        f = config.RESULTS / "tables/ALL.md"
        f.parent.mkdir(exist_ok=True)
        f.touch()
    def e11_score(stage):
        calls.append(("E11", stage))
        _fill("T20", [tables.SPECS["T20"].row_key(r) for r in tables.SPECS["T20"].rows if r[0] == "Char n-gram LR"])
        _fill("T21")
    def e10_score(*, conditions, n_items):
        calls.append(("E10", conditions, n_items))
        _fill("T19")
    def e14_score(*, n_items):
        calls.append(("E14", n_items))
        _fill("T25")
    def e7_score(*, n_items):
        calls.append(("E7", n_items))
        for tid in ("T13", "T14", "T15"):
            _fill(tid)
    monkeypatch.setattr(advance.analyses, "E9", e9_score)
    monkeypatch.setattr(advance, "glmm", fit)
    monkeypatch.setattr(advance, "make_tables", render)
    monkeypatch.setattr(advance, "run_e11_post_e10_safe", e11_score)
    monkeypatch.setattr(advance, "score_e10_paired", e10_score)
    monkeypatch.setattr(advance.e14, "score_e14_paired", e14_score)
    monkeypatch.setattr(advance, "score_e7_paired", e7_score)
    arms = {"E10": [("para_P1", "medium")], "E14": [(c, "medium") for c in advance.e14.E14_CONDITIONS],
            "E7": [("default", b) for b in advance.e7.E7_BUDGETS]}
    for exp, conditions in arms.items():
        cfg = run.exp_cfg(exp)
        for t in config.TASKS:
            protocol.guard(exp, cfg, t, run.instances(t, "test", n=2), 2)
        rows = (dict(row, exp=exp, condition=c, budget=b) for row in io.read(config.RESULTS / "E4/runs.jsonl")
                if not row["instance_id"].endswith("-2") for c, b in conditions)
        io.write_all(config.RESULTS / exp / "runs.jsonl", rows)
    e10_reads = advance.e10.build_e10_read_specs(conditions=advance.P1)
    _status(ops, e10_reads[:-1])
    _status(ops, advance.e14.build_e14_read_specs(tasks=(prep.LME,)))
    _status(ops, advance.e7.build_e7_read_specs(tasks=(prep.LME,)))
    preview = invoke()
    assert not preview["errors"] and not calls and not (ops / "queue").exists()
    assert not any("e10_judge" in str(a) for a in preview["actions"])
    _status(ops, e10_reads[-1:])
    expected = {"e10_judge_lme_para_P1": 61, "e14_judge_lme_schema": 62,
                "e14_judge_lme_stranger": 62, "e7_judge_lme": 63}
    report = invoke(write=True)
    assert report["errors"] == [{"stage": "E9", "error": "interrupted GLMM"}]
    assert {p.stem: json.loads(p.read_text())["priority"] for p in (ops / "queue").glob("*.json")} == expected
    assert ("make_tables",) in calls
    assert not invoke(write=True)["errors"]  # retry even though the failed R stage left populated CSVs
    assert calls.count(("Rscript", "E9")) == 2
    _status(ops, [{"name": n} for n in expected])
    _status(ops, advance.e10.build_e10_kfr_specs(conditions=advance.P1))
    # Only LME status files survive for E14/E7. Complete agent runs are on disk.
    _status(ops, [{"name": "e14_kfr_schema_musique_M1"}], "running")
    actions = invoke(write=True)
    assert not actions["errors"] and ("E10", advance.P1, 2) in calls
    assert calls.index(("E11", "all")) < calls.index(("E10", advance.P1, 2))
    assert ("E14", 2) not in calls and ("E7", 2) in calls and ("Rscript", "E7") in calls
    modern = json.loads((ops / "queue/e11_modernbert_post_e10_para_P1.json").read_text())
    assert modern["raw_gpu"] and "done_file" not in modern
    _status(ops, [{"name": "e14_kfr_schema_musique_M1"}])
    _status(ops, e10_reads[-1:], "running")
    waiting = invoke()
    assert not waiting["errors"] and {"action": "score", "stage": "E14"} not in waiting["actions"]
    _status(ops, e10_reads[-1:])
    preview = invoke()
    assert ("E14", 2) not in calls and {"action": "score", "stage": "E14"} in preview["actions"]
    assert not invoke(write=True)["errors"] and ("E14", 2) in calls
    assert invoke(write=True)["actions"] == []


def test_cli_defaults_and_agent_only_preview(tmp_path, monkeypatch, capsys):
    ops = tmp_path / "pool"
    monkeypatch.setattr(sys, "argv", ["enqueue_e16", "--variant", "R2", "--stage", "read",
                                      "--tasks", "alfworld", "musique", "--ops-dir", str(ops)])
    queue.main()
    preview = json.loads(capsys.readouterr().out)
    assert preview["mode"] == "dry-run" and preview["n_specs"] == 72
    monkeypatch.setattr(sys, "argv", ["run_e16_prep", "--stage", "det", "--dry-run"])
    prep.main()
    assert json.loads(capsys.readouterr().out)["variant"] == "R6"
    monkeypatch.setattr(sys, "argv", ["advance_tier2_stages", "--ops-dir", str(ops)])
    assert advance.main() == 0
    assert json.loads(capsys.readouterr().out)["actions"] == []
    assert not any(p.exists() for p in [ops, config.DATA, config.RESULTS])


def test_advancer_seed_to_read_to_judge_to_score_e16_e17(tmp_path, monkeypatch):
    from scripts.run_e17_seed import seed_e17_from_e4

    ops = tmp_path / "pool"
    _limit(monkeypatch, 2)
    _populate_e4(3, prefix=2)
    prep.seed_e16_from_e4("R5", write=True)
    seed_e17_from_e4()
    monkeypatch.setattr(advance, "N", 2)
    monkeypatch.setattr(advance, "verify_release_gates", lambda: None)
    monkeypatch.setattr(advance, "verify_e4_complete", lambda **kw: None)

    def rscript(exp):
        assert exp == "E17"
        assert (config.RESULTS / exp / "glmm_input.csv").is_file()
        tables.write_cells("T28", {(f"{t} | Self", "p (framing × true author)"): "0.5"
                                   for t in config.TASK_LABEL.values()})

    monkeypatch.setattr(advance, "glmm", rscript)
    invoke = partial(advance.advance_tier2_stages, ops_dir=ops)
    assert sum(len(a.get("jobs", [])) for a in invoke()["actions"]) == 93 + 186
    assert not ops.exists()
    assert not invoke(write=True)["errors"]
    assert len(list((ops / "queue").glob("*.json"))) == 93 + 186
    assert invoke(write=True)["actions"] == []
    for exp, arms in [("E16_R5", ("reader_alt",)), ("E17", advance.e17.E17_CONDITIONS)]:
        rows = (dict(r, exp=exp, condition=arm) for r in io.read(config.RESULTS / "E4/runs.jsonl")
                if not r["instance_id"].endswith("-2") for arm in arms)
        io.write_all(config.RESULTS / exp / "runs.jsonl", rows)
    _status(ops, queue.build_e16_read_specs("R5"))
    _status(ops, advance.e17.build_e17_read_specs(conditions=("frame_self",)))
    rep = invoke(write=True)
    assert not rep["errors"]
    assert {n for a in rep["actions"] for n in a.get("jobs", [])} == {"e16_r5_judge_lme", "e17_judge_lme_frame_self"}
    _status(ops, queue.build_e16_judge_specs("R5"))
    _status(ops, advance.e17.build_e17_read_specs(conditions=("frame_other",)))
    rep = invoke(write=True)
    assert not rep["errors"] and advance.table_complete("T27", rows=[queue.cells.R_ROWS["R5"]])
    assert (ops / "queue/e17_judge_lme_frame_other.json").is_file()
    assert not (config.RESULTS / "cells/T28.csv").exists()
    _status(ops, advance.e17.build_e17_judge_specs())
    rep = invoke(write=True)
    assert not rep["errors"] and advance.table_complete("T28")
    assert (config.RESULTS / "tables/ALL.md").is_file()
    assert invoke(write=True)["actions"] == []


def test_existing_sampled_variant_advances_only_after_all_three_samples(tmp_path, monkeypatch):
    _limit(monkeypatch, 2)
    _populate_e4(3, prefix=2)
    exp = "E16_R3"
    root = config.RESULTS / exp
    cfg = run.exp_cfg("E16", "R3")
    cond, = cfg["conditions"]
    for t in config.TASKS:
        run._guard_task("E16", "R3", cfg, t, None)
    sm = (dict(r, exp="E16", condition=cond.summary_condition, sample=s)
          for r in io.read(config.RESULTS / "E4/summaries.jsonl")
          if not r["instance_id"].endswith("-2") for s in range(3))
    io.write_all(root / "summaries.jsonl", sm)
    rows = [dict(r, exp="E16", condition=cond.name, sample=s, success=r["success"] if s == 0 else 1 - r["success"])
            for r in io.read(config.RESULTS / "E4/runs.jsonl")
            if not r["instance_id"].endswith("-2") for s in range(3)]
    io.write_all(root / "runs.jsonl", rows[:-1])
    ops = tmp_path / "ops"
    _status(ops, [{"name": "e16_r3_read_all"}])
    invoke = partial(advance.advance_tier2_stages, ops_dir=ops, write=True)
    monkeypatch.setattr(advance, "verify_release_gates", lambda: None)
    monkeypatch.setattr(advance, "verify_e4_complete", lambda **kw: None)
    assert invoke()["errors"][0]["stage"] == exp
    assert not (ops / "queue").exists()
    io.append(root / "runs.jsonl", rows[-1])
    assert not invoke()["errors"]
    spec = json.loads((ops / "queue/e16_r3_judge_lme.json").read_text())
    assert _arg(spec, "--exp") == "E16" and _arg(spec, "--variant") == "R3"
    _status(ops, [spec])
    assert not invoke()["errors"]
    value = tables.read_cells("T27")[queue.cells.R_ROWS["R3"], "T1 ALF"]
    assert value == "-33.3 [-33.3, -33.3]"


def test_advancer_r6_det_r2_source_e18_and_e8_sens(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    _limit(monkeypatch, 2)
    _populate_e4(3, prefix=2)
    monkeypatch.setattr(advance, "verify_release_gates", lambda: None)
    monkeypatch.setattr(advance, "verify_e4_complete", lambda **kw: None)
    invoke = partial(advance.advance_tier2_stages, ops_dir=ops, write=True)

    # 1) R6: det_X1 < 0.98 at seq=4 (needs_review) triggers automatic seq=1 fallback; seq=1 pass seeds & submits writes
    with tier2_common.default_server_runtime():
        x1_meta = config.models()["X1"]
    _status(ops, queue.build_e16_det_specs(x1_max_seqs=4), state="needs_review")
    prep.write_json(config.RESULTS / "E0/model_X1_det.json",
                    {"model": "X1", "revision": x1_meta["revision"], "execution_id": x1_meta.get("execution_id"),
                     "max_num_seqs": 4, "n_pairs": 200, "identical": 188, "determinism": 0.94, "passed": False})
    rep = invoke()
    assert not rep["errors"] and (ops / "queue/e16_r6_det_X1_seq1.json").is_file()
    _status(ops, queue.build_e16_det_specs(x1_max_seqs=1), state="done")
    prep.write_json(config.RESULTS / "E0/model_X1_det.json",
                    {"model": "X1", "revision": x1_meta["revision"], "execution_id": x1_meta.get("execution_id"),
                     "max_num_seqs": 1, "n_pairs": 200, "identical": 200, "determinism": 1.0, "passed": True})
    rep = invoke()
    assert not rep["errors"]
    for t in config.TASKS:
        spec = json.loads((ops / f"queue/e16_r6_write_{t}_X1.json").read_text())
        assert spec["max_num_seqs"] == 1 and spec["priority"] == 80
    assert (config.RESULTS / "E16_R6/runs.jsonl").is_file()

    # 2) R2: source shards done -> finalize_source -> submits R2 writes (LME reused)
    prep.seed_e16_from_e4("R2", write=True)
    _status(ops, queue.build_e16_source_specs(source_shards=2))
    finalized = []

    def fake_finalize(selected, *, write=False):
        finalized.append((tuple(selected), write))
        if write:
            for t in selected:
                io.write_all(config.instances_path(t, "test_srcM2"), _instances(t, 2))
        return {}

    monkeypatch.setattr(advance, "finalize_source", fake_finalize)
    rep = invoke()
    assert not rep["errors"] and finalized == [(prep.AGENT_TASKS, True)]
    assert len(list((ops / "queue").glob("e16_r2_write_*.json"))) == 12

    # 3) E18: write_natural done -> build_controlled + submit 42 reads -> reads done -> score_intervention
    _status(ops, advance.eq18.build_e18_write_specs())
    e18_calls = []
    monkeypatch.setattr(advance.eq18, "verify_write_natural_summaries", lambda **kw: e18_calls.append("verify_write"))
    monkeypatch.setattr(advance, "run_build_controlled", lambda **kw: e18_calls.append("build_ctrl"))
    monkeypatch.setattr(advance.eq18, "verify_all_read_summaries", lambda **kw: e18_calls.append("verify_all"))
    rep = invoke()
    assert not rep["errors"] and e18_calls == ["verify_write", "build_ctrl", "verify_all"]
    assert len(list((ops / "queue").glob("e18_read_*.json"))) == 42
    _status(ops, advance.eq18.build_e18_read_specs())

    def fake_e18_score(*, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text("{}\n")
        (out_dir / "INTERVENTION_REPORT.md").write_text("# ok\n")

    monkeypatch.setattr(advance, "score_intervention", fake_e18_score)
    rep = invoke()
    assert not rep["errors"] and {"action": "score", "stage": "E18"} in rep["actions"]

    # 4) E8_msq_sens: label done -> score_msq_sensitivity
    _status(ops, [advance.build_e8_msq_sens_spec()])

    def fake_e8_score(*, hold_prompt_fixed=False):
        _, out_json = advance._e8_sens_paths(advance.default_e8_dir(), hold_prompt_fixed=hold_prompt_fixed)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text("{}\n")

    monkeypatch.setattr(advance, "score_msq_sensitivity", fake_e8_score)
    rep = invoke()
    assert not rep["errors"] and {"action": "score", "stage": "e8_msq_taxonomy_sens"} in rep["actions"]
    assert invoke()["actions"] == []
