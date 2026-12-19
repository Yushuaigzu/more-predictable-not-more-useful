"""Regression checks for data leakage, deferred evaluation and incomplete execution."""
from collections import Counter

import pytest

from idiolects import judge, run
from idiolects.schemas import Instance


def item(i, task="longmemeval", **meta):
    return Instance(task, str(i), "", "", [], meta=meta)


def test_judging_keeps_answers_appended_during_inference(monkeypatch, tmp_path):
    from idiolects import config
    from idiolects.schemas import Run, io
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "LLM", lambda: object())
    inst = item("first", question="Q", question_type="single-session-user", abstention=False)
    inst.gold_answer = ["A"]
    monkeypatch.setattr(run, "instances", lambda *args: [inst])
    path = config.Paths("E2").runs
    first = Run("E2", "none", "longmemeval", "first", None, "M1", None, answer="A")
    second = Run("E2", "full", "longmemeval", "second", None, "M3", None, answer="B")
    io.append(path, first)
    def evaluate(*args):
        io.append(path, second)
        return True
    monkeypatch.setattr(judge, "lme_correct", evaluate)
    run.stage_judge("E2", None, 1)
    rows = list(io.read(path))
    assert [(r["instance_id"], r["success"]) for r in rows] == [("first", 1), ("second", None)]
    assert rows[0]["meta"]["judge"] == judge.lme_fingerprint()


def test_pilot_reads_a_ready_writer_and_resumes_the_full_matrix(monkeypatch, tmp_path):
    from idiolects import config, reader
    from idiolects.conditions import Condition
    from idiolects.schemas import Run, io
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    cfg = dict(tasks=["longmemeval"], split="dev", writers=["M1","M5"], readers=["M3"],
               budgets=["medium"], conditions=[Condition()])
    monkeypatch.setattr(run, "exp_cfg", lambda *args: cfg)
    monkeypatch.setattr(run, "instances", lambda *args: [item("x")])
    monkeypatch.setattr(run, "LLM", lambda: object())
    def read(llm, task, inst, mid, text, cond, exp, writer, budget, sample):
        assert text == writer
        return Run(exp, cond.name, task.name, inst.instance_id, writer, mid, budget)
    monkeypatch.setattr(reader, "read", read)
    paths = config.Paths("E2")
    run._guard_task("E2", None, cfg, "longmemeval", None)
    def publish(writer):
        from idiolects import protocol
        io.append(paths.summaries, dict(condition=Condition().summary_condition, task="longmemeval",
                  instance_id="x", writer=writer, budget="medium", sample=0, text=writer,
                  component_versions=protocol.component_versions()))
    publish("M1")
    run.stage_read("E2",None,"longmemeval",1,"M3","default",only_writer="M1")
    with pytest.raises(RuntimeError, match="Missing summary"):
        run.stage_read("E2",None,"longmemeval",1,"M3","default")
    publish("M5")
    run.stage_read("E2",None,"longmemeval",1,"M3","default")
    assert [r["writer"] for r in io.read(paths.runs)] == ["M1","M5"]


def test_stratifies_both_splits_and_keeps_pilot_fixed_when_test_grows():
    data = [item(f"{g}-{i}", group=g) for g in ["a", "b", "c", "d", "e"] for i in range(100)]
    dev, test = run.split_instances(data, 60, 300)
    dev2, test2 = run.split_instances(data, 60, 400)
    assert Counter(x.meta["group"] for x in dev) == dict.fromkeys("abcde", 12)
    assert Counter(x.meta["group"] for x in test) == dict.fromkeys("abcde", 60)
    assert {x.instance_id for x in dev} == {x.instance_id for x in dev2}
    assert not {x.instance_id for x in dev} & {x.instance_id for x in test2}
    with pytest.raises(ValueError, match="need 560"):
        run.split_instances(data, 60, 500)


def test_cuts_from_one_episode_never_cross_splits():
    data = [item(f"{episode}-{cut}", "alfworld", gamefile=str(episode)) for episode in range(180) for cut in [1, 2]]
    dev, test = run.split_instances(data, 60, 300)
    assert len(dev) == 60 and len(test) == 300
    assert not {x.meta["gamefile"] for x in dev} & {x.meta["gamefile"] for x in test}


def test_musique_source_prompt_is_versioned_and_reader_prompt_is_preserved(monkeypatch):
    from idiolects import config, tasks
    task = tasks.get("musique")
    reader = task.agent_system()
    assert reader == config.prompt("agent_musique").format(max_steps=12)
    revised = task.source_protocol("S")
    assert task.source_system() != reader
    monkeypatch.setattr(task, "source_system", lambda: reader)
    assert task.source_protocol("S") != revised
    assert task.agent_system() == reader


def test_source_shards_resume_only_missing_candidates(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_musique_resample as resample
    plan = dict(protocol="fixed", ordered_ids=["a","b","c","d","e","f"], shards=2)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    (tmp_path/"shards").mkdir()
    monkeypatch.setattr(resample,"AREA",tmp_path)
    monkeypatch.setattr(resample,"PLAN",plan_path)
    monkeypatch.setattr(resample,"make_plan",lambda task: plan)
    monkeypatch.setattr(resample,"LLM",lambda: object())
    saved, calls = {}, Counter()
    def sample(llm, ex, source):
        key = ex["id"]
        calls[key] += 1
        if key=="c" and calls[key]==1:
            raise RuntimeError("unavailable")
        return None, None, None, SimpleNamespace(won=True), None
    task = SimpleNamespace(load_raw=lambda:[dict(id=k) for k in plan["ordered_ids"]],
                           source_cache=lambda source:saved,source_episode=sample,
                           record_source=lambda source,key,ep:saved.__setitem__(key,ep))
    monkeypatch.setattr(resample.tasks,"get",lambda name:task)
    with pytest.raises(RuntimeError,match="need retry"):
        resample.source_shard(0)
    assert set(saved)=={"a","e"}
    resample.source_shard(0)
    resample.source_shard(1)
    assert calls==Counter(a=1,b=1,c=2,d=1,e=1,f=1)
    assert resample.summarize(plan)["completed"]==6


def test_regular_e1_joins_the_exhaustive_musique_run(monkeypatch, tmp_path):
    from idiolects import config
    from scripts import run_musique_resample as resample
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    area = tmp_path / "E1/musique_source_v2"
    area.mkdir(parents=True)
    (area / "plan.json").write_text("{}")
    joined = []
    def completed(wait_for_owner):
        joined.append(wait_for_owner)
        n_test = config.task_cfg("musique")["n_test"]
        return dict(test_frozen=n_test, unique_questions=n_test + 60)
    monkeypatch.setattr(resample, "watch", completed)
    run.build_instances("musique")
    assert joined == [True]


def test_official_judge_routes_abstention_and_temporal_rubrics():
    class Recorder:
        def chat(self, mid, messages, **kwargs):
            self.prompt = messages[0]["content"]
            return "yes"
    llm = Recorder()
    assert judge.lme_correct(llm, "Q", "A", "R", "temporal-reasoning", False)
    assert "off-by-one" in llm.prompt
    assert judge.lme_correct(llm, "Q", "A", "R", "single-session-user", True)
    assert "unanswerable" in llm.prompt
    with pytest.raises(ValueError):
        judge._yes("")
    assert judge._yes("No. The answer is wrong; saying yes would be incorrect.") is False


def test_failed_generation_propagates_instead_of_marking_stage_success(monkeypatch, tmp_path):
    from idiolects import config
    from idiolects.conditions import Condition
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "LLM", lambda: object())
    monkeypatch.setattr(run, "instances", lambda *a: [item(1)])
    monkeypatch.setattr(run.tasks, "get", lambda t: type("Task", (), {"name": t})())
    monkeypatch.setattr(run, "exp_cfg", lambda *a: dict(tasks=["longmemeval"], split="dev", writers=["M1"],
                         budgets=["medium"], conditions=[Condition()]))
    def fail(*a, **k):
        raise RuntimeError("model unavailable")
    monkeypatch.setattr(run.W, "write", fail)
    with pytest.raises(RuntimeError, match="summary jobs failed"):
        run.stage_write("E2", None, None, 1)


def test_changed_budget_cannot_reuse_summary_records(monkeypatch, tmp_path):
    from idiolects import config, protocol
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    cfg = run.exp_cfg("E2")
    data = [item(1, group="a")]
    protocol.guard("E2", cfg, "longmemeval", data)
    original = dict(config.task_cfg("longmemeval"))
    original["budgets"] = dict(original["budgets"], medium=501)
    monkeypatch.setattr(config, "task_cfg", lambda task: original)
    with pytest.raises(RuntimeError, match="Protocol changed"):
        protocol.guard("E2", cfg, "longmemeval", data)


def test_missing_and_unjudged_runs_block_scoring(monkeypatch, tmp_path):
    from idiolects import config, protocol
    from idiolects.conditions import Condition
    from idiolects.schemas import Run, io
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    cfg = dict(tasks=["longmemeval"], split="test", writers=["M1", "M3"], readers=["M1", "M3"],
               budgets=["medium"], conditions=[Condition()])
    data = [item(1)]
    monkeypatch.setattr(run, "exp_cfg", lambda *a: cfg)
    monkeypatch.setattr(run, "instances", lambda *a: data)
    protocol.guard("E4", cfg, "longmemeval", data)
    rows = [Run("E4", "default", "longmemeval", "1", w, r, "medium", success=1.)
            for w in cfg["writers"] for r in cfg["readers"]]
    for row in rows:
        row.meta["judge"] = judge.lme_fingerprint()
        row.meta["component_versions"] = protocol.component_versions()
    io.write_all(config.Paths("E4").runs, rows[:3])
    with pytest.raises(RuntimeError, match="missing 1"):
        protocol.validate_complete("E4")
    rows[-1].success = None
    io.write_all(config.Paths("E4").runs, rows)
    with pytest.raises(RuntimeError, match="unscored"):
        protocol.validate_complete("E4")
    rows[-1].success = 0.
    io.write_all(config.Paths("E4").runs, rows)
    assert protocol.validate_complete("E4") == 4
    rows[-1].meta["judge"]["revision"] = "obsolete"
    io.write_all(config.Paths("E4").runs, rows)
    with pytest.raises(RuntimeError, match="outdated"):
        protocol.validate_complete("E4")


def test_only_involved_model_backends_are_frozen(monkeypatch, tmp_path):
    from idiolects import config, protocol
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    models = config.models()
    monkeypatch.setattr(config, "models", lambda: models)
    cfg = run.exp_cfg("E2")
    data = [item(1)]
    protocol.guard("E2", cfg, "longmemeval", data)
    models["S"]["execution_id"] = "new-source-deployment"
    protocol.guard("E2", cfg, "longmemeval", data)
    models["M1"]["execution_id"] = "changed-reader-precision"
    with pytest.raises(RuntimeError, match="Protocol changed"):
        protocol.guard("E2", cfg, "longmemeval", data)


def test_memory_chunks_preserve_every_turn_and_character():
    from copy import deepcopy
    from idiolects.memory import make_chunks, render_chunk, validate_chunks
    class CharacterTokenizer:
        def encode(self, text, **kwargs):
            return list(text)
    toks = [CharacterTokenizer()]
    history = [dict(session_id=str(i), date="date", turns=[dict(role="user", content="first " * (i + 1)),
                dict(role="assistant", content="long sentence " * 30 if i == 1 else "short")]) for i in range(5)]
    chunks = make_chunks(history, toks, max_sessions=2, max_tokens=100)
    validate_chunks(history, chunks, toks, max_sessions=2, max_tokens=100)
    assert all(len(render_chunk(history, c)) <= 100 for c in chunks)
    broken = deepcopy(chunks)
    broken.pop(len(broken) // 2)
    with pytest.raises(ValueError, match="omits|complete"):
        validate_chunks(history, broken)
    broken = deepcopy(chunks)
    broken.append(broken[0])
    with pytest.raises(ValueError, match="reorders|Repeated"):
        validate_chunks(history, broken)


def test_full_history_reserves_question_template_and_generation(monkeypatch):
    from idiolects import config, reader, tokenization
    class CharacterTokenizer:
        def encode(self, text, **kwargs): return list(text)
        def decode(self, ids, **kwargs): return "".join(ids)
    monkeypatch.setattr(tokenization, "tokenizer", lambda _: CharacterTokenizer())
    monkeypatch.setattr(tokenization, "chat_tokens", lambda _, messages: [0] * (len(messages[0]["content"]) + 20))
    monkeypatch.setattr(config, "models", lambda: {"M1": {"max_context": 850}})
    task = type("Task", (), {"material": lambda _, inst: "history " * 500})()
    inst = item(1, question="A question that also consumes context.", question_date="2026-01-01")
    prefix = reader._lme_full_history(task, inst, "M1")
    prompt = config.prompt("reader_lme_full").format(prefix=prefix, **inst.meta)
    count = len(tokenization.chat_tokens("M1", [{"role": "user", "content": prompt}]))
    assert count + config.load("tasks")["decoding"]["max_tokens_answer"] <= 850
    assert prefix.startswith("...\n") and task.material(inst).endswith(prefix[4:])


def test_parser_coverage_does_not_omit_unavailable_model_groups(monkeypatch, tmp_path):
    from idiolects import config
    from idiolects.experiments.checks import parser_coverage
    from idiolects.schemas import Run, io
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    row = Run("E3", "full", "alfworld", "a", None, "M1", None,
              transcript=[dict(action="look")] * 199 + [dict(action="<parse-failure>")])
    io.append(config.Paths("E3").runs, row)
    groups = parser_coverage()
    assert len(groups) == 14
    assert groups["M1/alfworld"] == dict(turns=200, parsed=199)
    assert groups["S/alfworld"]["turns"] == 0
    assert groups["M1/musique"]["turns"] == 0


def test_pilot_queue_cannot_read_partial_writer_matrix(monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_pilot_queue import planned_jobs, runnable
    jobs = planned_jobs(["longmemeval"])
    job = next(j for j in jobs if j["key"] == "E2_read_longmemeval_M1")
    done = {"E0_M1", "E2_write_longmemeval_M1", "E2_write_longmemeval_M3"}
    assert not runnable(job, done, {})
    done.add("E2_write_longmemeval_M5")
    assert runnable(job, done, {})
    assert runnable(job, done, {"E2_write_musique_M1": object()})
    assert all(j["key"] != "E2_judge" for j in jobs)


def test_paraphrases_and_episode_cuts_share_the_heldout_fold():
    import pandas as pd
    from idiolects import attribution
    d = pd.DataFrame(dict(task=["alfworld", "alfworld", "musique"], instance_id=["episode-c1", "episode-c2", "msq-1"]))
    groups = attribution.instance_groups(d)
    assert groups[0] == groups[1]
    assert attribution.heldout_extra_indices(["train"], ["test"], ["test", "train", "test"]) == [0, 2]
    with pytest.raises(ValueError, match="overlap"):
        attribution.heldout_extra_indices(["same"], ["same"], ["same"])


def test_alfworld_container_and_transform_are_object_specific():
    from idiolects.schemas import Step
    from idiolects.tasks.alfworld import parse_state, probes
    steps = [Step("", "open fridge 1", "You open the fridge 1. In it, you see a apple 1 and a apple 2."),
             Step("", "heat apple 2 with microwave 1", "You heat the apple 2 using the microwave 1."),
             Step("", "take apple 1 from fridge 1", "You pick up the apple 1 from the fridge 1.")]
    st = parse_state(steps, "Your task is to: put a hot apple in the bowl.")
    assert st["loc_of"]["apple 2"] == "fridge 1"
    assert st["held"] == "apple 1"
    assert probes(st, "example")[-1].gold == ["no"]


def test_common_alfworld_reader_prompt_keeps_original_source_and_control():
    from idiolects import config, reader, run, tasks
    task = tasks.get("alfworld")
    old, revised = run.exp_cfg("pilot_alfworld_reader_prompt")["conditions"]
    assert old.bound == revised.bound == "full"
    assert reader.agent_system(task, old) == task.source_system()
    assert reader.agent_system(task, revised) == task.agent_system() + "\n" + config.prompt("reader/alfworld_action_feedback")
    from dataclasses import replace
    assert reader._notes_block(task, None, "My notes", replace(revised, bound=None)) == reader._notes_block(
        task, None, "My notes", replace(old, bound=None))
    msq = tasks.get("musique")
    assert reader.agent_system(msq, revised) == msq.agent_system()


def test_dev_prompt_pair_requires_same_ids_and_counts_changed_outcomes():
    from scripts.check_alfworld_prompt import measurement
    ids = ["one", "two", "three"]
    plan = dict(ids=ids, acceptance=[.2,.9])
    def row(i, condition, win):
        return dict(task="alfworld",reader="M3",condition=condition,instance_id=i,writer=None,budget=None,sample=0,
                    success=win,meta=dict(parse_failures=0),transcript=[dict(action="look",observation="No change")]*5)
    items = [row(i, arm, won) for arm, outcomes in [("baseline",[1,0,0]),("revised",[0,1,1])]
             for i, won in zip(ids,outcomes)]
    assert measurement(items[:-1], "M3", plan) is None
    result = measurement(items, "M3", plan)
    assert result["paired"] == {"1_to_0":1, "0_to_1":2}
    assert result["revised"]["successes"] == 2
    assert result["baseline"]["failed_with_repeated_final_action"] == 2
    with pytest.raises(ValueError, match="Unexpected"):
        measurement(items + items[:1], "M3", plan)
