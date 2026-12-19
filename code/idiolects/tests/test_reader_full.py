"""Tests for multiline Full-bound prefix rendering, parse compatibility, and cache isolation."""
from __future__ import annotations

from idiolects import config, reader
from idiolects.agent import Env, parse_turn
from idiolects.conditions import Condition
from idiolects.llm import Cache, LLM
from idiolects.schemas import Instance, Step
from idiolects.textutil import render_prefix


class _StubEnv(Env):
    def __init__(self, obs: str = "You are in the room.", answer: str | None = "July 22, 1864"):
        self._obs = obs
        self._answer = answer
        self._won = False

    def observation(self) -> str:
        return self._obs

    def step(self, action: str) -> tuple[str, bool]:
        self._won = True
        return "Done.", True

    def won(self) -> bool:
        return self._won

    @property
    def final_answer(self) -> str | None:
        return self._answer


class _StubTask:
    kind = "agent"

    def __init__(self, name: str):
        self.name = name

    def env_at_cut(self, inst: Instance) -> Env:
        return _StubEnv()

    def agent_system(self) -> str:
        return config.prompt(f"agent_{self.name}").format(max_steps=12)

    def repeated_work(self, inst, actions, observations, env) -> float:
        return 0.0


class _CaptureLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[list[dict]] = []

    def chat(self, mid, messages, **kwargs) -> str:
        self.calls.append(list(messages))
        return self.reply


def _sample_steps(task_name: str) -> list[Step]:
    if task_name == "musique":
        return [
            Step("Find where WEKL broadcasts.", "search[WEKL broadcasts]", "[WEKL] WEKL broadcasts in Augusta, Georgia."),
            Step("Find largest city in Georgia.", "search[largest city in Georgia]", "[Atlanta] Atlanta is the largest city in Georgia."),
        ]
    return [
        Step("Check desk 1 for the watch.", "go to desk 1", "You arrive at desk 1. On the desk 1, you see a watch 1."),
        Step("Pick up watch 1.", "take watch 1 from desk 1", "You pick up the watch 1 from the desk 1."),
    ]


def test_full_prompt_renders_multiline_for_msq_and_alf():
    cond = Condition.make("full", {"bound": "full"})
    for task_name, reply in [
        ("musique", "Step 3\nThought: I know the battle date.\nAction: answer[July 22, 1864]"),
        ("alfworld", "Step 3\nThought: Move to safe 1.\nAction: go to safe 1"),
    ]:
        steps = _sample_steps(task_name)
        inst = Instance(
            task=task_name,
            instance_id=f"{task_name}-sample-1",
            split="dev",
            task_statement="Solve the task.",
            prefix=steps,
            gold_answer=["July 22, 1864"],
        )
        llm = _CaptureLLM(reply)
        run = reader.read(llm, _StubTask(task_name), inst, "M1", None, cond, exp="E2", writer=None, budget=None)

        assert len(llm.calls) == 1
        assert [m["role"] for m in llm.calls[0]] == ["user"]
        user_msg = llm.calls[0][0]["content"]
        assert "| Action:" not in user_msg
        assert "| Thought:" not in user_msg
        assert "| Observation:" not in user_msg
        assert "Step 1\nThought: " in user_msg
        assert "\nAction: " in user_msg
        assert "\nObservation: " in user_msg
        assert "Step 2\nThought: " in user_msg
        assert reader.FULL_PREFIX_VERSION in user_msg
        assert run.meta["full_prefix_version"] == reader.FULL_PREFIX_VERSION
        assert run.meta["reader_version"] == reader.READER_VERSION
        assert run.meta["fold_system"] is True
        assert run.meta["parse_failures"] == 0
        assert run.success == 1.0

    # Writer-facing render_prefix remains unchanged (single-line pipe format per plan Section 2).
    writer_text = render_prefix(_sample_steps("musique"))
    assert "Step 1 | Thought: " in writer_text and " | Action: " in writer_text


def test_parser_accepts_mimicked_multiline_continuation():
    # Mimicking the new multiline Full transcript format parses cleanly with agent.parse_turn.
    msq_search = "Step 3\nThought: Search for the battle of Atlanta.\nAction: search[historic battle Atlanta]"
    assert parse_turn(msq_search) == ("Search for the battle of Atlanta.", "search[historic battle Atlanta]")

    msq_answer = "Step 3\nThought: The Battle of Atlanta was fought on July 22, 1864.\nAction: answer[July 22, 1864]"
    assert parse_turn(msq_answer) == ("The Battle of Atlanta was fought on July 22, 1864.", "answer[July 22, 1864]")

    alf_move = "Step 3\nThought: Go to safe 1 to place the watch.\nAction: go to safe 1"
    assert parse_turn(alf_move) == ("Go to safe 1 to place the watch.", "go to safe 1")

    # Regression check: old inline pipe mimic fails parse_turn.
    old_pipe_mimic = "Thought: The battle was fought on July 22, 1864. | Action: answer[July 22, 1864]"
    assert parse_turn(old_pipe_mimic)[1] is None


def test_full_cache_key_cannot_reuse_old_singleline_outputs(tmp_path, monkeypatch):
    llm = LLM(cache=Cache(tmp_path / "cache.sqlite"), offline=True)
    cond = Condition.make("full", {"bound": "full"})
    task = _StubTask("musique")
    sys_msg = task.agent_system()

    for steps in [_sample_steps("musique"), []]:
        inst = Instance(task="musique", instance_id="msq-k", split="dev", task_statement="Q?", prefix=steps)
        old_block = config.prompt("reader_full").format(prefix=render_prefix(inst.prefix))
        new_block = reader._notes_block(task, inst, None, cond)
        assert new_block != old_block

        old_msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Q?\n\n{old_block}\n\nContinue the task."}]
        new_msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Q?\n\n{new_block}\n\nContinue the task."}]
        base_payload = {"kind": "chat", "max_tokens": 256, "temperature": 0.0, "top_p": 1.0, "stop": None, "extra": {}, "sample": 0}
        k_old = llm._key("M1", {**base_payload, "messages": old_msgs})
        k_new = llm._key("M1", {**base_payload, "messages": new_msgs})
        assert k_old != k_new

        # Bumping FULL_PREFIX_VERSION alone also rotates the cache key.
        orig_ver = reader.FULL_PREFIX_VERSION
        monkeypatch.setattr(reader, "FULL_PREFIX_VERSION", f"{orig_ver}_next")
        bumped_block = reader._notes_block(task, inst, None, cond)
        bumped_msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Q?\n\n{bumped_block}\n\nContinue the task."}]
        k_bumped = llm._key("M1", {**base_payload, "messages": bumped_msgs})
        assert k_bumped != k_new
        monkeypatch.setattr(reader, "FULL_PREFIX_VERSION", orig_ver)


def test_pre_c1_unversioned_full_row_is_treated_as_not_done_and_rejected(monkeypatch, tmp_path):
    import pytest
    from idiolects import protocol, run
    from idiolects.schemas import RUN_KEY, Run, io

    monkeypatch.setattr(config, "RESULTS", tmp_path)
    inst = Instance(task="musique", instance_id="msq-1", split="dev", task_statement="Q?",
                    prefix=_sample_steps("musique"), gold_answer=["July 22, 1864"])
    cfg = dict(tasks=["musique"], split="dev", writers=[], readers=["M1"], budgets=["medium"],
               conditions=[Condition.make("full", {"bound": "full"})])
    monkeypatch.setattr(run, "exp_cfg", lambda *a: cfg)
    monkeypatch.setattr(run, "instances", lambda *a: [inst])
    monkeypatch.setattr(run, "LLM", lambda: _CaptureLLM("Thought: ok\nAction: answer[July 22, 1864]"))
    monkeypatch.setattr(run.tasks, "get", lambda name: _StubTask(name))

    paths = config.Paths("E2")
    # Seed a current manifest (e.g. fresh guard) plus a pre-C1 unversioned Full row in runs.jsonl.
    protocol.guard("E2", cfg, "musique", [inst])
    stale_full = Run("E2", "full", "musique", "msq-1", None, "M1", None, success=0.0, meta={"parse_failures": 3})
    io.write_all(paths.runs, [stale_full])

    # 1. Pre-C1 row is treated as NOT done by _done_keys and rejected by both guard() and validate_complete().
    assert run._done_keys(paths.runs, RUN_KEY) == set()
    with pytest.raises(RuntimeError, match="outdated or unversioned runs"):
        protocol.validate_complete("E2")
    with pytest.raises(RuntimeError, match="outdated or unversioned records"):
        run.stage_read("E2", None, "musique", workers=1, only_model="M1", only_condition="full")

    # 2. Archiving/clearing stale runs lets stage_read write a clean versioned record that passes validate_complete.
    paths.runs.unlink()
    run.stage_read("E2", None, "musique", workers=1, only_model="M1", only_condition="full")
    rows = list(io.read(paths.runs))
    assert len(rows) == 1
    assert protocol.record_versions(rows[0]) == protocol.component_versions()
    assert rows[0]["meta"]["full_prefix_version"] == reader.FULL_PREFIX_VERSION
    assert run._done_keys(paths.runs, RUN_KEY) == {("full", "musique", "msq-1", None, "M1", None, 0)}
    assert protocol.validate_complete("E2") == 1


def test_component_versions_reject_stale_writer_lme_and_manifest(monkeypatch, tmp_path):
    import json
    import pytest
    from idiolects import protocol, run
    from idiolects.schemas import SUMMARY_KEY, io

    monkeypatch.setattr(config, "RESULTS", tmp_path)
    inst = Instance(task="musique", instance_id="msq-2", split="dev", task_statement="Q?",
                    prefix=_sample_steps("musique"), gold_answer=["A"])
    cfg = dict(tasks=["musique"], split="dev", writers=["M1"], readers=["M1"], budgets=["medium"],
               conditions=[Condition()])
    monkeypatch.setattr(run, "exp_cfg", lambda *a: cfg)
    monkeypatch.setattr(run, "instances", lambda *a: [inst])

    # Writer version matches effective tasks.yaml:writer.version (same source as writer._writer_version).
    tasks_cfg = config.load("tasks")
    assert protocol.component_versions()["writer_version"] == str(tasks_cfg["writer"]["version"])

    paths = config.Paths("E2")
    protocol.guard("E2", cfg, "musique", [inst])

    # A manifest saved under an older writer_version, lme_variant, OR reader_version triggers Protocol changed.
    mpath = paths.dir / "protocol_musique.json"
    mdata = json.loads(mpath.read_text())
    assert mdata["component_versions"] == protocol.component_versions("musique")
    assert {"full_prefix_version", "reader_version", "writer_version", "lme_variant"} <= set(mdata["component_versions"])

    base_versions = dict(mdata["component_versions"])
    for field, bad_val in [("writer_version", "old_v0"), ("lme_variant", "lme47_v0"), ("reader_version", "separate_system_v0")]:
        bad_versions = dict(base_versions, **{field: bad_val})
        mdata["component_versions"] = bad_versions
        mpath.write_text(json.dumps(mdata, indent=2))
        with pytest.raises(RuntimeError, match="Protocol changed"):
            protocol.guard("E2", cfg, "musique", [inst])
        with pytest.raises(RuntimeError, match="Outdated or unversioned protocol manifest"):
            protocol.validate_complete("E2")

    # Pre-C14 agent record (missing reader_version key altogether) is also rejected on agent tasks.
    pre_c14_versions = {k: v for k, v in base_versions.items() if k != "reader_version"}
    mdata["component_versions"] = pre_c14_versions
    mpath.write_text(json.dumps(mdata, indent=2))
    with pytest.raises(RuntimeError, match="Protocol changed"):
        protocol.guard("E2", cfg, "musique", [inst])

    # Restore manifest; verify stale summary is ignored by _done_keys/_summary_index and rejected by guard/validate_complete
    # even when the stale row belongs to a DIFFERENT task in the same JSONL file.
    mdata["component_versions"] = base_versions
    mpath.write_text(json.dumps(mdata, indent=2))
    old_versions = dict(base_versions, writer_version="old_v0")
    stale_other_task = dict(
        exp="E2", condition=Condition().summary_condition, task="alfworld", instance_id="alf-old",
        writer="M1", budget="medium", budget_words=100, text="stale", raw_text="stale",
        n_words=1, first_try_ok=True, truncated=False, transform=None, sample=0,
        component_versions=old_versions,
    )
    io.write_all(paths.summaries, [stale_other_task])
    with pytest.raises(RuntimeError, match="outdated or unversioned records"):
        protocol.guard("E2", cfg, "musique", [inst])

    stale_sum = dict(stale_other_task, task="musique", instance_id="msq-2")
    io.write_all(paths.summaries, [stale_sum])
    assert run._done_keys(paths.summaries, SUMMARY_KEY) == set()
    assert run._summary_index(paths) == {}
    with pytest.raises(RuntimeError, match="outdated or unversioned records"):
        protocol.guard("E2", cfg, "musique", [inst])
    with pytest.raises(RuntimeError, match="outdated or unversioned summaries"):
        protocol.validate_complete("E2")

    # Duplicate current-version summaries are also caught by validate_complete.
    fresh_sum = dict(stale_sum, component_versions=protocol.component_versions())
    io.write_all(paths.summaries, [fresh_sum, fresh_sum])
    with pytest.raises(RuntimeError, match="Duplicate summaries"):
        protocol.validate_complete("E2")


def test_pre_c2_unbounded_lme_instance_rejected_by_guard_and_validate(monkeypatch, tmp_path):
    import pytest
    from idiolects import protocol, run

    monkeypatch.setattr(config, "RESULTS", tmp_path)
    pre_c2_lme = Instance(
        task="longmemeval", instance_id="lme-old-47", split="dev", task_statement="Q?",
        prefix=[], history=[{"session_id": "answer_1", "date": "2024-01-01", "turns": [{"role": "user", "content": "hi"}]}] * 47,
        key_facts=["hi"], gold_answer=["A"],
        meta={"question": "Q?", "question_date": "2024-02-01", "question_type": "single-session-user",
              "abstention": False, "group": "Information extraction"},
    )
    cfg = dict(tasks=["longmemeval"], split="dev", writers=["M1"], readers=["M1"], budgets=["medium"],
               conditions=[Condition()])
    with pytest.raises(RuntimeError, match="do not match lme_variant"):
        protocol.guard("E2", cfg, "longmemeval", [pre_c2_lme])

    # Bounded LME-10 instance carrying current LME_VARIANT passes guard.
    c2_lme = Instance(
        task="longmemeval", instance_id="lme-new-10", split="dev", task_statement="Q?",
        prefix=[], history=[{"session_id": "1", "date": "2024-01-01", "turns": [{"role": "user", "content": "hi"}]}] * 10,
        key_facts=["hi"], gold_answer=["A"],
        meta={"question": "Q?", "question_date": "2024-02-01", "question_type": "single-session-user",
              "abstention": False, "group": "Information extraction",
              "bounded_haystack": {"version": protocol.component_versions()["lme_variant"], "max_sessions": 10}},
    )
    protocol.guard("E2", cfg, "longmemeval", [c2_lme])

    # Swapping in a pre-C2 instance after guard is still caught by validate_complete.
    monkeypatch.setattr(run, "exp_cfg", lambda *a: cfg)
    monkeypatch.setattr(run, "instances", lambda *a: [pre_c2_lme])
    with pytest.raises(RuntimeError, match="do not match lme_variant"):
        protocol.validate_complete("E2")


def test_protocol_hashes_prompts_recursively_and_run_locks_non_e2(monkeypatch, tmp_path):
    import json
    from idiolects import protocol, run
    from idiolects.schemas import io

    monkeypatch.setattr(config, "RESULTS", tmp_path)
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    inst = Instance(task="longmemeval", instance_id="lme-1", split="test", task_statement="Q?",
                    prefix=[], history=[], key_facts=[], probes=[], gold_answer=["A"],
                    meta={"question": "Q?", "question_date": "2026-01-01", "question_type": "single-session-user",
                          "abstention": False, "group": "Information extraction"})
    io.write_all(config.instances_path("longmemeval", "test"), [inst])

    # A11: source-free LME resolves test.jsonl even when source="M2" (E16-R2).
    assert [x.instance_id for x in run.instances("longmemeval", "test", source="M2")] == ["lme-1"]

    # A6: protocol.guard hashes prompt files inside subdirectories (reader/, source/).
    cfg = dict(tasks=["longmemeval"], split="test", writers=["M1"], readers=["M1"],
               budgets=["medium"], conditions=[Condition()])
    protocol.guard("E4", cfg, "longmemeval", [inst])
    manifest = json.loads((config.Paths("E4").dir / "protocol_longmemeval.json").read_text())
    assert "reader_full.txt" in manifest["prompts"]
    assert "reader/alfworld_action_feedback.txt" in manifest["prompts"]
    assert "source/agent_musique.txt" in manifest["prompts"]

    # A6: stage_write and stage_read create per-shard lock files for non-E2 experiments too.
    monkeypatch.setattr(run, "exp_cfg", lambda *a: cfg)
    monkeypatch.setattr(run, "LLM", lambda: object())
    monkeypatch.setattr(run.tasks, "get", lambda name: _StubTask(name))
    monkeypatch.setattr(run.W, "write", lambda llm, t, i, w, b, c, e, sample=0: dict(
        exp=e, condition=c.summary_condition, task=t.name, instance_id=i.instance_id, writer=w,
        budget=b, budget_words=100, text="notes", raw_text="notes", n_words=1,
        first_try_ok=True, truncated=False, transform=None, sample=sample))
    monkeypatch.setattr(reader, "read", lambda llm, t, i, r, txt, c, exp, writer, budget, sample=0:
                        dict(exp=exp, condition=c.name, task=t.name, instance_id=i.instance_id,
                             writer=writer, reader=r, budget=budget, sample=sample, success=1.0, meta={}))
    run.stage_write("E4", None, "longmemeval", workers=1, only_model="M1")
    run.stage_read("E4", None, "longmemeval", workers=1, only_model="M1", only_condition="default")
    assert (config.Paths("E4").dir / "writer_locks" / "longmemeval_M1.lock").exists()
    assert (config.Paths("E4").dir / "reader_locks" / "longmemeval_M1_default_M1.lock").exists()


def test_fold_system_opt_in_and_yesno_probe_stripping():
    # A10: yesno probe strips Markdown, curly quotes, and blockquote markers cleanly.
    assert reader.score_probe("yesno", "**Yes.**", ["yes"]) == 1
    assert reader.score_probe("yesno", '"No," I did not.', ["no"]) == 1
    assert reader.score_probe("yesno", "\u201cYes,\u201d confirmed.", ["yes"]) == 1
    assert reader.score_probe("yesno", ">yes", ["yes"]) == 1
    assert reader.score_probe("yesno", "> Yes, indeed.", ["yes"]) == 1
    assert reader.score_probe("yesno", "(yes):", ["yes"]) == 1

    # C14: reader.read defaults to fold_system=True; agent.run_react keeps default fold_system=False (S unchanged).
    inst = Instance(task="alfworld", instance_id="alf-1", split="dev", task_statement="Do task.",
                    prefix=_sample_steps("alfworld"))
    cond = Condition.make("full", {"bound": "full"})
    task = _StubTask("alfworld")

    llm_default = _CaptureLLM("Thought: move\nAction: go to desk 1")
    r_default = reader.read(llm_default, task, inst, "M3", None, cond, exp="E2", writer=None, budget=None)
    assert [m["role"] for m in llm_default.calls[0]] == ["user"]
    assert llm_default.calls[0][0]["content"].startswith(task.agent_system())
    assert "TRANSCRIPT OF EARLIER WORK" in llm_default.calls[0][0]["content"]
    assert r_default.meta["fold_system"] is True
    assert r_default.meta["reader_version"] == reader.READER_VERSION

    llm_sep = _CaptureLLM("Thought: move\nAction: go to desk 1")
    r_sep = reader.read(llm_sep, task, inst, "M3", None, cond, exp="E2", writer=None, budget=None, fold_system=False)
    assert [m["role"] for m in llm_sep.calls[0]] == ["system", "user"]
    assert r_sep.meta["fold_system"] is False
    assert r_sep.meta["reader_version"] == "separate_system_v0"

    # Source agent S calls agent.run_react directly without fold_system -> keeps [system, user].
    from idiolects.agent import run_react
    llm_src = _CaptureLLM("Thought: move\nAction: go to desk 1")
    run_react(llm_src, "S", "SYS", "FIRST", _StubEnv(), max_steps=1)
    assert [m["role"] for m in llm_src.calls[0]] == ["system", "user"]


def test_mistral_single_turn_equivalence_and_multiturn_relocation():
    import pytest
    from idiolects import tokenization

    tok_root = config.DATA / "tokenizers"
    if not ((tok_root / "M3").is_dir() and (tok_root / "M4").is_dir()):
        pytest.skip("Local M3/M4 tokenizers not present")
    sys_txt, u1, a1, u2 = "SYS_RULES", "TURN_ONE", "ACT_ONE", "OBS_TWO"
    for mid in ("M3", "M4"):
        sep1 = tokenization.chat_tokens(mid, [{"role": "system", "content": sys_txt}, {"role": "user", "content": u1}])
        fld1 = tokenization.chat_tokens(mid, [{"role": "user", "content": f"{sys_txt}\n\n{u1}"}])
        assert sep1 == fld1, f"{mid} single-turn template should already fold system into user"
        sep2 = tokenization.chat_tokens(mid, [
            {"role": "system", "content": sys_txt}, {"role": "user", "content": u1},
            {"role": "assistant", "content": a1}, {"role": "user", "content": u2},
        ])
        fld2 = tokenization.chat_tokens(mid, [
            {"role": "user", "content": f"{sys_txt}\n\n{u1}"},
            {"role": "assistant", "content": a1}, {"role": "user", "content": u2},
        ])
        assert sep2 != fld2, f"{mid} multi-turn template relocates system role onto later turns"


def test_lme_single_turn_compatible_with_c14_component_versions():
    from idiolects import protocol

    lme_row = {"task": "longmemeval", "component_versions": protocol.component_versions("longmemeval")}
    assert "reader_version" not in lme_row["component_versions"]
    assert protocol.matches_versions(lme_row)
    assert protocol.matches_versions(lme_row, protocol.component_versions())

    # Agent rows MUST include reader_version; a 3-key pre-C14 dict fails strictly.
    alf_pre_c14 = {"task": "alfworld", "component_versions": protocol.component_versions("longmemeval")}
    assert not protocol.matches_versions(alf_pre_c14)
    assert not protocol.matches_versions(alf_pre_c14, protocol.component_versions())


def test_ab_mistral_summarize_condition():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ab_mistral_system_role as ab

    ids = {"i1", "i2", "i3"}
    def mk(iid, arm, succ, nh=0, s_hash="sha_cur"):
        obs = "Nothing happens." if nh else "You arrive at desk 1."
        return dict(
            reader="M3", instance_id=iid, success=float(succ),
            transcript=[dict(action="go to desk 1", observation=obs)] * 5,
            meta=dict(ab_condition="full", ab_arm=arm, ab_summaries_sha256=s_hash, parse_failures=0),
        )
    rows = [
        mk("i1", "separate_system", 0, nh=1), mk("i2", "separate_system", 0, nh=1), mk("i3", "separate_system", 1, nh=0),
        mk("i1", "folded_system", 1, nh=0), mk("i2", "folded_system", 0, nh=1), mk("i3", "folded_system", 1, nh=0),
        mk("i1", "folded_system", 0, nh=1, s_hash="sha_old"),
    ]
    res = ab.summarize_condition(rows, "M3", "full", ids, summaries_sha256="sha_cur")
    assert res is not None
    assert res["paired"] == {"0_to_0": 1, "0_to_1": 1, "1_to_1": 1}
    assert res["separate_system"]["successes"] == 1
    assert res["folded_system"]["successes"] == 2
    assert res["separate_system"]["failed_with_repeated_final_action"] == 2
    assert res["folded_system"]["failed_with_repeated_final_action"] == 1
    assert res["delta_pp"] == 33.33
    assert ab.summarize_condition(rows, "M3", "full", ids, summaries_sha256="sha_old") is None
