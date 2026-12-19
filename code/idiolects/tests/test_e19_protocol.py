"""Offline E19 protocol, statistical pairing, and idle_pool transition tests."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import shutil
from string import Formatter

import numpy as np
import pytest

from idiolects import agent, config, judge, metrics, protocol, reader, run, tasks, writer
from idiolects.schemas import Instance, Run, Step, Summary, io
from idiolects.tasks.alfworld import AlfWorld
from scripts import enqueue_e19 as queue, run_e19_protocol as e19, tier1_common


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(tier1_common, "SERVER_RUNTIME_PATH", tmp_path / "server-runtime.json")
    monkeypatch.delenv("IDIOLECTS_MODEL_RUNTIME", raising=False)
    monkeypatch.delenv("IDIOLECTS_DEFER_JUDGE", raising=False)
    monkeypatch.setenv("IDIOLECTS_CACHE", str(tmp_path / "cache.sqlite"))


def test_frozen_guarded_prompts():
    # Entire recursive path/content digest in the E4/E14 manifests, including files Git might ignore.
    hashes = e19.prompt_hashes(config.PROMPTS)
    assert len(hashes) == 26
    assert protocol.digest(hashes) == "b0d73f9dd9e3c59ddf02364c8ac344da4cacaeaba8f423adb5c67a45e51f80be"
    assert not e19.E19_PROMPTS.is_relative_to(config.PROMPTS)


def test_templates_verbatim_and_renderable():
    # Contract digests are from the four fenced text blocks of Route-B §3, including the final LF.
    digests = {
        "writer_contract_v1_agent": "90ca8a3876c9e3d8217e0e608c32df778c9b468d2efeb7f7339fcf8a1ed54b95",
        "writer_contract_v1_memory": "e9efc6e260d953ebc196747ac3aceabd188ad51d24750bdb51348199cf05570d",
        "reader_notes_contract_v1": "aad7b492e5534c028e7b3712e9d1f83728f634626db337019115b3d1b21c1809",
        "reader_lme_contract_v1": "6d70d51bad3a4132fa62b477b32db8c98c8873dcbb330fe5eb60cb71b31ff627",
        "writer_epistemic_agent": "ade572a036c4b925451f6b6d979cd9df5f4ee831027216d55f50f5ce85d79496",
        "writer_epistemic_memory": "110ce5d461911d7a919ed4b5498a2669c1e786137cee3dd346d6565285687b4c",
        "reader_notes_epistemic": "da8d5d92c72fc617563dbca1892aad77e4e950795db93c69750f33d1916ae21a",
        "reader_lme_epistemic": "1e280c9f8579909934b108cedf8199c3abab8df0e51dd963650551c90d44513a",
        "writer_surgical_agent": "06ef6384784cfaca87a16e333ac68fa8e48519c209845984274134f3a6cf4f7c",
        "writer_surgical_memory": "64f7c6003a90e50c194d30beffa8d17436054a5bcc15445d31ff913658988b2d",
        "reader_notes_surgical": "0fff4cbd8f106147b0da252456ff4b1c0e89da9258ad3be91c21d901b0ac0b16",
        "reader_lme_surgical": "cce56b196ccbd3eaa7ff9833c555a9f0e07dfe2a2937362b654f50485cd92841",
        "writer_focused_2slot_agent": "84317ca897237aedaf5dab44fd35de041cb9a3b77d0d5a791318b2c95127a3cf",
        "writer_focused_2slot_memory": "64f7c6003a90e50c194d30beffa8d17436054a5bcc15445d31ff913658988b2d",
        "writer_focused_prose_agent": "1eaf5b7b788330ce10059eed42ccfc37c187736006c4134c222ac20237e36af4",
        "writer_focused_prose_memory": "64f7c6003a90e50c194d30beffa8d17436054a5bcc15445d31ff913658988b2d",
    }
    assert (e19.E19_PROMPTS / "reader_notes_surgical.txt").read_bytes() == (
        config.PROMPTS / "reader_notes_default.txt").read_bytes()
    assert (e19.E19_PROMPTS / "writer_focused_2slot_memory.txt").read_bytes() == (
        e19.E19_PROMPTS / "writer_surgical_memory.txt").read_bytes()
    assert (e19.E19_PROMPTS / "writer_focused_prose_memory.txt").read_bytes() == (
        e19.E19_PROMPTS / "writer_surgical_memory.txt").read_bytes()
    assert {p.stem for p in e19.E19_PROMPTS.iterdir()} == set(digests)
    for name, digest in digests.items():
        path = e19.E19_PROMPTS / (name + ".txt")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if name.startswith("writer"):
            expected = {"material", "budget", "previous_notes" if name.endswith("memory") else "task_statement"}
        else:
            expected = {"summary", "framing"} | ({"question_date", "question"} if "lme" in name else set())
        body = path.read_text()
        assert {key for _, key, _, _ in Formatter().parse(body) if key} == expected
        rendered = body.format(**{k: f"VALUE_{k}" for k in expected})
        assert all(f"VALUE_{k}" in rendered for k in expected)


QTYPES = ("single-session-user", "single-session-assistant", "multi-session", "knowledge-update",
          "temporal-reasoning", "single-session-preference")


def instance(task, split, i, *, abstention=False):
    iid = f"{task}-{split}-{i:03}" + ("_abs" if abstention and task == e19.LME else "")
    inst = Instance(task, iid, split, "Find Sol.", [Step("Inspect", "search[city]", "[City] Sol.")],
                    gold_answer=["Sol"])
    if task == "alfworld":
        inst.task_statement = "Inspect the drawer."
        inst.meta = dict(gamefile=f"{split}/episode-{i // 2}", searched=["drawer 1"])
    elif task == "musique":
        inst.meta = dict(raw={"paragraphs": [dict(title="City", paragraph_text="Sol is the city."),
                                              dict(title="Map", paragraph_text="Star map.")]}, prefix_retrieved=[0, 1])
    else:
        inst.task_statement, inst.prefix = "", []
        inst.history = [dict(session_id="1", date="2023/05/01", turns=[dict(role="user", content="I live in Sol.")])]
        inst.meta = dict(question="Not disclosed?" if abstention else "Which city?", question_type=QTYPES[i % 6],
                         question_date="2023/05/02", abstention=abstention,
                         group="Abstention" if abstention else "QA", memory_chunks=[[dict(session=0, start=0, end=1)]],
                         bounded_haystack={"version": protocol.component_versions(e19.LME)["lme_variant"]})
    return inst


def write_split(b, *, extra=0):
    for task in config.TASKS:
        io.write_all(b.data_dir / "instances" / task / (b.split + ".jsonl"),
                     [instance(task, b.split, i, abstention=i == b.limit - 1) for i in range(b.limit + extra)])


def test_default_cohorts_and_episode_disjointness():
    dev, test = e19.Benchmark("dev"), e19.Benchmark("test")
    write_split(dev, extra=4)
    assert (dev.limit, test.limit) == (60, 150)
    assert len(dev.cohort("alfworld")) == 60  # Dev can finish with the test file still absent.
    write_split(test, extra=2)
    for t in config.TASKS:
        cohort = test.cohort(t)
        assert len(cohort) == 150
        assert cohort[-1].instance_id.startswith(f"{t}-test-149")
    path = test.data_dir / "instances/alfworld/test.jsonl"
    rows = list(io.read(path))
    rows[0]["meta"]["gamefile"] = dev.cohort("alfworld")[0].meta["gamefile"]
    io.write_all(path, rows)
    with pytest.raises(ValueError, match="overlap"):
        test.cohort("alfworld")


class FakeLLM:
    def __init__(self, replies=None):
        self.replies = iter(replies) if replies is not None else None
        self.calls = []

    def chat(self, mid, messages, **kwargs):
        self.calls.append((mid, deepcopy(messages), kwargs))
        if self.replies is not None:
            return next(self.replies)
        p = messages[0]["content"]
        if mid == judge.JUDGE:
            return "yes" if "Model Response: Sol" in p or "Model Response: I do not know" in p else "no"
        if "Length target:" in p:
            return ("baseline-note" if p.startswith(("You are an AI assistant with a long-term memory",
                                                      "You are an AI agent")) and "Verified:" not in p
                    else "candidate-note")
        if "text-based household" in p:
            return "Thought: Check.\nAction: examine drawer 1"
        if "multi-hop question" in p:
            if "candidate-note" in p and len(messages) == 1:
                return "Thought: Retrieve.\nAction: search[city]"
            answer = "Sol" if "candidate-note" in p else "Wrong"
            return f"Thought: Submit.\nAction: answer[{answer}]"
        if "Not disclosed?" in p:
            return "I do not know." if "baseline-note" in p else "Wrong"
        return "Wrong" if "baseline-note" in p else "Sol"


class Room(agent.Env):
    def __init__(self):
        self.solved = self.closed = False

    def observation(self):
        return "At drawer 1."

    def step(self, action):
        self.solved = action == "examine drawer 1"
        return "an observation " * 80, True

    def won(self):
        return self.solved

    def close(self):
        self.closed = True


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())


@pytest.fixture
def fake_models(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(e19, "client", lambda b: llm)
    monkeypatch.setattr(writer, "_tokenizer", lambda m: Tokenizer())
    monkeypatch.setattr(AlfWorld, "env_at_cut", lambda self, inst: Room())
    return llm


@pytest.mark.parametrize("task", config.TASKS)
@pytest.mark.parametrize("arm", ["default", "schema"])
def test_baseline_prompts_and_physics_match_legacy(arm, task, fake_models):
    inst = instance(task, "dev", 0)
    adapter, cond = tasks.get(task), e19.ARMS[arm]
    a, b = FakeLLM(), FakeLLM()
    expected = writer.write(a, adapter, inst, "M2", "medium", cond, "E19_dev")
    actual = e19.write_one(b, adapter, inst, "M2", cond, "E19_dev")
    assert actual.pop("n_tokens") == len(actual["text"].encode())
    assert actual == run._stamp_record(expected, protocol.component_versions(task))
    assert a.calls == b.calls
    assert actual["budget_words"] == {"alfworld": 120, "musique": 100, e19.LME: 300}[task]
    responses = ["bad format"] * 3 if task == "alfworld" else None
    a, b = FakeLLM(responses), FakeLLM(responses)
    expected = reader.read(a, adapter, inst, "M3", "candidate-note", cond, exp="E19_dev", writer="M2", budget="medium")
    actual = e19.read_one(b, adapter, inst, "M3", "M2", "candidate-note", cond, "E19_dev")
    assert a.calls == b.calls
    assert actual == run._stamp_record(expected, protocol.component_versions(task))
    if task == "alfworld":
        assert actual["error"] == "parse" and actual["steps"] == 30
        assert actual["meta"]["parse_failures"] == 3 and actual["meta"]["fold_system"]
        assert "Current observation: At drawer 1." in b.calls[0][1][0]["content"]
    elif task == "musique":
        assert (actual["answer"], actual["f1"], actual["steps"], actual["repeated_work"]) == ("Sol", 1, 2, 0.5)
    else:
        assert [c[0] for c in b.calls] == ["M3", judge.JUDGE]
        assert b.calls[0][2] == dict(max_tokens=128, temperature=0.0, sample=0)


def test_c3_retries_hard_cut_and_a5_noop_merge(fake_models):
    inst = instance(e19.LME, "dev", 0)
    inst.meta["memory_chunks"] *= 2
    too_long = " ".join(["old"] * 331)
    previous = " ".join(["old"] * 300)
    llm = FakeLLM([too_long, too_long, too_long, previous, "old and new"])
    row = e19.write_one(llm, tasks.get(e19.LME), inst, "M3", e19.ARMS["epistemic_wr"], "E19_dev")
    assert len(llm.calls) == 5
    assert "Attempt 3:" in llm.calls[2][1][-1]["content"]
    assert previous in llm.calls[3][1][0]["content"]
    assert "identical to CURRENT NOTES" in llm.calls[4][1][0]["content"]
    assert not row["first_try_ok"] and row["truncated"] and row["raw_text"] == previous
    assert (row["text"], row["n_words"], row["n_tokens"]) == ("old and new", 3, 11)
    assert row["condition"] == "epistemic|-|S|words|t0.0"
    assert all(c[2] == dict(max_tokens=900, temperature=0.0, sample=0) for c in llm.calls)


@pytest.mark.parametrize(("solo", "joint", "wp"), [
    ("epistemic_w", "epistemic_wr", "epistemic"),
    ("contract_w", "contract_v1", "contract_v1"),
    ("surgical_w", "surgical_wr", "surgical"),
])
def test_shared_writer_race_sharded_read_resume_and_filtered_judge(solo, joint, wp, fake_models):
    b = e19.Benchmark("dev", 1)
    write_split(b)
    with ThreadPoolExecutor(2) as pool:
        writes = list(pool.map(lambda arm: e19.stage_write(b, arm, e19.LME, "M1"), [solo, joint]))
    assert sorted(writes) == [0, 1]
    row, = io.read(b.out / "summaries.jsonl")
    assert row["condition"] == wp + "|-|S|words|t0.0"
    for arm in (solo, joint):
        before = len(fake_models.calls)
        assert e19.stage_read(b, arm, e19.LME, "M2", "M1", defer_judge=True) == 1
        assert e19.stage_read(b, arm, e19.LME, "M2", "M1", defer_judge=True) == 0
        assert len(fake_models.calls) == before + 1
        prompt = fake_models.calls[-1][1][0]["content"]
        tmpl = e19.template(f"reader_lme_{e19.ARMS[arm].notes_prompt}", e19.ARMS[arm].notes_prompt)
        assert prompt == tmpl.format(framing="", summary=row["text"], question_date="2023/05/02", question="Not disclosed?")
    rows = list(io.read(b.out / "runs.jsonl"))
    assert all(r["success"] is None and r["meta"]["judge_pending"] for r in rows)
    assert e19.stage_judge(b, joint) == 1
    rows = {r["condition"]: r for r in io.read(b.out / "runs.jsonl")}
    assert rows[solo]["success"] is None and rows[joint]["success"] is not None
    assert e19.stage_judge(b, joint) == 0 and e19.stage_judge(b) == 1
    assert (b.out / "runs.jsonl.update.lock").is_file()


def test_manifest_rejects_changed_inputs_templates_and_orphaned_records(tmp_path, monkeypatch, fake_models):
    b = e19.Benchmark("dev", 2)
    write_split(b)
    prompts = tmp_path / "templates"
    shutil.copytree(e19.E19_PROMPTS, prompts)
    monkeypatch.setattr(e19, "E19_PROMPTS", prompts)
    assert e19.stage_write(b, "default", "musique", "M1") == 2
    manifest = b.out / "e19_protocol_musique.json"
    recorded = json.loads(manifest.read_text())
    assert len(recorded["e19_prompts"]) == 16 and recorded["component_versions"] == protocol.component_versions("musique")
    changed = prompts / "reader_lme_epistemic.txt"
    original = changed.read_text()
    changed.write_text(original + "changed")
    with pytest.raises(RuntimeError, match="changed"):
        e19.stage_write(b, "default", "musique", "M1")
    changed.write_text(original)
    records = b.cohort("musique")
    records[0].prefix[0].observation = "A different observation"
    io.write_all(b.data_dir / "instances/musique/dev.jsonl", records)
    with pytest.raises(RuntimeError, match="changed"):
        e19.stage_write(b, "default", "musique", "M1")
    manifest.unlink()
    with pytest.raises(RuntimeError, match="without"):
        e19.stage_write(b, "default", "musique", "M1")


def test_full_offline_pipeline_and_dev_winner_lock(tmp_path, fake_models):
    b = e19.Benchmark("dev", 2, tmp_path / "archives", tmp_path / "inputs")
    write_split(b, extra=1)
    cli = ["--split", "dev", "--limit", "2", "--results-dir", str(b.results_dir), "--data-dir", str(b.data_dir)]
    e19.main([*cli, "--stage", "write", "--writer-prompt", "epistemic", "--writer", "M1", "--task", "musique"])
    for task in config.TASKS:
        for arm in ("default", "epistemic_w"):
            for m in e19.MODELS:
                e19.stage_write(b, arm, task, m)
            for m in e19.MODELS:
                assert e19.stage_read(b, arm, task, m, workers=2, defer_judge=True) == 12
    assert len(list(io.read(b.out / "runs.jsonl"))) == 2 * 3 * 2 * 36
    assert len(list(io.read(b.out / "summaries.jsonl"))) == 2 * 3 * 2 * 6
    with pytest.raises(ValueError, match="Unjudged"):
        e19.stage_score(b)
    assert not (b.out / "summary.json").exists()
    assert e19.stage_judge(b, workers=2) == 144
    e19.main([*cli, "--stage", "score"])
    result = json.loads((b.out / "summary.json").read_text())
    report = (b.out / "REPORT.md").read_text()
    assert "epistemic_w" in report and "_abs (diagnostic)" in report and "Off gain episode CI" in report
    assert result["sources"] == {"default": "E19_dev", "epistemic_w": "E19_dev"}
    assert result["selection"]["winner"] == result["winner_lock"]["arm"] == "epistemic_w"
    assert result["winner_lock"]["condition"] == asdict(e19.ARMS["epistemic_w"])
    assert result["bootstrap_draws"] == 2000 and set(result["winner_lock"]["task_hashes"]) == set(config.TASKS)
    m = result["tasks"]["musique"]
    assert m["default"]["zero_search_pct"] == 100 and m["epistemic_w"]["zero_search_pct"] == 0
    assert m["epistemic_w"]["mean_repeated_work"] == 0.5
    assert (m["epistemic_w"]["parse_abort_pct"], m["epistemic_w"]["off_diagonal_gain_ci95_pp"]) == (0, [100, 100])
    assert {k: len(v) for k, v in m["epistemic_w"]["cells_pct"].items()} == {w: 6 for w in e19.MODELS}
    assert m["epistemic_w"]["writer_stats"]["n"] == 12 and m["epistemic_w"]["writer_stats"]["truncated_pct"] == 0
    lme = result["tasks"][e19.LME]["epistemic_w"]
    assert (lme["n_instances"], lme["n_primary"], lme["all_cell_mean_pct"]) == (2, 1, 100)
    assert lme["question_types"][QTYPES[0]] == dict(n_instances=1, n_runs=36, accuracy_pct=100)
    assert lme["abstention"] == dict(n_instances=1, n_runs=36, accuracy_pct=0)
    assert not (config.RESULTS / "E19_dev").exists() and not (b.results_dir / "E19_test").exists()
    assert all(mid in (*e19.MODELS, judge.JUDGE) for mid, _, _ in fake_models.calls)


def test_judge_preserves_concurrent_append_and_prior_label(fake_models, monkeypatch):
    b = e19.Benchmark("dev", 2)
    write_split(b)
    e19.stage_write(b, "epistemic_w", e19.LME, "M1")
    e19.stage_read(b, "epistemic_w", e19.LME, "M1", "M1", defer_judge=True)
    path = b.out / "runs.jsonl"
    rows = list(io.read(path))
    rows[0]["success"], rows[0]["meta"]["judge"] = 0.0, {"revision": "old"}
    rows[0]["meta"].pop("judge_pending")
    io.write_all(path, rows)
    extra = dict(rows[0], condition="contract_v1", success=None)
    original = e19.judge_answer

    def during(llm, inst, answer):
        if inst.instance_id == rows[0]["instance_id"]:
            io.append(path, extra)
        else:
            raise RuntimeError("simulated interruption")
        return original(llm, inst, answer)

    monkeypatch.setattr(e19, "judge_answer", during)
    with pytest.raises(RuntimeError, match="interruption"):
        e19.stage_judge(b, "epistemic_w")
    current = list(io.read(path))
    assert len(current) == 3 and current[2] == extra
    assert current[0]["meta"]["previous_judgments"] == [dict(success=0, judge={"revision": "old"})]
    assert current[0]["meta"]["judge"] == judge.lme_fingerprint() and current[1]["success"] is None
    monkeypatch.setattr(e19, "judge_answer", original)
    assert e19.stage_judge(b, "epistemic_w") == 1
    assert list(io.read(path))[-1] == extra


def fixture_records(b, arms, exp, *, pending=False):
    """Key-complete synthetic archives, with known cell outcomes and distinct writer lengths."""
    words = {"default": 20, "schema": 30, "stranger": 40, "para_P1": 50,
             "focused_2slot": 52, "focused_prose": 52, "focused_2slot_w": 52, "focused_prose_w": 52,
             "surgical_w": 55, "surgical_wr": 55,
             "contract_v1": 60, "contract_w": 60, "epistemic_w": 70, "epistemic_wr": 70}
    runs, summaries = [], {}
    for task in config.TASKS:
        items = b.cohort(task)
        if exp == b.exp:
            e19.guard(b, task, items, create=True)
        versions = protocol.component_versions(task)
        for arm in arms:
            for j, inst in enumerate(items):
                for wi, w in enumerate(e19.MODELS):
                    n = words[arm] + wi
                    s = Summary(exp, e19.SUMMARY_CONDITIONS[arm], task, inst.instance_id, w, "medium",
                                config.budget_words(task, "medium"), "word " * n, "raw", n, True, False)
                    summaries[s.key] = run._stamp_record(s, versions)
                    for r in e19.MODELS:
                        rec = Run(exp, arm, task, inst.instance_id, w, r, "medium")
                        if task == e19.LME:
                            rec.success = float((arm != "default") != inst.meta["abstention"])
                            rec.answer = "Sol"
                            if pending:
                                rec.success, rec.meta = None, {"judge_pending": True}
                            else:
                                rec.meta["judge"] = judge.lme_fingerprint()
                        else:
                            rec.success = float(w == r or (arm != "default" and j < len(items) // 2))
                            rec.transcript = [dict(action="answer[Sol]" if arm == "default" else "search[city]")]
                            rec.repeated_work = 0.5
                            rec.meta["parse_failures"] = 0
                        runs.append(run._stamp_record(rec, versions))
    return list(summaries.values()), runs


def store_fixture(b, arms, exp, **kwargs):
    summaries, rows = fixture_records(b, arms, exp, **kwargs)
    directory = b.results_dir / exp
    io.write_all(directory / "summaries.jsonl", summaries)
    io.write_all(directory / "runs.jsonl", rows)


def test_external_test_pairing_and_t25_bootstrap(tmp_path):
    b = e19.Benchmark("test", 8)
    write_split(e19.Benchmark("dev", 2))
    write_split(b, extra=1)
    for exp, arms in (("E4", ["default"]), ("E14", ["schema", "stranger"]), ("E10", ["para_P1"]),
                      (b.exp, ["contract_v1"])):
        store_fixture(b, arms, exp)
    e4 = b.results_dir / "E4/runs.jsonl"
    first = next(io.read(e4))
    for changes in ({"instance_id": "alfworld-test-008"}, {"sample": 1}, {"budget": "loose"}):
        io.append(e4, first | changes | {"success": 0.0})
    before = {p: p.read_bytes() for exp in ("E4", "E14", "E10") for p in (b.results_dir / exp).glob("*.jsonl")}
    result = e19.stage_score(b)
    assert result["sources"] == dict(default="E4", schema="E14", stranger="E14", para_P1="E10", contract_v1=b.exp)
    assert "selection" not in result and "winner_lock" not in result
    alf = result["tasks"]["alfworld"]
    m = alf["contract_v1"]
    assert m["n_primary"] == 8 and m["n_episodes"] == 4
    assert (m["diagonal_mean_pct"], m["off_diagonal_mean_pct"]) == (100, 50)
    assert m["off_diagonal_gain_pp"] == 50
    assert m["all_cell_gain_pp"] == pytest.approx(100 * 15 / 36)
    assert list(m["writer_means_pct"].values()) == pytest.approx([100 * 3.5 / 6] * 6)
    assert list(m["reader_means_pct"].values()) == pytest.approx([100 * 3.5 / 6] * 6)
    diag = np.eye(6, dtype=bool)
    base = np.tile(diag.astype(float), (8, 1, 1))
    arm = base.copy()
    arm[:4] = 1
    expected = metrics.bootstrap_diff(arm, base, lambda s: s[~diag].mean())
    assert m["off_diagonal_gain_ci95_pp"] == pytest.approx(100 * np.array(expected))
    assert m["off_diagonal_gain_episode_ci95_pp"] == [0, 100]
    assert m["off_diagonal_gain_ci95_pp"] != m["off_diagonal_gain_episode_ci95_pp"]
    assert m["delta_self_pp"] == pytest.approx(100 * metrics.delta_self(arm.mean(axis=0), list(e19.MODELS)))
    assert m["delta_self_ci95_pp"] == pytest.approx(100 * np.array(
        metrics.bootstrap(arm, lambda s: metrics.delta_self(s, e19.MODELS))))
    assert m["all_cell_gain_ci95_pp"] == pytest.approx(100 * np.array(metrics.bootstrap_diff(arm, base, np.mean)))
    for a, w in (("default", 20), ("schema", 30), ("stranger", 40), ("para_P1", 50)):
        s = alf[a]["writer_stats"]
        assert s["by_writer"]["M6"]["mean_words"] == w + 5
        assert (s["n"], s["first_try_ok_pct"], s["truncated_pct"]) == (48, 100.0, 0.0)
    lme = result["tasks"][e19.LME]["contract_v1"]
    assert lme["n_primary"] == 7 and lme["abstention"]["accuracy_pct"] == 0
    assert set(lme["question_types"]) == set(QTYPES)
    assert all(p.read_bytes() == data for p, data in before.items())
    assert all(r["condition"] == "contract_v1" for r in io.read(b.out / "runs.jsonl"))
    (b.results_dir / "E10/summaries.jsonl").unlink()
    assert e19.stage_score(b, ["contract_v1"], publish=False)["tasks"][e19.LME]["para_P1"]["writer_stats"] is None


@pytest.mark.parametrize("fault", ["missing", "duplicate", "version", "judgment"])
def test_score_rejects_incomplete_or_stale_paired_references(fault):
    b = e19.Benchmark("test", 2)
    write_split(e19.Benchmark("dev", 2))
    write_split(b)
    store_fixture(b, ["default"], "E4")
    path = b.results_dir / "E4/runs.jsonl"
    rows = list(io.read(path))
    if fault == "missing":
        rows[-1]["instance_id"] = "foreign-test-item"
    elif fault == "duplicate":
        rows.append(rows[-1])
    elif fault == "version":
        rows[-1]["component_versions"] = {}
    else:
        rows[-1]["meta"]["judge"] = {"revision": "wrong"}
    io.write_all(path, rows)
    with pytest.raises(ValueError, match="Missing|Duplicate|Unjudged"):
        e19.stage_score(b)
    assert not b.out.exists()


def test_dev_lock_rejects_changed_winning_template(tmp_path, monkeypatch, fake_models):
    dev, test = e19.Benchmark("dev", 4), e19.Benchmark("test", 4)
    write_split(dev)
    store_fixture(dev, ["contract_v1", "default"], dev.exp)
    assert e19.stage_score(dev)["winner_lock"]["arm"] == "contract_v1"
    write_split(test)
    prompts = tmp_path / "test-templates"
    shutil.copytree(e19.E19_PROMPTS, prompts)
    monkeypatch.setattr(e19, "E19_PROMPTS", prompts)
    p = prompts / "writer_contract_v1_agent.txt"
    p.write_text(p.read_text() + "different instructions")
    with pytest.raises(RuntimeError, match="locked dev winner"):
        e19.stage_write(test, "contract_v1", "musique", "M6")
    assert not (test.out / "summaries.jsonl").exists()


def test_test_reference_only_advance_scores_without_model_jobs(tmp_path):
    b = e19.Benchmark("test", 2)
    write_split(e19.Benchmark("dev", 2))
    write_split(b)
    store_fixture(b, ["default"], "E4")
    store_fixture(b, ["schema"], "E14")
    plan = queue.QueuePlan(b, ["default", "schema"])
    ops = tmp_path / "ops"
    preview = queue.enqueue(plan, "advance", ops_dir=ops)
    assert preview["complete"] and preview["scored_arms"] == ["default", "schema"]
    assert not b.out.exists() and not ops.exists()
    final = queue.enqueue(plan, "advance", ops_dir=ops, write=True)
    assert final["complete"] and final["specs"] == [] and not ops.exists()
    assert (b.out / "REPORT.md").exists() and not (b.out / "runs.jsonl").exists()
    assert not (b.out / "summaries.jsonl").exists()
    assert json.loads((b.out / "summary.json").read_text())["sources"] == {"default": "E4", "schema": "E14"}


def test_abstention_only_prefix_reports_diagnostic_and_cannot_select_winner():
    b = e19.Benchmark("dev", 1)
    write_split(b)
    store_fixture(b, ["default", "epistemic_w"], b.exp)
    result = e19.stage_score(b)
    m = result["tasks"][e19.LME]["default"]
    assert m["n_primary"] == 0 and m["off_diagonal_gain_pp"] is None
    assert m["abstention"] == dict(n_instances=1, n_runs=36, accuracy_pct=100)
    assert result["winner_lock"] is None
    assert "longmemeval has no primary QA items" in result["selection"]["candidates"]["epistemic_w"]["reasons"]


def candidate_metrics(gains, parse=0, trunc=0):
    return {task: dict(off_diagonal_gain_pp=g, parse_abort_pct=parse, writer_stats={"truncated_pct": trunc})
            for task, g in zip(config.TASKS, gains)}


def choose(**candidates):
    tasks_by_arm = {task: {a: by_task[task] for a, by_task in candidates.items()} for task in config.TASKS}
    return e19.select_winner(tasks_by_arm, ["default", "schema", *candidates])


def test_winner_worst_task_tolerance_equal_weight_and_writer_only_order():
    weaker = candidate_metrics([-0.5, 30, 30], parse=1.99, trunc=3)
    joint = candidate_metrics([0, 1, 1])
    assert choose(contract_v1=joint, epistemic_w=weaker)["winner"] == "epistemic_w"  # within 0.5
    joint["alfworld"]["off_diagonal_gain_pp"] = 0.001
    assert choose(contract_v1=joint, epistemic_w=weaker)["winner"] == "contract_v1"  # >0.5
    assert choose(epistemic_wr=joint, contract_w=joint)["winner"] == "contract_w"
    selected = choose(contract_v1=weaker, epistemic_w=candidate_metrics([-0.5, 1, 1]))
    assert selected["winner"] == "contract_v1"  # compare means before writer-only preference
    assert set(selected["candidates"]) == {"contract_v1", "epistemic_w"}


@pytest.mark.parametrize(("gains", "parse", "trunc"), [
    ((-0.501, 2, 2), 0, 0), ((0, 0, 2), 0, 0), ((0, 2, 0), 0, 0),
    ((0, 2, 2), 2.0, 0), ((0, 2, 2), 0, 3.01)])
def test_winner_rejects_each_failed_gate(gains, parse, trunc):
    s = choose(epistemic_w=candidate_metrics(gains, parse, trunc))
    assert s["winner"] is None and s["candidates"]["epistemic_w"]["reasons"]


@pytest.mark.parametrize("arm", ["epistemic_wr", "contract_v1"])
def test_joint_reader_gets_exact_agent_notes_block(arm, fake_models):
    task, cond = tasks.get("alfworld"), e19.ARMS[arm]
    inst = instance("alfworld", "dev", 0)
    actual = e19.read_one(fake_models, task, inst, "M2", "M1", "candidate-note", cond, "E19_dev")
    template = (e19.E19_PROMPTS / f"reader_notes_{cond.reader_prompt}.txt").read_text()
    notes = template.format(framing="", summary="candidate-note")
    assert fake_models.calls[0][1] == [{
        "role": "user", "content": f"{task.agent_system()}\n\n{inst.task_statement}\n\n{notes}\n\n"
                                   "Current observation: At drawer 1.\n\nContinue the task."}]
    assert len(actual["transcript"][0]["observation"]) == 500 and actual["repeated_work"] == 1


def test_dry_run_queue_plan_sharding_caps_and_test_lock(tmp_path, capsys):
    ops = tmp_path / "ops"
    dev = e19.Benchmark("dev")
    plan = queue.QueuePlan(dev)
    specs = queue.enqueue(plan, "all", ops_dir=ops)["specs"]
    assert not ops.exists() and not config.RESULTS.exists()
    assert len(plan.specs("write")) == 54 and len(plan.specs("read")) == 4 * 93
    assert {k[0] for k in plan.writes} == {"default", "epistemic", "contract_v1"}
    assert len({s["name"] for s in specs}) == len({s["env"]["IDIOLECTS_CACHE"] for s in specs}) == len(specs)
    for s in specs:
        name, model, cmd = s["name"], s["model"], s["cmd"]
        cap = {"M4": 4, "M5": 1, "M6": 2}.get(model, 8)
        assert s["max_num_seqs"] == cap and cmd[cmd.index("--workers") + 1] == str(cap)
        assert s["reuse_group"] == f"e19_dev_{model}"
        assert s["env"]["IDIOLECTS_CACHE"] == f"{{PROJECT}}/cache/E19_dev/{name}.sqlite"
        assert cmd[cmd.index("--limit") + 1] == "60"
        if "_write_" in name:
            assert name == f"e19_dev_write_{cmd[cmd.index('--writer-prompt') + 1]}_{s['task']}_{model}"
        if "_read_" in name:
            assert ("--writer" in cmd) == (s["task"] != e19.LME or model in ("M4", "M5", "M6"))
            assert ("--defer-judge" in cmd) == (s["task"] == e19.LME)
    for arm, s in plan.judges.items():
        assert s["name"] == f"e19_dev_judge_lme_{arm}" and s["priority"] == 62 and s["model"] == "J"
        assert s["cmd"][s["cmd"].index("--condition") + 1] == arm
    with pytest.raises(ValueError, match="explicit"):
        queue.QueuePlan(e19.Benchmark("test"))
    with pytest.raises(SystemExit) as err:
        queue.main(["--split", "test", "--stage", "all", "--write", "--ops-dir", str(ops)])
    assert err.value.code == 2 and "explicit --arms" in capsys.readouterr().err and not ops.exists()
    plan = queue.QueuePlan(e19.Benchmark("test"), ["default", "schema", "contract_w", "contract_v1"], priority=50)
    assert len(plan.specs("write")) == 18 and len(plan.specs("read")) == 186
    assert set(plan.judges) == {"contract_v1", "contract_w"} and all(s["priority"] == 60 for s in plan.specs("judge"))
    assert all("150" in s["cmd"] for s in plan.specs("all"))
    assert queue.main(["--split", "test", "--arms", "default", "schema", "--stage", "all", "--ops-dir", str(ops)]) == 0
    assert json.loads(capsys.readouterr().out)["specs"] == [] and not ops.exists()


def mark_done(ops, specs):
    for spec in specs:
        p = ops / spec["name"] / "status.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"state":"done"}')


def test_advance_verifies_keys_fans_out_judges_and_watches_through_score(tmp_path, fake_models, monkeypatch, capsys):
    ops = tmp_path / "ops"
    b = e19.Benchmark("dev", 2)
    write_split(b)
    arms = ["default", "epistemic_w", "epistemic_wr"]
    plan = queue.QueuePlan(b, arms)

    def advance(write=True):
        return queue.enqueue(plan, "advance", ops_dir=ops, write=write)

    initial = queue.enqueue(plan, "all", ops_dir=ops, write=True)
    assert len(initial["specs"]) == 36 and not initial["errors"]
    assert advance()["specs"] == []
    summaries, rows = fixture_records(b, arms, b.exp, pending=True)
    mark_done(ops, plan.writes["epistemic", "musique"])
    key = ("epistemic|-|S|words|t0.0", "musique", "musique-dev-001", "M6", "medium", 0)
    io.write_all(b.out / "summaries.jsonl", [s for s in summaries if e19.row_key(s, e19.SUMMARY_KEY) != key])
    waiting = advance()
    assert not waiting["specs"] and all("Missing 1 keys" in s for s in waiting["errors"]) and len(waiting["errors"]) == 2
    io.write_all(b.out / "summaries.jsonl", summaries)
    preview = advance(write=False)
    assert len(preview["specs"]) == 72 and not preview["errors"]
    assert len(list((ops / "queue").glob("*.json"))) == 36
    assert advance()["specs"] == preview["specs"] and advance()["specs"] == []
    first = ops / "queue" / (preview["specs"][0]["name"] + ".json")
    existing = json.loads(first.read_text())
    first.write_text(json.dumps(existing | {"priority": 10, "enabled": False}))
    mark_done(ops, plan.specs("write"))
    assert len(advance()["specs"]) == 3 * 93 - 72
    assert json.loads(first.read_text())["priority"] == 10
    missing = next(r for r in rows if r["task"] == e19.LME and r["condition"] == "epistemic_wr")
    io.write_all(b.out / "runs.jsonl", [r for r in rows if r is not missing])
    for a in ("epistemic_w", "epistemic_wr"):
        mark_done(ops, plan.reads[a, e19.LME])
    ready = advance()
    assert ready["specs"] == [plan.judges["epistemic_w"]] and "Missing 1 keys" in ready["errors"][0]
    assert not ready["complete"]
    io.append(b.out / "runs.jsonl", missing)
    mark_done(ops, plan.specs("read"))
    assert set(s["name"] for s in advance()["specs"]) == {plan.judges[a]["name"] for a in ("default", "epistemic_wr")}
    mark_done(ops, plan.specs("judge"))
    blocked = advance()
    assert blocked["errors"] and "Unjudged" in blocked["errors"][0] and not (b.out / "summary.json").exists()

    sleeps = []
    def finish_judge(interval):
        sleeps.append(interval)
        assert len(sleeps) == 1
        assert e19.stage_judge(b) == 3 * 2 * 36
    monkeypatch.setattr(queue.time, "sleep", finish_judge)
    assert queue.main(["--split", "dev", "--arms", *arms, "--stage", "advance", "--limit", "2", "--watch",
                       "--interval", "60", "--write", "--ops-dir", str(ops)]) == 0
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert reports[-1]["complete"] and sleeps == [60] and set(reports[-1]["scored_arms"]) == set(arms)
    files = [b.out / "summary.json", b.out / "REPORT.md"]
    mtimes = [p.stat().st_mtime_ns for p in files]
    assert advance()["specs"] == [] and [p.stat().st_mtime_ns for p in files] == mtimes


def test_round2_exp_reuses_e19_dev_default_and_locks_for_test(tmp_path, monkeypatch, fake_models):
    dev1 = e19.Benchmark("dev", 4)
    dev2 = e19.Benchmark("dev", 4, exp_name="E19_dev_v2")
    test = e19.Benchmark("test", 4)
    write_split(dev1)
    write_split(test)
    store_fixture(dev1, ["default"], dev1.exp)
    # Round 1 had no passing challenger (winner_lock is None).
    r1 = e19.stage_score(dev1)
    assert r1["winner_lock"] is None
    before_r1 = {p: p.read_bytes() for p in dev1.out.glob("*")}

    # QueuePlan for E19_dev_v2 runs only surgical arms and passes --exp E19_dev_v2.
    plan = queue.QueuePlan(dev2, ["default", "surgical_w", "surgical_wr"])
    assert len(plan.specs("write")) == 18 and len(plan.specs("read")) == 2 * 93 and len(plan.specs("judge")) == 2
    for s in plan.specs("all"):
        assert s["name"].startswith("e19_dev_v2_")
        assert s["cmd"][s["cmd"].index("--exp") + 1] == "E19_dev_v2"
        assert s["env"]["IDIOLECTS_CACHE"].startswith("{PROJECT}/cache/E19_dev_v2/")

    store_fixture(dev2, ["surgical_w", "surgical_wr"], dev2.exp)
    # Exact tie favors writer-only surgical_w.
    tied = e19.stage_score(dev2)
    assert tied["sources"] == {"default": "E19_dev", "surgical_w": "E19_dev_v2", "surgical_wr": "E19_dev_v2"}
    assert tied["winner_lock"]["arm"] == "surgical_w"
    assert all(p.read_bytes() == data for p, data in before_r1.items())

    # If surgical_w drops 1 LME outcome while surgical_wr holds, surgical_wr wins and locks for test.
    rows = list(io.read(dev2.out / "runs.jsonl"))
    target = next(r for r in rows if r["condition"] == "surgical_w" and r["task"] == e19.LME
                  and not r["instance_id"].endswith("_abs") and r["writer"] != r["reader"])
    target["success"] = 0.0
    io.write_all(dev2.out / "runs.jsonl", rows)
    r2 = e19.stage_score(dev2)
    assert r2["winner_lock"]["arm"] == "surgical_wr"

    prompts = tmp_path / "tampered-templates"
    shutil.copytree(e19.E19_PROMPTS, prompts)
    monkeypatch.setattr(e19, "E19_PROMPTS", prompts)
    p = prompts / "reader_lme_surgical.txt"
    p.write_text(p.read_text() + "\nextra")
    with pytest.raises(RuntimeError, match="locked dev winner"):
        e19.stage_write(test, "surgical_wr", e19.LME, "M1")


def test_c23_judge_16k_fallback_and_additive_prompt_compatibility(tmp_path, monkeypatch):
    b = e19.Benchmark("dev", 1)
    write_split(b)
    inst = b.cohort(e19.LME)[0]

    class LengthOnceLLM:
        def __init__(self):
            self.max_tokens = []

        def chat(self, mid, messages, **kwargs):
            self.max_tokens.append(kwargs.get("max_tokens"))
            if len(self.max_tokens) == 1:
                raise RuntimeError("J returned no final text (finish_reason=length)")
            return "yes"

    llm = LengthOnceLLM()
    assert e19.judge_answer(llm, inst, "I do not know.") == 1.0
    assert llm.max_tokens == [8192, 16384]

    prompts = tmp_path / "additive-prompts"
    shutil.copytree(e19.E19_PROMPTS, prompts)
    monkeypatch.setattr(e19, "E19_PROMPTS", prompts)
    e19.guard(b, "musique", b.cohort("musique"), create=True)
    (prompts / "writer_future_agent.txt").write_text("Future template {task_statement} {material} {budget} words\n")
    assert e19.guard(b, "musique", b.cohort("musique"))["e19_prompts"]["writer_future_agent.txt"]
