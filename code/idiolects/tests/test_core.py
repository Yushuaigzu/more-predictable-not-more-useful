"""Unit tests for the pieces every table depends on. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from idiolects import metrics as mx
from idiolects import tables
from idiolects.agent import parse_turn
from idiolects.reader import score_probe
from idiolects.schemas import Step
from idiolects.tasks.alfworld import key_facts, parse_state, probes
from idiolects.tasks.musique import BM25, SearchEnv
from idiolects.textutil import count_words, exact_match, set_f1, token_f1, truncate_words

M = ["M1", "M2", "M3", "M4", "M5", "M6"]


# ---- metrics -----------------------------------------------------------------------------------
def additive(delta, rng=None):
    a = np.array([0.1, 0.3, -0.1, 0.2, 0.0, -0.2])
    b = np.array([-0.05, 0.15, 0.0, 0.1, -0.1, 0.05])
    return 0.5 + a[:, None] + b[None, :] + delta * np.eye(6)


def test_cell_model_recovers_bumps_exactly():
    for d in [0.0, 0.05]:
        S = additive(d)
        assert mx.delta_self(S) == pytest.approx(d, abs=1e-12)
        assert np.allclose(mx.per_reader_self(S), d)


def test_family_and_self_bumps_are_separated():
    fam = mx.masks(M)["family"]
    S = additive(0.04) + 0.07 * fam
    fit = mx.cell_fit(S, M)
    assert fit["dself"] == pytest.approx(0.04) and fit["dfam"] == pytest.approx(0.07)


def test_writer_and_reader_effects_do_not_leak():
    S = additive(0.0)
    assert np.allclose(mx.double_center(S), 0)
    assert mx.delta_self(S, M) == pytest.approx(0.0, abs=1e-12)


def test_perm_p():
    assert mx.perm_p(additive(0.1)) == pytest.approx(1 / 720)
    p0 = mx.perm_p(additive(0.0) + np.random.default_rng(0).normal(0, 1e-3, (6, 6)))
    assert p0 > 0.01


def test_family_masks():
    m = mx.masks(M)
    assert m["self"].sum() == 6 and m["family"].sum() == 4 and m["cross"].sum() == 26


def test_cube_and_bootstrap():
    rng = np.random.default_rng(1)
    rows = []
    S = additive(0.08)
    for i in range(400):
        for wi, w in enumerate(M):
            for ri, r in enumerate(M):
                rows.append({"instance_id": f"i{i}", "writer": w, "reader": r, "success": float(rng.random() < S[wi, ri])})
    df = pd.DataFrame(rows)
    insts, arr = mx.cube(df, "success", M)
    assert arr.shape == (400, 6, 6)
    est = mx.delta_self(mx.cell_means(arr))
    lo, hi = mx.bootstrap(arr, mx.delta_self, n_boot=300)
    assert lo < 0.08 < hi and lo < est < hi and lo > 0


def test_handoff_retention():
    S = np.array([[0.5, 0.6]])
    hr = mx.handoff_retention(S, np.array([0.2, 0.2]), np.array([0.8, 0.6]))
    assert hr[0, 0] == pytest.approx(0.5) and hr[0, 1] == pytest.approx(1.0)


# ---- text --------------------------------------------------------------------------------------
def test_truncate_and_count():
    t = "one two\nthree  four five"
    assert count_words(truncate_words(t, 3)) == 3
    assert truncate_words(t, 3) == "one two\nthree"
    assert truncate_words(t, 10) == t


def test_answer_matching():
    assert exact_match("The Eiffel Tower.", ["eiffel tower"]) == 1
    assert token_f1("Paris France", ["Paris"]) == pytest.approx(2 / 3)
    assert set_f1(["countertop 1", "fridge 1"], ["fridge 1", "countertop 1", "sink 1"]) == pytest.approx(0.8)
    assert score_probe("yesno", "Yes, it has.", ["yes"]) == 1
    assert score_probe("set", "fridge 1, countertop 1", ["fridge 1", "countertop 1", "sinkbasin 1"]) == 1


def test_parse_turn():
    assert parse_turn("Thought: go\nAction: go to fridge 1") == ("go", "go to fridge 1")
    assert parse_turn("no action here")[1] is None
    assert parse_turn("Thought: a\nAction: look\nAction: search[x]")[1] == "search[x]"


# ---- ALFWorld gold state -----------------------------------------------------------------------
TS = "You are in the middle of a room. Your task is to: put a clean apple in fridge."
STEPS = [
    Step("", "go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1, a bread 1, and a knife 2."),
    Step("", "take apple 1 from countertop 1", "You pick up the apple 1 from the countertop 1."),
    Step("", "go to sinkbasin 1", "You arrive at sinkbasin 1. On the sinkbasin 1, you see nothing."),
    Step("", "clean apple 1 with sinkbasin 1", "You clean the apple 1 using the sinkbasin 1."),
    Step("", "go to fridge 1", "You arrive at fridge 1. The fridge 1 is closed."),
    Step("", "open fridge 1", "You open the fridge 1. The fridge 1 is open. In it, you see a egg 1."),
]


def test_alfworld_state_and_probes():
    st = parse_state(STEPS, TS)
    assert st["held"] == "apple 1"
    assert ("clean", "apple 1") in st["xforms"]
    assert st["searched"] == ["countertop 1", "sinkbasin 1", "fridge 1"]
    assert st["needed"] == ["clean"]
    kf = key_facts(st)
    assert kf[0] == "The agent is holding apple 1." and "The apple 1 has been cleaned." in kf
    ps = probes(st, "x")
    assert len(ps) == 4 and ps[0].gold == ["apple 1"] and ps[3].gold == ["yes"]


# ---- MuSiQue env -------------------------------------------------------------------------------
EX = {"paragraphs": [{"title": "Alpha", "paragraph_text": "Alpha was founded by Bob Smith in 1901."},
                     {"title": "Bob Smith", "paragraph_text": "Bob Smith was born in Leeds."},
                     {"title": "Gamma", "paragraph_text": "Unrelated text about rivers."}]}


def test_bm25_and_env():
    assert BM25([p["title"] + " " + p["paragraph_text"] for p in EX["paragraphs"]]).top("who founded Alpha", 1) == [0]
    env = SearchEnv(EX, 2, ["Leeds"], prefix_retrieved={0, 1})
    obs, done = env.step("search[Bob Smith birthplace]")
    assert "Leeds" in obs and not done and env.n_repeat == 1
    obs, done = env.step("answer[Leeds]")
    assert done and env.won()


# ---- tables ------------------------------------------------------------------------------------
def test_table_inventory_matches_plan():
    assert list(tables.SPECS) == [f"T{i:02d}" for i in range(30)]
    for tid in tables.SPECS:
        md, empty = tables.render(tid, template=True)
        assert md.startswith(f"**{tid}.")
        assert empty >= 0


def test_write_cells_validates(tmp_path, monkeypatch):
    from idiolects import config
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    tables.write_cells("T06", {("M1", "M2"): "50.0"})
    assert tables.read_cells("T06")[("M1", "M2")] == "50.0"
    with pytest.raises(KeyError):
        tables.write_cells("T06", {("M7", "M2"): "1"})
    md, empty = tables.render("T06")
    assert "50.0" in md and empty == 8 * 7 - 1
