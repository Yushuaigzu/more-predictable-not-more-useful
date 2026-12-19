"""Small counterexamples for the paper estimands, pairing rules and review safeguards."""
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
import pytest

from dialects_v2 import audit, design, order, phase_b, routing, stats
from manuscript import analyze as a, check, collect, materials, prepare, scorecard, sources, workbook


def test_regression_is_weighted_reciprocal_swap_for_this_panel():
    rng = np.random.default_rng(7)
    y = rng.integers(2, size=(9, 6, 6), dtype=np.uint8)
    first, second, change = a.swaps(y)
    np.testing.assert_allclose((first+second)/2, change)
    np.testing.assert_allclose(change @ a.WEIGHT, stats.delta(y), atol=1e-12)
    assert len(a.PAIRS) == 13 and min(a.WEIGHT) > 0
    own = np.eye(6)[None]
    np.testing.assert_allclose(a.delta(own), 1)
    # Writer- and reader-only changes leave the contrast invariant.
    np.testing.assert_allclose(a.delta(y + rng.normal(size=(9, 6, 1)) + rng.normal(size=(9, 1, 6))),
                               a.delta(y), atol=1e-12)


def test_positive_swap_can_favour_one_writer_for_both_readers():
    x = np.zeros((2, 6, 6))
    x[:, 0, [0, 2]] = [.9, .6]
    x[:, 2, [0, 2]] = [.3, .4]
    row = a.pair_report(x, np.ones((2, 2)))["pairs"]["M1-M3"]
    assert row["first"]["estimate"] == pytest.approx(.6)
    assert row["second"]["estimate"] == pytest.approx(-.2)
    assert row["swap"]["estimate"] == pytest.approx(.2)


def test_calibration_tie_never_uses_evaluation_labels():
    dev = np.zeros((3, 6, 6))
    y = np.zeros((5, 6, 6))
    y[:, 5, :] = 1
    row = a.reader_selection(dev, y, np.ones((4, 3)), np.ones((4, 5)))
    assert row["writer"] == "M1" and row["per_reader"] == ["M1"]*6
    assert row["common_ties"] == [f"M{i+1}" for i in range(6)]
    assert row["individual_tie_range"] == [0, 1]
    assert row["scores"]["common"] == 0 and row["scores"]["self"] == pytest.approx(1/6)
    assert row["gaps"]["other_five"]["estimate"] == pytest.approx(-1/5)
    assert row["reader_selection_frequency"] == [[1., 0, 0, 0, 0, 0]]*6
    with pytest.raises(ValueError, match="Incomplete"):
        a.reader_selection(dev, y*np.nan, np.ones((4, 3)), np.ones((4, 5)))


def test_reselection_recomputes_assignment_for_each_draw():
    dev, y = np.zeros((2, 6, 6)), np.zeros((2, 6, 6))
    dev[0, 0, :] = dev[1, 1, :] = 1
    y[:, 1, :] = 1
    row = a.reader_selection(dev, y, np.eye(2), np.eye(2))
    assert row["selection_frequency"][:2] == [.5, .5]
    assert row["gaps"]["common_self"]["ci95"] == pytest.approx([-1/6]*2)
    assert row["gaps"]["common_self"]["reselected"] == pytest.approx([.025-1/6, .975-1/6])


def test_dependence_preserves_entire_clusters_and_strata():
    rng = np.random.default_rng(13)
    groups = np.array([1, 2, 1, 3, 4, 5])
    strata = np.array([0, 0, 0, 1, 1, 1])
    draws = a.resample(groups, rng, strata, 40)
    assert np.array_equal(draws[:, 0], draws[:, 2])
    assert (draws[:, :2].sum(1) == 2).all() and (draws[:, 3:].sum(1) == 3).all()
    with pytest.raises(ValueError, match="crosses strata"):
        a.resample([0, 0], rng, [0, 1], 4)


def test_overlap_includes_indirect_links_without_conflating_final_hops():
    def item(*ids):
        return dict(instance_id="3hop__"+"_".join(map(str, ids)), meta=dict(hops=len(ids),
                    raw=dict(question_decomposition=[{"id": k} for k in ids])))
    values = collect.musique_splits([item(2, 3, 9)], [item(0, 1, 9), item(2, 4, 5),
                                                      item(4, 6, 7), item(8, 11, 12)])
    assert values["overlap_last"].tolist() == [True, False, False, False]
    assert values["overlap_any"].tolist() == [True, True, False, False]
    assert values["overlap_connected"].tolist() == [True, True, True, False]
    assert values["joint_last"][0] == values["joint_last"][1]
    with pytest.raises(ValueError, match="Decomposition"):
        collect.musique_splits([dict(item(1, 2), instance_id="bad__2_1")], [item(0, 3)])


def test_visible_paths_never_enter_masked_endpoints():
    x = np.ones((3, 6, 6, 4, 3), np.uint8)
    hidden = np.ones((3, 6, 6, 4, 4, 3), np.uint8)
    hidden[:, :, :, np.arange(4), np.arange(4), 2] = 0
    report = a.missing_edge(x, hidden)
    assert report["endpoint"]["visible_change"]["estimate"] == 0
    assert report["endpoint"]["hidden_change"]["estimate"] == -1
    assert report["last_hop"]["hidden"]["estimate"] == 1


def test_pair_verification_keeps_only_two_verified_writers():
    x = np.zeros((4, 6, 6))
    y = np.tile(np.eye(6), (4, 1, 1))
    layout = np.zeros((4, 6), int)
    layout[0, [0, 2]] = [1, 2]
    layout[1, [1, 3]] = [2, 2]
    layout[2, [0, 1]] = [1, 1]  # same family, ineligible
    layout[3, 0] = 2
    report = a.verified_pairs(y, x, layout, np.arange(4)%2, np.ones((2, 4)))
    assert report["exact"]["observations"] == 2
    assert report["mixed"]["observations"] == report["chains"]["observations"] == 1
    assert report["edges"]["gap"]["estimate"] is None
    assert report["mixed"]["gap"]["ci95"] is None
    assert report["exact"]["gap"]["estimate"] == pytest.approx(1)


def test_matching_rank_and_reproducibility_guard():
    assert a.identity_rank(np.ones((6, 6))) == [1, 720]
    assert a.identity_rank(np.eye(6)) == [1, 1]
    assert a.holm({"a": .03, "b": .001, "c": .04}) == {"b": .003, "a": .06, "c": .06}
    assert check.compare({"value": [1.0, 1, True]}, {"value": [1+1e-11, 1, True]}) == 3
    for bad in [float("nan"), 1.0003, None, "1"]:
        with pytest.raises(ValueError, match="value"):
            check.compare({"value": bad}, {"value": 1.0})


def test_materials_reproduce_original_prompts_and_parser(tmp_path):
    import importlib.util
    path = tmp_path/"materials.py"
    path.write_text(materials.source())
    spec = importlib.util.spec_from_file_location("paper_materials", path)
    portable = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(portable)
    sample = portable.worlds("pilot-d", 24)
    assert sample == design.worlds("pilot-d", 24)
    case = sample[2]
    assert list(portable.menus(case)) == list(phase_b.menus(case))
    assert list(portable.order_jobs(case)) == list(order.jobs(case))
    authors = {m: portable.write_case(case, portable.tally(case, ["A"]*24), lambda *args: "test")
               for m in design.MODELS}
    assert list(portable.jobs(case, authors, "two_one")) == list(routing.jobs(case, authors, "two_one"))
    assert portable.layout(case["stages"][0], design.table(case["stages"][0])) == "pairs"
    assert "from idiolects" not in path.read_text()


def test_bundle_has_no_ambient_files_and_cannot_use_parent_paths(tmp_path):
    src = tmp_path/"one"
    src.write_text("sample")
    (tmp_path/"private").write_text("excluded")
    prepare.pack(tmp_path/"a.zip", {"test.csv": src})
    prepare.pack(tmp_path/"b.zip", {"test.csv": src})
    with ZipFile(tmp_path/"a.zip") as z:
        assert z.namelist() == ["test.csv"]
    assert (tmp_path/"a.zip").read_bytes() == (tmp_path/"b.zip").read_bytes()
    with pytest.raises(ValueError, match="archive path"):
        prepare.pack(tmp_path/"bad.zip", {"../test.csv": src})


def test_bad_inventory_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "SUMMARY", tmp_path)
    (tmp_path/"inventory.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="inventory"):
        sources.checked_summary()


@pytest.mark.skipif(not (sources.SUMMARY/"inventory.json").exists() or not (audit.BASE/"server.zip").exists(),
                    reason="The private releases are separate from the code checkout")
def test_review_reconciles_the_frozen_copies_without_rewriting_sources(tmp_path):
    with audit.snapshot() as bundle:
        review = scorecard.reconcile(bundle, sources.checked_summary())
    assert review["totals"] == {"archived": 1122, "placeholder": 11, "fixed": 65, "missing": 127, "review": 24}
    assert len(review["changes"]) == 260 and sum(row[-2] is None for row in review["changes"]) == 249
    assert len(review["omissions"]) == 138 and len(review["tables"]["T29"]) == 12
    path = tmp_path/"copy.xlsx"
    workbook.record_workbook(review, path)
    book = load_workbook(path)
    assert len(book.sheetnames) == 35
    assert book["目录"]["A4"].hyperlink.location == "'T29'!A1"
    assert book["T29"]["A1"].hyperlink.location == "'目录'!A1"
    assert book["T29"]["F4"].value == "未支持"
    assert book["T28"]["A2"].value.startswith("V1 没有")
    book.close()
