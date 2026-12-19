from copy import deepcopy
import pytest
from dialects_v2 import design as d
from dialects_v2 import worker as w
from dialects_v2.queue import specs


def test_balanced_and_disjoint():
    a, b = d.worlds(), d.worlds("test", 160)
    assert d.audit(a) == d.audit(d.worlds())
    assert d.audit(b)["balanced"]["B"] == 40
    assert not {d.digest(x["stages"][0]) for x in a} & {d.digest(x["stages"][0]) for x in b}
    a[0]["stages"][1][2][0][1] = "invalid"
    with pytest.raises(ValueError):
        d.audit(a)


def test_material_equivalence_and_blinding():
    c = d.worlds()[0]
    clone = deepcopy(c)
    clone["answer"] = "unused"
    clone["start"] = "PRIVATE"
    assert d.style_prompt(c) == d.style_prompt(clone)
    assert d.note_prompt(c, 1, 5) == d.note_prompt(clone, 1, 5)
    assert d.style_code(c,"1. A\n2. D\n3. B\n4. E") == d.style_code(c,"ADBE")
    assert d.style_code(c,"A B") is None
    assert d.parse("c.") == "C" and d.parse("B or C") is None
    code = [0, 1, 2, 3]
    assert len(d.render(c, code, True).split()) == 55
    assert len(d.render(c, code).split()) == 60
    assert d.render(c, code) == d.render(clone, code)


def test_end_to_end_mock_and_parsing():
    cases = d.worlds()[:2]
    def fake(prompt, n):
        if "FOUR consecutive" in prompt:
            return "ACFD"
        return "text " * 60
    rows = [w.write_case(c, fake) for c in cases]
    w.check_writer(cases, rows)
    assert rows[0]["notes"]["b5"]["truncated"]
    assert len(rows[0]["notes"]) == 10
    jobs = list(w.read_jobs(cases, {m: rows for m in d.MODELS}))
    assert len(jobs) == 2 * (6*12+2)
    answers = [w.read_one(j, lambda *_: "A.") for j in jobs]
    w.verify_rows(answers, jobs)
    answers[0]["answer"] = "D"
    with pytest.raises(ValueError):
        w.verify_rows(answers, jobs)
    with pytest.raises(ValueError):
        w.check_writer(cases, rows[::-1])


def test_lock_and_specs(tmp_path):
    path = tmp_path/"frozen.json"
    w.save(path, {"a":1}, True)
    w.save(path, {"a":1}, True)
    with pytest.raises(ValueError):
        w.save(path, {"a":2}, True)
    jobs = [s for stage in ["write","read"] for s in specs(stage,"pilot","1234567890")]
    assert len(set(s["env"]["IDIOLECTS_CACHE"] for s in jobs)) == 12
    assert all(s["min_gpu_mem_mb"] == 40000 and not s.get("skip_e0_check") for s in jobs)
