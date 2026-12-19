import pytest
from dialects_v2 import worker as w,phase_b as b,preflight


def test_rejected_preflight_is_not_used(tmp_path):
    w.save(tmp_path/"lock.json",dict(protocol="x"))
    record=dict(protocol="x",stage="write",model="M3",started_ns=5,prompts=b.repeat(),a=["A"]*50,
                b=["A"]*46+["A) 4"]*3+["B"],matches=46,revision="a",execution_id="b",workers=1)
    w.save(tmp_path/"checks/write_M3_5.json",record)
    out=preflight.summarize(tmp_path)
    assert out["rejected"]==1
    assert out["attempts"][0]["different_leading"]==1
    assert out["attempts"][0]["blocks"]==0
    w.save(tmp_path/"blocks/write_M3/0000.json",dict(started_ns=5))
    with pytest.raises(ValueError,match="rejected deployment"):
        preflight.summarize(tmp_path)
