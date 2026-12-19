import json
import sqlite3
import numpy as np
import pytest

from dialects_v2 import design, stats, verify_results as other, cache_audit as ca, phase_c as c


def test_independent_estimates_and_power():
    a=np.random.default_rng(57).random((24,6,6))
    values=other.fit(a)
    np.testing.assert_allclose(values,stats.delta(a),atol=1e-12)
    other.compare(other.interval(values),stats.describe(values),"independent estimates")
    other.check_power(values,stats.planning(values))
    other.check_power(values*.1,stats.planning(values*.1))
    other.check_power(values*10,stats.planning(values*10))
    missing=stats.planning(values*.1)
    missing['n']+=8
    with pytest.raises(ValueError):
        other.check_power(values*.1,missing)


def test_recompute_gold_from_edges_and_parse():
    c0=design.worlds()[0]
    assert other.gold(c0)==[c0["answer"]]*5
    c0["options"][2].reverse()
    with pytest.raises(ValueError):
        other.gold(c0)
    for text in ["A."," b。","C","D) 31","To find out","a#","?",""]:
        assert other.parse(text)==design.parse(text)


def test_cache_channel_verification(tmp_path):
    cache=tmp_path/"test.sqlite"
    obj=dict(request=dict(kind="v2c_read_one",messages=[dict(content="P")],temperature=0,max_tokens=1,
                          extra=dict(allowed_token_ids=c.TOKENS["M5"])),
             letter="A",response=dict(model=ca.config.models()["M5"]["hf_id"],choices=[dict(finish_reason="length")],
                                      usage=dict(prompt_tokens=128,completion_tokens=1)))
    with sqlite3.connect(cache) as db:
        db.execute("create table cache (v text)")
        db.execute("insert into cache values (?)",(json.dumps(obj),))
    values=ca.requests(cache,"M5")
    bucket=ca.Counter()
    ca.record(bucket,design.digest("P"),"A",values,set())
    assert bucket["max_requested"]==129 and bucket["different_cached_text"]==0
    with sqlite3.connect(cache) as db:
        obj["request"]["extra"]["allowed_token_ids"]=[1]
        db.execute("update cache set v=?",(json.dumps(obj),))
    with pytest.raises(ValueError,match="encoding"):
        ca.requests(cache,"M5")
