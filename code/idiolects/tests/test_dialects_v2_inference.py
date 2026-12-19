import numpy as np
from dialects_v2 import design as d, worker as w, stats
from dialects_v2.score import aggregate
from idiolects.metrics import delta_self


def test_weights_cluster_and_ranks():
    base = np.random.default_rng(19).uniform(size=(6,6))
    assert abs(stats.delta(base)-delta_self(base, list(d.MODELS))) < 1e-8
    assert stats.ranks(np.eye(6))["last"] == 1
    assert stats.ranks(np.ones((6,6)))["tied"] == 720
    assert stats.cluster_ci([1,2,3],["a","a","b"])["clusters"]==2
    assert stats.adjusted({"a":.02,"b":.01,"c":.4,"d":None})=={"b":.04,"a":.06,"c":.8,"d":1}
    assert not stats.planning(np.zeros(24))["passed"]
    assert not stats.planning(np.arange(24))["passed"]
    assert stats.planning(np.arange(24)/500.)["n"]==160


def test_full_synthetic_scoring_cannot_promote_collapse(tmp_path):
    cases=d.worlds()
    writers={m:[w.write_case(c,lambda p,k: "ABCD" if k==20 else "P99 holds C11") for c in cases]
             for m in d.MODELS}
    jobs=list(w.read_jobs(cases,writers))
    readers={m:[w.read_one(j,lambda p,k:"B") for j in jobs] for m in d.MODELS}
    report=aggregate(cases,writers,readers)
    assert report["read_count"]==10656 and report["controls"]["none"]==.25
    assert not report["proceed"] and not report["gates"]["diversity"]
    assert report["secondary"]["E5"]["holm"]==1.
    w.save(tmp_path/"score.json", report, exclusive=True)
    assert w.load(tmp_path/"score.json")==report
    w.save(tmp_path/"score.json", report, exclusive=True)


def test_serial_retry_and_new_cache():
    from dialects_v2.queue import specs
    for stage in ("write","read"):
        trial = list(specs(stage, "pilot", "1234567890"))
        m3 = trial[2]
        assert m3["model"]=="M3" and m3["max_num_seqs"]==1
        assert m3["env"]["IDIOLECTS_CACHE"].endswith("_serial.sqlite")
        assert trial[3]["max_num_seqs"]==4


def test_analysis_freeze_precedes_any_read(tmp_path,monkeypatch):
    import pytest
    from dialects_v2 import queue
    queue.lock_analysis(tmp_path,"abc")
    queue.lock_analysis(tmp_path,"abc")
    monkeypatch.setattr(queue,"analysis_version",lambda:{"stats.py":"changed"})
    with pytest.raises(ValueError,match="Scoring code changed"):
        queue.lock_analysis(tmp_path,"abc")
    (tmp_path/"analysis_lock.json").unlink()
    w.save(tmp_path/"read_M3.progress.json",{"n":100})
    with pytest.raises(ValueError,match="precede reading"):
        queue.lock_analysis(tmp_path,"abc")


def test_status_view_counts_both_stages(tmp_path):
    from dialects_v2.report import pilot_state
    w.save(tmp_path/"protocol.json",{"design":{"n":24}})
    w.save(tmp_path/"queue_status.json",{"stage":"write","pending":[["abc_M3","waiting"]],
           "attempts":{"write_M3":{"attempt":2,"agreement":1.0}}})
    w.save(tmp_path/"check_M3.json",{"matches":48})
    rows,result,phase=pilot_state(tmp_path)
    assert phase=="生成中" and result is None and len(rows)==12
    assert rows[2][2:]==["等待可用设备",0,24,2,"100.0%","48/50"]
    assert rows[8][4]==1776 and rows[8][-1]=="—"
