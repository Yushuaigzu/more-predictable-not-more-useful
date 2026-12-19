from dialects_v2 import deployments as dep, worker as w, report


def test_platform_merge(tmp_path,monkeypatch):
    folder=tmp_path/"pilot-c"
    monkeypatch.setattr(dep,"OPS",tmp_path/"ops")
    (dep.OPS/"queue").mkdir(parents=True)
    w.save(folder/"lock.json",dict(protocol="abc"))
    area=dep.OPS/"mi2_pilot-c_abc_write_M1"
    w.save(area/"status.json",dict(attempt=2,state="done",agreement=.995))
    v=dep.config.models()["M1"]["revision"]
    (area/"attempt_1").mkdir()
    trial=area/"attempt_2"
    w.save(trial/"deployment.json",dict(command=["--dtype","bfloat16","--seed","13","--max-num-seqs","8"],
           revision=v,packages={},shared_gpu=False,hardware=[{"name":"test"}],started_at=4))
    w.save(trial/"checks/E0/model_M1.json",dict(execution_id="r",revision=v,resolve=True,smoke=True,
           determinism=.995,cache_replayed=84,cache_gpu_calls=0))
    w.save(folder/"check_write_M1.json",dict(matches=50))
    a=dep.collect(folder)
    assert a["stage"]=="write" and len(a["pending"])==5 and len(a["attempts"])==12
    assert a["attempts"]["write_M1"]["platform_pass"]
    assert a["attempts"]["write_M1"]["short_pairs"]==50
    assert len(a["attempts"]["write_M1"]["attempts"])==2


def test_second_stage_repeats_are_shown(tmp_path):
    w.save(tmp_path/"protocol.json",{"design":{"n":24}})
    w.save(tmp_path/"deployments.json",{"stage":"read","pending":[["something_M4","running"]],"checked_at":1})
    w.save(tmp_path/"check_read_M4.json",{"matches":49})
    rows,score,phase=report.pilot_state(tmp_path)
    assert phase=="阅读中" and score is None
    assert rows[9][2:5]==["运行中",0,1776] and rows[9][-1]=="49/50"


def test_world_counts_are_not_multiplied_when_summing_over_readers():
    summary=dict(n=24,read_count=105984,endpoint_count=42624,
                 requests={m:dict(total=17664,unique=14000) for m in report.MODELS})
    rows=report.counting_rows(summary)
    assert rows[-1][1:]==[24,105984,84000,21984,42624,3456]
    assert rows[1][1:]==[24,17664,14000,3664,7104,576]


def test_formal_quality_never_uses_pilot_power_or_pilot_threshold_values():
    score=dict(writer_check=dict(four_fraction=.75,accuracy=.40),controls=dict(none=.25,table=.3999),
               arms=dict(explicit=dict(acc=.59)),parse=dict(M1=dict(explicit=1)),
               power=None,gates={k:k!="table_range" for k in report.GATES if k!="power"})
    rows=report.quality_rows(score)
    assert len(rows)==6 and rows[1][1:]==["39.99%", "未通过"]
    score["power"]=dict(n=168,trials=[dict(n=168,power=.923)])
    score["gates"]["power"]=True
    assert report.quality_rows(score)[-1][1:]==["n=168，功效 92.30%", "通过"]


def test_secondary_verdict_uses_adjusted_probability_not_raw():
    outcome = dict(arms={"explicit": {"effect": dict(decision="equivalent", p=.71, tost=.014)}},
                   gates={"no_note": True}, secondary={
                       "E5": dict(estimate=.03, p=.02, holm=.08),
                       "E6": dict(estimate=-.04, p=.002, holm=.008),
                       "E7": dict(estimate=.0, p=None, holm=1.0),
                       "E8": dict(estimate=.04, p=.01, holm=.03)})
    rows = report.verdicts.judgments(outcome)
    assert [r[0] for r in rows] == ["±2 pp 内等效", "未支持", "支持，负向", "不确定，方差退化", "支持，正向"]
    outcome["gates"]["no_note"] = False
    assert all(r[0] == "质量受限" for r in report.verdicts.judgments(outcome))


def test_scorecard_model_ids_follow_frozen_config():
    import pytest
    cfg=report.tables.config
    protocol={"inputs":{"models.yaml":w.file_hash(cfg.CONFIGS/"models.yaml")},
              "models":list(report.MODELS)}
    name,rows,widths=report.tables.roster(protocol)
    assert len(rows)==7 and all(len(r)==len(widths) for r in rows)
    assert rows[1][1]=="Qwen3-8B" and rows[-1][1]=="Gemma-3-12B"
    protocol["inputs"]["models.yaml"]="wrong"
    with pytest.raises(ValueError,match="Wrong model roster"):
        report.tables.roster(protocol)


def test_cross_family_projection_is_bound_to_formal_sample_and_frozen_predictor(tmp_path):
    import pytest
    folder=tmp_path/"test-d"
    pred=tmp_path/"pairing/predictor.json"
    assert report.tables.pairing_transfer(tmp_path)==[]
    w.save(pred,dict(locked_at=3,cells=list(range(26))))
    gates={"parsed":True}
    w.save(folder/"score.json",dict(n=240,gates=gates))
    sha=w.file_hash(folder/"score.json")
    w.save(folder/"lock.json",dict(protocol="d",locked_at=4,n=240))
    w.save(folder/"evidence.json",dict(protocol="d",cohort="test-d",worlds=240,
                                       verified=True,sha256=dict(score=sha)))
    result=dict(estimate_pp=-.23,ci95_pp=[-.75,.01],fixed_ci95_pp=[-.65,-.04],
                domains=dict(shipping=-.36,meeting=-.10))
    record=dict(protocol="d",worlds=240,quality=gates,exploratory=True,pairs=26,
                score_sha256=sha,prediction_sha256=w.file_hash(pred),
                results=dict(explicit=result,b50=result))
    path=tmp_path/"pairing/transfer.json"
    w.save(path,record)
    name,rows,widths=report.tables.pairing_transfer(tmp_path)[0]
    assert len(rows)==3 and all(len(r)==len(widths) for r in rows)
    assert rows[1][1:]==[240,26,-.23,"[-0.75, +0.01]","[-0.65, -0.04]",-.36,-.10,"通过"]
    w.save(path,{**record,"worlds":24})
    with pytest.raises(ValueError,match="Wrong formal transfer sample"):
        report.tables.pairing_transfer(tmp_path)
    w.save(path,record)
    w.save(pred,dict(locked_at=5,cells=list(range(26))))
    with pytest.raises(ValueError,match="Wrong frozen transfer prediction"):
        report.tables.pairing_transfer(tmp_path)
