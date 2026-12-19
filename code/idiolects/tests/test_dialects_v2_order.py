from copy import deepcopy
import pytest

from dialects_v2 import order as o, order_run as run, worker as w, design as d
from idiolects import llm


def test_edges_ordered_exactly():
    for case in d.worlds(o.SPLIT,8):
        for link in o.LINKS:
            x=o.displays(case,link)
            a,b,c=[x[k] for k in o.MODES[:3]]
            assert len(a)==len(b)==len(c)
            assert sorted(a.split(";"))==sorted(b.split(";"))==sorted(c.split(";"))
            assert len(x["compact"].split(";"))==5
            copy=deepcopy(case)
            copy["start"]=next(s for s,v in copy["stages"][0][0] if s!=case["start"])
            assert o.displays(copy,link)==x
    with pytest.raises(ValueError,match="Overlap"):
        o.overlap(d.worlds())


def test_order_reader_and_aggregation(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"OUT",tmp_path)
    monkeypatch.setattr(run.queue,"OPS",tmp_path/"ops")
    monkeypatch.setattr(o,"policy",lambda:dict(individual=[0,1,2,3,4,5],common=0,
                       connectors=list(o.LINKS),training_accuracy=o.np.eye(6).tolist()))
    monkeypatch.setattr(o,"overlap",lambda x:{"n":len(x)})
    monkeypatch.setattr(o,"N",8)
    (run.queue.OPS/"queue").mkdir(parents=True)
    w.save(tmp_path/"audit.json",dict(source_sha256=run.SERVER,status="verified"))
    models=deepcopy(run.panel_worker.config.models())
    for m in d.MODELS:models[m]["base_url"]="http://127.0.0.1:1"
    monkeypatch.setattr(run.panel_worker.config,"models",lambda:models)
    monkeypatch.setenv("IDIOLECTS_CACHE",str(tmp_path/"cache"))
    class Stub:
        def _client(self,*args):return None
    monkeypatch.setattr(llm,"LLM",Stub)
    monkeypatch.setattr(run.c,"single",lambda *args:"A")
    rec=run.action("read",True)
    with pytest.raises(ValueError,match="incomplete"):
        run.action("score")
    for spec in run.specs(rec["protocol"]):
        monkeypatch.setenv("DIALECT_JOB",spec["name"])
        run.run(spec["model"],rec["protocol"])
        w.save(run.queue.OPS/spec["name"]/"status.json",dict(state="done",agreement=.995))
    result=run.action("score")
    assert all(t["estimate"]==0 for t in result["contrasts"].values())
    assert result["adaptation"]["estimate"]==0
    assert result["read_count"]==8*26*6
    from dialects_v2 import order_verify as check
    rows=o.group(d.worlds(o.SPLIT,8),0,8)
    simulated={d.digest(p):(p.split("Notes:\n")[1].split("\nWhich ")[0],len(p.split()),"A")
               for uid,k,j,p in rows}
    monkeypatch.setattr(check,"records",lambda name:simulated)
    test=check.verify()
    assert test["token_matched"]==8*6*6 and test["token_gap_max"]==0
