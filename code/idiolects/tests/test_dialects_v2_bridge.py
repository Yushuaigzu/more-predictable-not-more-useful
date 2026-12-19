from copy import deepcopy
from itertools import product
import pytest

from dialects_v2 import bridge as b, routing as r, worker as w, design as d
from idiolects import llm


def panel():
    cases=d.worlds(b.c.PILOT,8)
    writers={m:[dict(uid=x["uid"],style=dict(code=[j]*4),
               notes={k:dict(note="text") for k in d.COND}) for x in cases]
             for j,m in enumerate(d.MODELS)}
    return cases,writers


def answer(case,job):
    uid,arm,writer,prompt=job
    _,_,link,src=writer.split(".")
    if arm=="none":return "A"
    v=src
    for layer in case["stages"][r.stage(arm)][int(link[0]):int(link[1])]:
        v=dict(layer)[v]
    return "ABCD"[r.options(case,arm,int(link[1])).index(v)]


def test_correct_paths_and_wrong_intermediate():
    cases,writers=panel()
    case=cases[0]
    for fmt in ("diagnostic","two_one","one_one_one"):
        jobs=r.group(cases,writers,fmt,0,1)
        assert len(jobs)==r.per_case(fmt)
        rows=[w.read_one(job,lambda p,t:answer(case,job)) for job in jobs]
        rebuilt=r.reconstruct(case,rows,fmt)
        for (arm,_,hidden),map_ in rebuilt.items():
            if arm=="none":continue
            for meth,src in product(r.METHODS,r.inventory(case)[0]):
                if fmt not in ("diagnostic",meth):continue
                assert r.compose(map_,src,meth)==r.truth(case,arm,src,meth)
        with pytest.raises(ValueError,match="Repeated"):
            r.reconstruct(case,rows+[rows[-1]],fmt)
        with pytest.raises(ValueError,match="Partial"):
            r.reconstruct(case,rows[:-1],fmt)
    mapped=deepcopy(rebuilt["explicit","M1","-"])
    src=case["start"]
    wrong=next(v for v in mapped["12"] if v!=mapped["01"][src])
    mapped["01"][src]=wrong
    obs=r.diagnostics(case,"explicit",mapped,src,"one_one_one")
    assert obs["endpoint"]==obs["path"]==0
    mapped["23"][mapped["12"][wrong]]=d.trace(case["stages"][0],src)[-1]
    obs=r.diagnostics(case,"explicit",mapped,src,"one_one_one")
    assert obs["endpoint"]==obs["recovered"]==1 and obs["path"]==0


def test_frozen_choice_rule():
    def arm(n,t,e):
        return dict(all=dict(none=dict(endpoint=n),table=dict(endpoint=t),explicit=dict(endpoint=e)))
    valid=arm(.4,.95,.4)
    invalid=arm(.25,.99,.60)
    for x,y,choice in [(valid,valid,"two_one"),(invalid,valid,"one_one_one"),(invalid,invalid,None)]:
        assert b.select(dict(two_one=x,one_one_one=y))==choice
    assert b.select(dict(two_one=arm(.5,.6,.6),one_one_one=arm(.4,.7,.399))) is None


def test_diagnostic_pipeline(tmp_path,monkeypatch):
    cases,writers=panel()
    monkeypatch.setattr(w,"OUT",tmp_path)
    monkeypatch.setattr(b.queue,"OPS",tmp_path/"ops")
    (b.queue.OPS/"queue").mkdir(parents=True)
    monkeypatch.setattr(b,"source_data",lambda:(cases,writers,{"score":"test"}))
    w.save(tmp_path/"audit.json",dict(source_sha256=b.SERVER,status="verified"))
    ref={k:.25 for k in b.ARMS}
    w.save(tmp_path/b.c.PILOT/"score.json",dict(controls=ref,arms={k:{"acc":v} for k,v in ref.items()}))
    w.save(tmp_path/b.c.PILOT/"independent.json",dict(reader_accuracy={m:ref for m in d.MODELS}))
    models=deepcopy(b.panel_worker.config.models())
    for m in d.MODELS:models[m]["base_url"]="http://127.0.0.1:1"
    monkeypatch.setattr(b.panel_worker.config,"models",lambda:models)
    monkeypatch.setenv("IDIOLECTS_CACHE",str(tmp_path/"cache"))
    class Stub:
        def _client(self,*args):return None
    monkeypatch.setattr(llm,"LLM",Stub)
    lookup={job[3]:answer(case,job) for i,case in enumerate(cases)
            for job in r.group(cases,writers,"diagnostic",i,i+1)}
    monkeypatch.setattr(b.c,"single",lambda api,m,p,*args:lookup.get(p,"A"))
    state=b.action("read",True)
    with pytest.raises(ValueError,match="incomplete"):b.action("score")
    for spec in b.specs(state["protocol"]):
        monkeypatch.setenv("DIALECT_JOB",spec["name"])
        b.run(spec["model"],state["protocol"])
        w.save(b.queue.OPS/spec["name"]/"status.json",dict(state="done",agreement=1.))
    result=b.action("score")
    assert result["selected"] is None
    assert result["endpoint"]["two_one"]==dict(none=.25,table=1.,explicit=1.,implicit=1.)
    assert w.load(tmp_path/b.SPLIT/"score.json")["pooled"]["two_one"]["all"]["implicit"]["n"]==8*36
    from dialects_v2 import route_check
    assert route_check.bridge(tmp_path/b.SPLIT)["selected"] is None
