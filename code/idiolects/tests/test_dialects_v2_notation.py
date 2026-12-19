from copy import deepcopy
import numpy as np
import pytest

from dialects_v2 import notation as n, notation_run as run, worker as w, design as d
from idiolects import llm


def example():
    patterns=[list(t) for t in (n.COPY,("->","; ","chain"),("-","; ","layers"),(" ",", ","chain"))]
    rows=[]
    for i in range(8):
        items=[patterns[(i*j+j)%len(patterns)] for j in range(6)]
        if i==2:items[1]=None
        rows.append(dict(uid=str(i),domain=["meeting","shipping"][i%2],templates=items))
    return dict(rows=rows,templates=patterns,counts=[8,7,8,8,8,8])


def test_notation_extract_and_roundtrip():
    for case in d.worlds(n.SPLIT,8):
        assert n.extract(case,d.table(case["stages"][0]))==n.COPY
        assert n.extract(case," ".join(x for x,y in case["stages"][0][0])) is None
        assert n.extract(case,"made up -> ZZ999, more") is None
        for layout in ("layers","chain"):
            for gap in n.BREAKS:
                for link in n.LINKS:
                    t=(link,gap,layout)
                    note=n.render(case,t,"native")
                    assert n.extract(case,note)==t
                    assert len(n.render(case,t,"fixed").split())==24
                    assert n.extract(case,n.render(case,t,"layers"))==(link,gap,"layers")
        with pytest.raises(ValueError,match="Bad notation"):
            n.render(case,("→","; ","alien"),"fixed")


def test_weights_and_blind_shared_reading():
    p=example()
    ws=dict(n.weights(p))
    assert ws["fallback"][1,-1]==1/8 and ws["noncopy"] is None
    for key in ("shared","valid","fallback"):
        assert np.allclose(ws[key].sum(1),1)
    cases=d.worlds(n.SPLIT,8)
    jobs,man=n.layout(cases,p)
    assert man["unique"]<len(cases)*(2+len(p["templates"])*3)
    assert all(v["native"][0]==v["layers"][0]==v["table"] for v in man["references"].values())
    rows=[w.read_one(job,lambda p,b:"A") for group in jobs for job in group]
    readers={m:deepcopy(rows) for m in d.MODELS}
    out=n.analyze(cases,p,readers,jobs,man)
    assert out["n"]==8 and out["records"]==6*len(rows)
    assert out["controls"]["none"]["accuracy"]==.25
    assert out["profiles"]["valid"]["fixed"]["delta"]["estimate"]==pytest.approx(0,abs=1e-12)
    assert out["profiles"]["valid"]["native"]["accuracy"]["estimate"]==pytest.approx(.25)
    assert out["resampled"]["n"]==2000
    readers["M2"][0].update(raw="X",answer=None)
    with pytest.raises(ValueError,match="Invalid answer"):
        n.analyze(cases,p,readers,jobs,man)
    with pytest.raises(ValueError,match="Duplicate graph"):
        n.check_overlap(d.worlds())


def test_isolated_reader_and_fail_closed_scoring(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"OUT",tmp_path)
    monkeypatch.setattr(run.queue,"OPS",tmp_path/"ops")
    monkeypatch.setattr(n,"calibrate",example)
    monkeypatch.setattr(n,"N",8)
    (run.queue.OPS/"queue").mkdir(parents=True)
    w.save(tmp_path/"audit.json",dict(source_sha256=run.SERVER,status="verified"))
    models=deepcopy(run.config.models())
    for m in d.MODELS:models[m]["base_url"]="http://127.0.0.1:1"
    monkeypatch.setattr(run.config,"models",lambda:models)
    monkeypatch.setenv("IDIOLECTS_CACHE",str(tmp_path/"cache"))
    class Stub:
        def _client(self,*args):return None
    monkeypatch.setattr(llm,"LLM",Stub)
    monkeypatch.setattr(run.c,"single",lambda *a:"A")
    folder=tmp_path/n.SPLIT
    assert run.action("read")["worlds"]==8 and not folder.exists()
    state=run.action("read",True)
    with pytest.raises(ValueError,match="incomplete"):
        run.action("score")
    for spec in run.specs(state["protocol"]):
        monkeypatch.setenv("DIALECT_JOB",spec["name"])
        run.run(spec["model"],state["protocol"])
        if spec["model"]=="M2":run.run(spec["model"],state["protocol"])
        w.save(run.queue.OPS/spec["name"]/"status.json",dict(state="done",agreement=1.))
    assert run.action("score")==run.action("score")
    from dialects_v2 import tables, notation_verify
    check=notation_verify.verify_all(folder)
    assert check["verified"] and check["records"]==6*check["reconstructed"]
    result=tables.notation(tmp_path)
    assert len(result)==3
    assert all(len(row)==len(width) for title,values,width in result for row in values)
    obj=w.load(folder/"manifest.json")
    obj["unique"]-=1
    w.save(folder/"manifest.json",obj)
    with pytest.raises(ValueError,match="Changed manifest"):
        run.action("score")
