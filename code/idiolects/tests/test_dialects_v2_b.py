from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from dialects_v2 import phase_b as b, design as d, worker as w, queue, score, advance


def test_ballot_position_and_record():
    c=d.worlds(b.PILOT)[0]
    rows=list(b.menus(c))
    assert len(rows)==24 and all(c["start"] not in p for _,_,p in rows)
    for j in range(4):
        group=np.array([order for k,order,_ in rows if k==j])
        assert (np.sort(group,axis=0)==np.arange(6)[:,None]).all()
    picks=[d.LETTERS[order.index(j)] for j,order,_ in rows]
    style=b.tally(c,picks)
    assert style["code"]==list(range(4)) and not any(style["tie"])
    constant=b.tally(c,["F"]*24)
    assert all(constant["tie"]) and constant["code"]==[v[0] for v in c["menu"]]
    with pytest.raises(ValueError):
        b.tally(c,["F"]*23)
    note=b.write_case(c,style,lambda *_:"abc "*55)
    b.check_writer([c],[note])
    corrupted=deepcopy(note)
    corrupted["notes"]["b5"]["note"]="changed"
    with pytest.raises(ValueError):
        b.check_writer([c],[corrupted])
    note["style"]["raw"][0]="?"
    with pytest.raises(ValueError):
        b.check_writer([c],[note])


def test_cohort_disjointness():
    gs=[]
    for split,n in (("pilot",24),(b.PILOT,24),(b.TEST,160)):
        cases=d.worlds(split,n)
        v=b.protocol(split,cases)
        assert v["design"]["n"]==n
        gs.extend(d.digest(c["stages"][0]) for c in cases)
    assert len(set(gs))==len(gs)
    with pytest.raises(ValueError):
        queue.init("pilot",True)


def test_mocked_workflow_halts_before_test(tmp_path,monkeypatch):
    from idiolects import llm
    for mod in (w,queue,advance):
        monkeypatch.setattr(mod,"OUT",tmp_path)
    monkeypatch.setattr(queue,"OPS",tmp_path/"ops")
    (tmp_path/"ops/queue").mkdir(parents=True)
    w.save(tmp_path/"audit.json",dict(source_sha256=queue.SERVER,status="verified",pilot=d.audit(d.worlds())))
    models=deepcopy(b.config.models())
    for r in models.values():
        r["base_url"]="http://127.0.0.1:1"
    monkeypatch.setattr(b.config,"models",lambda:models)
    monkeypatch.setenv("IDIOLECTS_CACHE",str(tmp_path/"cache"))
    class Stub:
        def _client(self,*args): return None
        def chat(self,mid,messages,**opts):
            return "P61 to C77" if opts["max_tokens"]==256 else "B"
    monkeypatch.setattr(llm,"LLM",Stub)
    monkeypatch.setattr(b,"constrained",lambda *args:"A")
    for stage in ("write","read"):
        assert not advance.step(True)
        for spec in queue.specs(stage,b.PILOT,w.load(tmp_path/b.PILOT/"protocol.json")["protocol"]):
            b.run(*spec["cmd"][4:])
            w.save(tmp_path/"ops"/spec["name"]/"status.json",dict(state="done",agreement=1.))
    assert advance.step(True)
    assert not (tmp_path/b.TEST).exists()
    result=w.load(tmp_path/b.PILOT/"score.json")
    assert result["read_count"]==10656 and result["proceed"] is False
    assert not result["gates"]["diversity"] and result["writer_check"]["ballots"]["M6"]["tie_rate"]==1.
    assert score.score(tmp_path/b.PILOT)==result


def test_constant_position_cannot_produce_model_identification():
    from dialects_v2.materials import summarize
    cases=d.worlds(b.PILOT)
    writers={m:[{"style":b.tally(c,["B"]*24)} for c in cases] for m in d.MODELS}
    result=summarize(cases,writers)
    assert result["planned"]["four_fraction"]==0
    assert result["by_model"]["M1"]["ties"]==96
    assert result["by_model"]["M1"]["majority"]==0
    for item in result["additional_exploratory"].values():
        assert item["correct"]==24 and item["n"]==144
