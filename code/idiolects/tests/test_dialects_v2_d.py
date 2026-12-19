from copy import deepcopy
import pytest

from dialects_v2 import design as d,worker as w,cohort_d as co,phase_d as q,routing as r
from idiolects import llm


def test_d_requires_bridge_and_positive_release(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"OUT",tmp_path)
    monkeypatch.setattr(co.queue,"OPS",tmp_path/"ops")
    (co.queue.OPS/"queue").mkdir(parents=True)
    w.save(tmp_path/"audit.json",dict(source_sha256=co.SERVER,status="verified"))
    w.save(tmp_path/"notation/cases.json",[])
    origin=dict(selected="two_one",receipt=dict(protocol="test",score="fake"))
    w.save(tmp_path/"bridge/receipt.json",origin["receipt"])
    monkeypatch.setattr(co,"origin",lambda:origin)
    models=deepcopy(q.config.models())
    for m in d.MODELS:models[m]["base_url"]="http://127.0.0.1:1"
    monkeypatch.setattr(q.config,"models",lambda:models)
    monkeypatch.setenv("IDIOLECTS_CACHE",str(tmp_path/"cache"))
    class Stub:
        def _client(self,*args):return None
        def chat(self,*args,**kw):return "A"
    monkeypatch.setattr(llm,"LLM",Stub)
    monkeypatch.setattr(q.b,"constrained",lambda *args:"C")
    monkeypatch.setattr(q.c,"single",lambda *args:"A")
    deploy=dict(pending=[],attempts={str(i):dict(platform_pass=True,short_pairs=50) for i in range(12)})
    monkeypatch.setattr(co.deployments,"snapshot",lambda split:deploy)
    folder=tmp_path/q.PILOT
    assert len(co.step(q.PILOT,"write")["dry_run"])==6 and not folder.exists()
    for stage in ("write","read"):
        state=co.step(q.PILOT,stage,True)
        assert state["stage"]==stage and len(state["pending"])==6
        with pytest.raises(ValueError,match="incomplete"):co.step(q.PILOT,"score")
        for spec in q.specs(q.PILOT,stage,state["protocol"]):
            monkeypatch.setenv("DIALECT_JOB",spec["name"])
            q.run(*spec["cmd"][4:])
            if spec["model"]=="M3":q.run(*spec["cmd"][4:])
            w.save(co.queue.OPS/spec["name"]/"status.json",dict(state="done",agreement=.995))
    result=co.step(q.PILOT,"score")
    assert not result["proceed"] and not result["gates"]["power"]
    assert result==co.step(q.PILOT,"score")
    s=w.load(folder/"score.json")
    assert s["read_count"]==24*6*736 and s["endpoint_count"]==24*1776
    assert s["arms"]["explicit"]["effect"]["n"]==24
    assert all(rec["acc"]==.25 for rec in s["arms"].values())
    assert s["paths"]["implicit"]["n"]==24*36*4 and s["controls"]["table"]==.25
    assert s["requests"]["M6"]["unique"]<s["requests"]["M6"]["total"]
    from dialects_v2 import verify_d
    independent=verify_d.run(folder,extra=False)
    assert independent["verified"] and independent["endpoints"]==s["endpoint_count"]
    receipt=w.load(folder/"receipt.json")
    monkeypatch.setattr(co,"validate_evidence",lambda path:receipt)
    with pytest.raises(ValueError,match="must pass"):co.step(q.TEST,"write",True)
    assert not (tmp_path/q.TEST).exists()
    original=w.load(folder/"analysis_lock.json")
    w.save(folder/"analysis_lock.json",dict(original,sha256={}))
    with pytest.raises(ValueError,match="Analysis changed"):co.step(q.PILOT,"score")


def test_d_independent_samples_and_start_specific_omissions(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"OUT",tmp_path)
    w.save(tmp_path/"notation/cases.json",[])
    monkeypatch.setattr(co,"origin",lambda:dict(selected="one_one_one",receipt={}))
    pilot,_=co.roster(q.PILOT)
    assert len(pilot)==24 and r.per_case("one_one_one")==1104 and r.per_case("two_one")==736
    all_keys={co.graph(x) for x in pilot}
    for n in (160,320,640,800):
        roster=d.worlds(q.TEST,n)
        assert not {co.graph(x) for x in roster}&all_keys
    x=pilot[0]
    fake={m:dict(uid=x["uid"],style=dict(code=[0]*4),notes={k:dict(note="a") for k in d.COND}) for m in d.MODELS}
    notes=list(r.notes(x,fake))
    masked={h:text for k,m,text,h in notes if k=="implicit" and m=="M1"}
    assert len(notes)==92 and len(masked)==len(set(masked.values()))==4
    for start,text in masked.items():
        a,b,c,e=d.trace(x["stages"][0],start)
        assert f"{b} {d.LINKS[0]} {c}" not in text
        assert f"{a} {d.LINKS[0]} {b}" in text and f"{c} {d.LINKS[0]} {e}" in text
    w.save(tmp_path/"notation/cases.json",pilot)
    with pytest.raises(ValueError,match="Repeated graph"):co.roster(q.PILOT)


@pytest.mark.parametrize("mode",["two_one","one_one_one"])
def test_known_positive_d_effect_and_independent_reconstruction(tmp_path,mode):
    from dialects_v2 import score_d,verify_d
    cases=d.worlds(q.PILOT,8)
    w.save(tmp_path/"cases.json",cases)
    writers={}
    for j,mid in enumerate(d.MODELS):
        writers[mid]=[q.b.write_case(case,dict(code=[j]*4,tie=[False]*4,raw=["D"]*24),
                                      lambda p,t:mid+" handoff") for case in cases]
    jobs=r.group(cases,writers,mode,0,len(cases))
    idx={x["uid"]:x for x in cases}
    readers={}
    for m in d.MODELS:
        answers=[]
        for job in jobs:
            uid,arm,request,p=job
            author,h,link,src=request.split(".")
            letter="ABCD"[int(d.digest([p,m])[:8],16)%4]
            if author==m and arm=="explicit":
                x=idx[uid]
                dest=src
                a,b=map(int,link)
                for layer in x["stages"][0][a:b]:dest=dict(layer)[dest]
                letter="ABCD"[r.options(x,arm,b).index(dest)]
            answers.append(w.read_one(job,lambda p,t:letter))
        readers[m]=answers
        for stage,records in [("write",writers[m]),("read",answers)]:
            path=tmp_path/f"{stage}_{m}.json"
            w.save(path,dict(protocol="abc",model=m,stage=stage,rows=records))
            w.save(tmp_path/f"{stage}_{m}.done.json",dict(complete=True,protocol="abc",sha256=w.file_hash(path)))
    out=score_d.score(cases,writers,readers,mode,True)
    assert out["arms"]["explicit"]["effect"]["estimate"]>.6
    assert out["secondary"]["E5"]["estimate"]<-.5
    assert out["paths"]["explicit"]["recovered"]>0
    w.save(tmp_path/"score.json",dict(out,protocol="abc",analysis={}))
    w.save(tmp_path/"verified.json",dict(verified=True))
    w.save(tmp_path/"receipt.json",dict(protocol="abc",score=w.file_hash(tmp_path/"score.json"),
                                      verified=w.file_hash(tmp_path/"verified.json")))
    w.save(tmp_path/"lock.json",dict(n=len(cases),protocol="abc",bridge=dict(selected=mode)))
    w.save(tmp_path/"analysis_lock.json",dict(sha256={}))
    check=verify_d.run(tmp_path,extra=False)
    assert check["verified"] and check["primary"]["estimate"]==pytest.approx(out["arms"]["explicit"]["effect"]["estimate"])


def test_d_positive_gate_binds_power_and_source(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"OUT",tmp_path)
    monkeypatch.setattr(co.queue,"OPS",tmp_path/"ops")
    (co.queue.OPS/"queue").mkdir(parents=True)
    origin=dict(selected="two_one",receipt={"score":"held-out"})
    monkeypatch.setattr(co,"origin",lambda:origin)
    w.save(tmp_path/"audit.json",dict(source_sha256=co.SERVER,status="verified"))
    w.save(tmp_path/"notation/cases.json",[])
    versions=q.protocol(q.PILOT,d.worlds(q.PILOT),origin)
    pilot=dict(protocol=versions["protocol"],cohort=q.PILOT,method="two_one",analysis=co.sha(),n=24,proceed=True,
               gates={str(i):True for i in range(7)},power=dict(n=160,passed=True,trials=[dict(n=160,power=.90)]))
    w.save(tmp_path/q.PILOT/"score.json",pilot)
    monkeypatch.setattr(co,"validate_evidence",lambda folder:dict(protocol=pilot["protocol"],score="held-out"))
    folder,cases,proto=co.prepare(q.TEST,True)
    assert len(cases)==160 and w.load(folder/"lock.json")["n"]==160
    assert w.load(folder/"lock.json")["bridge"]==origin
    assert not list((co.queue.OPS/"queue").glob("*"))
    pilot["power"]["n"]=168
    w.save(tmp_path/q.PILOT/"score.json",pilot)
    with pytest.raises(ValueError,match="Power requirement"):co.prepare(q.TEST,False)
    pilot["power"]["trials"].append(dict(n=168,power=.91))
    w.save(tmp_path/q.PILOT/"score.json",pilot)
    with pytest.raises(ValueError,match="Invalid lock"):co.prepare(q.TEST,False)
