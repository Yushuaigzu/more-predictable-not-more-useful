from copy import deepcopy
from types import SimpleNamespace
import pytest
from dialects_v2 import design as d, worker as w, phase_b as b, phase_c as c, cohort as co
from idiolects import llm


def test_output_channel():
    class Store:
        def __init__(self):
            self.data={}
        def get(self,k): return self.data.get(k)
        def put(self,k,v): self.data[k]=v
    class API:
        def __init__(self):
            self.cache=Store()
            self.requests=[]
        def _key(self,m,p): return d.digest([m,p])
        def _client(self,m):
            def call(**kw):
                self.requests.append(kw)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="D"))],
                                       model_dump=lambda:{})
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)))
        def _served_name(self,m):return m
        def _retry(self,f):return f()
    api=API()
    for m in d.MODELS:
        for j in (1,2,1):
            assert c.single(api,m,"question",j)=="D"
        request=api.requests[-1]
        assert request["max_tokens"]==1 and request["temperature"]==0
        assert request["extra_body"]["allowed_token_ids"]==b.TOKENS[m][:4]
    assert len(api.requests)==12


def test_complete_c_flow(tmp_path,monkeypatch):
    monkeypatch.setattr(w,"OUT",tmp_path)
    monkeypatch.setattr(co.queue,"OPS",tmp_path/"ops")
    (co.queue.OPS/"queue").mkdir(parents=True)
    w.save(tmp_path/"audit.json",dict(source_sha256=co.SERVER,status="verified"))
    models=deepcopy(c.config.models())
    for m in d.MODELS:models[m]["base_url"]="http://127.0.0.1:1"
    monkeypatch.setattr(c.config,"models",lambda:models)
    monkeypatch.setenv("IDIOLECTS_CACHE",str(tmp_path/"cache"))
    class Stub:
        def _client(self,*args): return None
        def chat(self,*args,**kwargs):return "A"
    monkeypatch.setattr(llm,"LLM",Stub)
    monkeypatch.setattr(b,"constrained",lambda *a:"D")
    monkeypatch.setattr(c,"single",lambda *a:"B")
    folder=tmp_path/c.PILOT
    assert len(co.step(c.PILOT,"write")["dry_run"])==6 and not folder.exists()
    for stage in ("write","read"):
        state=co.step(c.PILOT,stage,True)
        assert state["stage"]==stage and len(state["pending"])==6
        with pytest.raises(ValueError):
            co.step(c.PILOT,"score")
        if stage=="write":
            with pytest.raises(ValueError):
                co.step(c.PILOT,"read",True)
        for spec in co.specs(c.PILOT,stage,state["protocol"]):
            assert spec["cmd"][3]=="dialects_v2.phase_c"
            c.run(*spec["cmd"][4:])
            if spec["model"]=="M1":
                c.run(*spec["cmd"][4:])
            w.save(co.queue.OPS/spec["name"]/"status.json",dict(state="done",agreement=.995))
    result=co.step(c.PILOT,"score")
    assert not result["proceed"] and not result["gates"]["power"]
    assert co.step(c.PILOT,"score")==result
    s=w.load(folder/"score.json")
    assert s["read_count"]==10656 and s["controls"]["none"]==.25
    assert all(n==50 for values in s["repeats"].values() for n in values.values())
    from dialects_v2 import verify_results, report, tables
    assert tables.controls(folder,s,report.LABELS)==[]
    check=verify_results.run(folder)
    panels=tables.controls(folder,s,report.LABELS)
    assert len(panels)==4
    assert all(len(row)==len(width) for title,values,width in panels for row in values)
    assert len(panels[1][1])==5
    w.save(folder/"independent.json",dict(check,score_sha256="wrong"))
    with pytest.raises(ValueError,match="audit"):
        tables.controls(folder,s,report.LABELS)
    with pytest.raises(ValueError,match="must pass"):
        co.step(c.TEST,"write",True)
    assert not (tmp_path/c.TEST).exists()
    rec=w.load(folder/"blocks/read_M4/0000.json")
    rec["rows"][0]["answer"]="C"
    w.save(folder/"blocks/read_M4/0000.json",rec)
    with pytest.raises(ValueError,match="checkpoint hashes"):
        co.step(c.PILOT,"score")


def test_graph_key_and_repeats():
    cases,_=co.roster(c.PILOT)
    x=deepcopy(cases[0])
    x["stages"][0][0].reverse()
    assert co.graph(x)==co.graph(cases[0])
    check=dict(model="M1",stage="read",protocol="abc",prompts=b.repeat(),a=["A"]*50,
               b=["A"]*48+["B"]*2,matches=48)
    with pytest.raises(ValueError,match="below 98%"):
        c.check_repeats(check,"M1","read","abc")
    check.update(b=["A"]*49+["B"],matches=49)
    c.check_repeats(check,"M1","read","abc")
