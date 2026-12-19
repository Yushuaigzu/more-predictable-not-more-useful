import numpy as np
import pytest
from dialects_v2 import design as d, diagnostics as q


def test_mask_preserves_symbolic_choices():
    assert q.masked("P78->C99, p21 1234")=="#->#, # 0"
    x,y,g=[],[],[]
    for domain in ("a","b"):
        for i,m in enumerate(d.MODELS):
            x.append(["aaa","bbb","ccc","ddd","eee","fff"][i]*8)
            y.append(m)
            g.append(domain)
    report=q.attribution(x*5,y*5,g*5)
    assert report["accuracy"]==report["macro_f1"]==1 and report["n"]==60
    assert set(report["held_out"])=={"a","b"}


def test_identical_input_sensitivity_and_declarations():
    cases=[dict(uid="a",answer="A"),dict(uid="b",answer="A")]
    cubes={k:np.zeros((2,6,6),int) for k in q.verify.ARMS}
    readers={m:[] for m in d.MODELS}
    for j,m in enumerate(d.MODELS):
        for i,c in enumerate(cases):
            for h,w in enumerate(d.MODELS):
                for k in ("explicit","own_label","other_label"):
                    good=k=="explicit" and h==0 and j==0
                    letter="A" if good else "B"
                    readers[m].append(dict(uid=c["uid"],condition=k,writer=w,raw=letter,
                                           answer=letter,prompt_sha256=(k,h if k!="explicit" else 0)))
                    cubes[k][i,h,j]=good
    rs=q.duplicates(cases,readers,cubes)
    assert rs["by_reader"]["M1"]["explicit_answer_disagreement"]==1
    assert rs["mean_over_identical_prompts"]["explicit"]["estimate"]==pytest.approx(0,abs=1e-12)
    flips=q.declarations(cases,readers)
    assert flips["own_label__explicit"]["changed"]==2
    assert flips["other_label__explicit"]["n"]==72
    readers["M1"][0]["answer"]=None
    assert q.declarations(cases,readers)["own_label__explicit"]["invalid"]==1
    cases[0]["answer"]="C"
    with pytest.raises(ValueError,match="inconsistent answer"):
        q.duplicates(cases,readers,cubes)


def test_writing_counts_menu_hits_without_imputing(monkeypatch):
    def fake(x,y,g):
        return dict(n=len(x))
    monkeypatch.setattr(q,"attribution",fake)
    cases=[dict(domain="a"),dict(domain="b")]
    arms=["b"+str(b) for b in d.BUDGETS]
    writers={m:[dict(style=dict(code=[0,0,0,1]),notes={k:dict(note="a -> b",truncated=False)
             for k in arms}) for _ in cases] for m in d.MODELS}
    cubes={k:np.zeros((2,6,6),int) for k in arms}
    writers["M3"][1]["notes"]["b30"].update(note="A is MAPPED\n to B",truncated=True)
    writers["M5"][0]["notes"]["b30"].update(note="A is paired with B")
    out=q.writing(cases,writers,cubes)
    assert out["b30"]["menu_hits"]==2 and out["b30"]["selected_if_menu"]==.5
    assert out["b30"]["full_unclipped"]["n"]==1
    assert out["b50"]["selected_if_menu"] is None
    assert out["unclipped_contrast"]["n"]==2
