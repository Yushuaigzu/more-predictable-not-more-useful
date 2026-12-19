import numpy as np
import pytest

from dialects_v2 import sensitivity as s


def test_facts_require_all_directed_edges_not_just_the_ids():
    edges = s.d.worlds()[0]["stages"][0]
    routes = [s.d.trace(edges,x) for x,y in edges[0]]
    notes = "; ".join(" -> ".join(path) for path in reversed(routes))
    pairs = "\n".join(f"{x}:{y}" for layer in edges for x,y in layer)
    assert s.layout(edges,notes.lower()) == "chains"
    assert s.layout(edges,pairs) == "pairs"
    assert s.layout(edges,notes+" extra") is None
    assert s.layout(edges,notes.replace(" -> "," <- ")) is None
    first,second = routes[0][2],routes[1][2]
    swapped = notes.replace(first,"TEMP").replace(second,first).replace("TEMP",second)
    assert set(s.ID.findall(swapped))==set(s.ID.findall(notes))
    assert s.layout(edges,swapped) is None
    assert s.layout(edges,notes.split(";")[0]) is None


def test_no_complete_graph_implies_no_estimate():
    a=np.array([.12,.06])
    empty=s.subset({"explicit":a},np.array([False,False]),np.array(["a","b"]))
    assert empty["n"]==0 and empty["explicit"]["estimate_pp"] is None
    assert s.summary(a[:1])==dict(n=1,estimate_pp=12.,ci95_pp=None)


def test_deleting_a_model_keeps_original_training_scale():
    a,b,o=s.transfer.panel()
    x=o@np.random.default_rng(123).normal(size=len(a))
    x=x/x.std()
    cubes={}
    for k,slope in zip(s.TARGETS,[.007,-.005]):
        mat = np.full((4,6,6),np.nan)
        mat[:,a,b] = .45+.03*a-.04*b+slope*x
        cubes[k]=mat
    for drop in [None,0,1,2,3,4,5]:
        row = s.partial_slopes(cubes,x,drop)
        assert row["explicit"]==pytest.approx(.7) and row["b50"]==pytest.approx(-.5)
        assert row["pairs"]==(26 if drop is None else (18 if drop<4 else 16))


def test_same_graph_draws_are_used_for_both_prediction_targets():
    a,b,p=s.transfer.panel()
    rng=np.random.default_rng(83)
    x = rng.normal(size=(51,len(a)))@p
    x /= x.std(1,keepdims=True)
    data = rng.uniform(.2,.8,size=(24,6,6))
    cubes={"explicit":data,"b50":data+.02}
    labels=np.array(["shipping","meeting"]*12)
    ref=s.pairing.fit(cubes,labels,x,np.random.default_rng(73))
    change=s.difference(cubes,labels,np.random.default_rng(73),x,ref)
    assert abs(change["estimate_pp"])<1e-10
    assert np.allclose(change["ci95_pp"],0,atol=1e-10)
    with pytest.raises(ValueError,match="Changed resampling"):
        s.difference(cubes,labels,np.random.default_rng(93),x,ref)


def test_workbook_does_not_mix_different_transfer_runs(tmp_path):
    from dialects_v2 import tables
    assert tables.posthoc(tmp_path)==[]
    s.w.save(tmp_path/"test-d/score.json",{})
    s.w.save(tmp_path/"pairing/transfer.json",{})
    s.w.save(tmp_path/"sensitivity.json",dict(posthoc=True,cohort="test-d",
             score_sha256=s.w.file_hash(tmp_path/"test-d/score.json"),transfer_sha256="xy"))
    with pytest.raises(ValueError, match="Detached post-hoc analysis"):
        tables.posthoc(tmp_path)
