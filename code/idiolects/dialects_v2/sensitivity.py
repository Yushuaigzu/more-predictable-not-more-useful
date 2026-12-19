"""Post-score diagnostics for the two original transfer targets. No new model calls."""
from pathlib import Path
import re

import numpy as np

from . import design as d, notation, pairing, transfer, verify_d, verify_results as vr, worker as w
from .audit import require

TARGETS = ("explicit", "b50")
ID = re.compile(r"[A-Z]\d{2}")


def layout(edges, text):
    """Only accept unambiguous ID sequences that reproduce the entire directed graph."""
    text = text.strip().upper()
    matches = list(ID.finditer(text))
    step = {16:4, 24:2}.get(len(matches))
    if not step or matches[0].start() or matches[-1].end() != len(text):
        return None
    links = {sep.strip() for sep in notation.LINKS}
    found = []
    for j,(left,right) in enumerate(zip(matches, matches[1:]), 1):
        gap = text[left.end():right.start()]
        if not gap:
            return None
        if j % step:
            if gap.strip() not in links:
                return None
            found.append((left.group(), right.group()))
        elif gap.strip() not in ("", ";", ","):
            return None
    if sorted(found) != sorted((u,v) for layer in edges for u,v in layer):
        return None
    return "chains" if step == 4 else "pairs"


def coverage(cases, writers, score):
    out, masks = {}, {}
    for budget in d.BUDGETS:
        key = "b"+str(budget)
        hits = np.zeros((len(cases), 6), dtype=int)
        types = np.zeros_like(hits)
        for i,case in enumerate(cases):
            edges = case["stages"][0]
            nodes = {v for layer in edges for pair in layer for v in pair}
            require(len(nodes)==16, "Wrong ID count")
            for j,m in enumerate(d.MODELS):
                row = writers[m][i]
                require(row["uid"]==case["uid"], "Wrong note order")
                text = row["notes"][key]["note"]
                hits[i,j] = len(nodes.intersection(ID.findall(text.upper())))
                types[i,j] = (None, "pairs", "chains").index(layout(edges, text))
        require(np.all((types==0)|(hits==16)), "A parsed edge was missing its endpoint")
        require(abs(hits.mean()/16-score["budgets"][key]["node_recall"])<1e-12, "Different node counts")
        def counts(h,t):
            return dict(n=h.size, all_ids=int((h==16).sum()), pairs=int((t==1).sum()),
                        chains=int((t==2).sum()), exact_edges=int((t!=0).sum()))
        out[key] = dict(all_notes=counts(hits, types),
                        authors={m:counts(hits[:,j],types[:,j]) for j,m in enumerate(d.MODELS)},
                        all_ids_worlds=int((hits==16).all(1).sum()), exact_worlds=int((types!=0).all(1).sum()))
        if key == "b50":
            masks = {"all_ids":(hits==16).all(1), "exact_edges":(types!=0).all(1)}
    return out, masks


def summary(values):
    result = vr.interval(values)
    return dict(n=result["n"], estimate_pp=100*result["estimate"] if result["n"] else None,
                ci95_pp=[100*x for x in result["ci95"]] if result["ci95"] else None)


def subset(values, mask, labels):
    return dict(n=int(mask.sum()), domains={k:int((mask & (labels==k)).sum()) for k in sorted(set(labels))},
                **{k:summary(v[mask]) for k,v in values.items()})


def partial_slopes(cubes, weights, excluded=None):
    a,b,_ = transfer.panel()
    use = np.ones(len(a),bool) if excluded is None else ((a!=excluded)&(b!=excluded))
    x = np.column_stack([np.eye(6)[a], np.eye(6)[b]])[use]
    y = np.column_stack([cubes[k][:,a,b].mean(0) for k in TARGETS])[use]
    covariate = np.asarray(weights)[use]
    residual = covariate - x @ np.linalg.lstsq(x,covariate,rcond=None)[0]
    require(residual @ residual > 1e-10, "Cannot identify remaining pair slope")
    slopes = 100*(residual @ y)/(residual @ residual)
    direct = np.linalg.lstsq(np.column_stack((x,covariate)),y,rcond=None)[0][-1]
    require(np.allclose(slopes, 100*direct, atol=1e-10, rtol=0), "Remaining slopes disagree")
    return dict(pairs=int(sum(use)), **{k:float(v) for k,v in zip(TARGETS, slopes)})


def omissions(cubes, weights, score, reference):
    result = {}
    for j,m in enumerate(d.MODELS):
        ids = [k for k in d.MODELS if k!=m]
        own = {}
        for key in TARGETS:
            smaller = np.delete(np.delete(cubes[key],j,axis=1), j,axis=2)
            own[key] = float(100*vr.fit(smaller,ids).mean())
        require(abs(own["explicit"]-100*score["leave_out"][m]["delta"])<1e-9, "Changed E4 deletion")
        result[m] = dict(own_pp=own, slopes_pp=partial_slopes(cubes,weights,j))
    full = partial_slopes(cubes,weights)
    require(all(abs(full[k]-reference[k]["estimate_pp"])<1e-9 for k in TARGETS), "Wrong full panel")
    return result


def difference(cubes, labels, rng, weights, reference):
    """Reconstruct both published bootstrap intervals before taking paired differences."""
    a,b,_ = transfer.panel()
    reps = len(weights)-1
    data = np.stack([cubes[k][:,a,b] for k in TARGETS],axis=1)
    y = np.zeros((reps,2,len(a)))
    domains = sorted(set(labels))
    require(len(domains)==2, "Wrong domains")
    points = {}
    for name in domains:
        rows = data[labels==name]
        n = len(rows)
        require(n*2==len(labels), "Unequal domains")
        draw = rng.multinomial(n,np.full(n,1/n),size=reps)
        y += (draw @ rows.reshape(n,-1)).reshape(reps,2,-1)/(2*n)
        slopes = 100*(rows.mean(0) @ weights[0])/len(a)
        require(all(abs(slopes[j]-reference[k]["domains"][name])<1e-9
                    for j,k in enumerate(TARGETS)), "Wrong domain slopes")
        points[name] = float(slopes[1]-slopes[0])
    double = 100*np.einsum("bij,bj->bi",y,weights[1:])/len(a)
    fixed = 100*(y @ weights[0])/len(a)
    def bounds(draws):
        return np.percentile(draws,[2.5,97.5],axis=0)
    for key,values in (("ci95_pp",double),("fixed_ci95_pp",fixed)):
        expected = np.array([reference[k][key] for k in TARGETS])
        require(np.allclose(bounds(values).T,expected,atol=1e-9,rtol=0), "Changed resampling")
    return dict(estimate_pp=float(np.mean(list(points.values()))), domains_pp=points,
                ci95_pp=bounds(double[:,1]-double[:,0]).tolist(),
                fixed_ci95_pp=bounds(fixed[:,1]-fixed[:,0]).tolist())


def run():
    root = w.OUT/"test-d"
    fixed = w.load(pairing.OUT/"predictor.json")
    transfer_record = w.load(pairing.OUT/"transfer.json")
    lock, proof = pairing.eligibility(root,fixed)
    require(transfer_record["score_sha256"]==proof["sha256"]["score"]
            and transfer_record["prediction_sha256"]==w.file_hash(pairing.OUT/"predictor.json")
            and transfer_record["protocol"]==proof["protocol"], "Wrong prediction or score")
    cases,score = w.load(root/"cases.json"),w.load(root/"score.json")
    labels = np.array([item["domain"] for item in cases])
    writers = {m:w.verified(root,"write",m,lock["protocol"]) for m in d.MODELS}
    coding,masks = coverage(cases,writers,score)
    cubes,_,_ = verify_d.reconstruction(root,cases,score)
    effects = {}
    for key in TARGETS:
        require(np.allclose(cubes[key].mean(0),score["arms"][key]["matrix"],rtol=0,atol=1e-12),
                "Different outcome matrix")
        effects[key] = vr.fit(cubes[key])
        vr.compare(vr.interval(effects[key]),score["arms"][key]["effect"],key)
    effects["difference"] = effects["b50"]-effects["explicit"]
    masks.update(all=np.ones(len(cases),bool), **{k:labels==k for k in sorted(set(labels))})
    samples = {k:subset(effects,mask,labels) for k,mask in masks.items()}
    rng = np.random.default_rng(pairing.SEED)
    weights, history = pairing.training(rng)
    require(np.allclose(weights[0],fixed["weights"],atol=1e-10,rtol=0)
            and history["cells"]==fixed["cells"] and history["inputs"]==fixed["inputs"],
            "Prediction changed")
    ref = transfer_record["results"]
    out = dict(posthoc=True, cohort="test-d", worlds=len(cases), protocol=proof["protocol"],
               score_sha256=proof["sha256"]["score"], transfer_sha256=w.file_hash(pairing.OUT/"transfer.json"),
               plan_sha256=w.file_hash(d.PLAN.with_name("SENSITIVITY.md")), code_sha256=w.file_hash(Path(__file__)),
               coverage=coding, subsets=samples, leave_out=omissions(cubes,weights[0],score,ref),
               slope_difference=difference(cubes,labels,rng,weights,ref))
    w.save(w.OUT/"sensitivity.json",out,exclusive=True)
    return out


if __name__ == "__main__":
    result = run()
    print("Post-hoc diagnostics", result["worlds"], "worlds")
    for k,v in result["subsets"].items():
        print(k, v["domains"], v["difference"])
    print("Cross-family slope change",result["slope_difference"])
