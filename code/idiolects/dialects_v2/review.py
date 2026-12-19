"""Post-hoc reuse and limitations. Never change the historical tables."""
import json
import numpy as np
from .audit import TASKS, RESULT, require, cases, primary, rows
from .legacy import csv_rows, groups, matrix, records
from .stats import delta, cluster_ci
from .design import MODELS as M


def subset(z,t):
    return [(t,x["instance_id"]) for x in cases(z,t,"test")[:150] if primary(t,x["instance_id"])]


def extension(z,base):
    from scripts.run_e19_protocol import arm_lock
    from scripts.run_msq_reserve_intervention import count_searches, guess_copy_flags
    guesses = {r["instance_id"]:r["guess_text"] for r in rows(z,"E18_msq_intervention/controlled_pairs.jsonl")}
    require(len(guesses)==106 and not set(guesses) & {k[1] for k in base},"E18 overlap")
    data = {}
    for row in rows(z,"E18_msq_intervention/runs.jsonl"):
        i = row["instance_id"]
        k = (i,row["condition"],row["reader"])
        require(k not in data, "Duplicate E18 result")
        flags = guess_copy_flags(row["answer"],guesses[i])
        data[k] = [float(row["success"]),float(count_searches(row["transcript"])==0),flags["whole_token"]]
    require(len(data)==4452,"E18 incomplete")
    arms = {c:np.array([[data[i,c,r] for r in M] for i in sorted(guesses)]) for c in
            ("ctrl_stem_only","ctrl_conjecture","ctrl_open")}
    results = {}
    for c,a in arms.items():
        diffs=(a-arms["ctrl_stem_only"]).mean(1)
        results[c] = dict(means=a.mean((0,1)).tolist(),
                          vs_stem={k:cluster_ci(diffs[:,j],sorted(guesses))
                                   for j,k in enumerate(("em","zero_search","copy"))})
    lock=json.loads(z.read(RESULT+"E19_dev_v3/summary.json"))["winner_lock"]
    trial=records(z,"E19_test/runs.jsonl",lambda r:r["condition"]==lock["arm"])
    devs={(t,case["instance_id"]) for t in TASKS for case in cases(z,t,"dev")}
    require(set(trial)<=set(base) and len(trial)==16200 and not {k[:2] for k in trial}&devs,"E19 cohort")
    bounds={}
    for t in TASKS:
        meta=json.loads(z.read(RESULT+f"E19_test/e19_protocol_{t}.json"))
        require(arm_lock(lock["arm"],meta)==lock["task_hashes"][t],"E19 protocol")
        ks=subset(z,t)
        diff=matrix(trial,ks)-matrix(base,ks)
        gain=diff[:,~np.eye(6,dtype=bool)].mean(1)
        bounds[t]=dict(legacy_item_ci=cluster_ci(gain,[i for _,i in ks]),clustered=cluster_ci(gain,groups(ks)))
    return dict(reserve_n=len(guesses), runs=len(data), independent_ids=True, E18=results,
                E19_arm=lock["arm"],E19=bounds,
                E10_paraphrase_gate=csv_rows(z,"diagnostics/e9_e10_paraphrase_gate.csv"))


def limitations(z,base):
    r2=records(z,"E16_R2/runs.jsonl")
    ref={}
    for t in TASKS:
        orig=[k for k in {key[:2] for key in base} if k[0]==t and primary(*k)]
        sub=subset(z,t)
        other=sorted(k for k in {key[:2] for key in r2} if k[0]==t and primary(*k))
        require(len(sub)==len(other),"R2 length")
        ref[t]={label:dict(n=len(kk),self_pp=100*float(delta(matrix(source,kk)).mean()))
                for label,kk,source in [("T09_full",sorted(orig),base),("T27_R1_subset",sub,base),("R2",other,r2)]}
    def get(name):
        return json.loads(z.read(RESULT+name))
    sensitivity=get("E8/msq_taxonomy_sensitivity.json")
    x1=get("E0/model_X1_det.json")
    med=csv_rows(z,"E12/mediation_input.csv")
    cases_prim=[x for x in med if primary(x["task"],x["instance_id"])]
    corr=float(np.corrcoef([float(x["self"]) for x in cases_prim],[float(x["dist"]) for x in cases_prim])[0,1])
    return dict(reference=ref, x1=dict(n=x1["n_pairs"],identical=x1["identical"],gate=x1["passed"]),
                e8=dict(n=sensitivity["n_paired"],agreement_pct=sensitivity["agreement_pct"],
                        same_prompt=sensitivity["hold_prompt_fixed"]),
                collinearity=dict(r=corr,vif=1/(1-corr*corr)),human="deferred D1",framing_v1="no archived T28 cells")
