"""Recompute A4 rates and interval endpoints from anonymous aggregates.

The release provides a histogram of each bootstrap statistic, without draw
indices or links between statistics. No row-level annotations are required.
"""
from fractions import Fraction as F
from pathlib import Path
from statistics import NormalDist
import json,math
import numpy as np

def same(x,y):
    if x is None or y is None:
        assert x is y,(x,y)
    else:
        assert math.isclose(float(x),float(y),abs_tol=1e-9,rel_tol=0),(x,y)

def check(root):
    data=root/'results/human_check'
    ref=json.loads((data/'summary.json').read_text())
    totals=json.loads((data/'group_totals.json').read_text())
    with np.load(data/'bootstrap_histograms.npz',allow_pickle=False) as arrays:
        distributions=dict(arrays)
    assert len(distributions)==106
    used=set()
    def ci(key,record,lo,hi,valid):
        values=distributions[key+'_values']
        counts=distributions[key+'_counts']
        assert key not in used and (counts>0).all() and np.isfinite(values).all()
        assert values.shape==counts.shape and (np.diff(values)>0).all()
        assert counts.dtype.kind in 'iu' and int(counts.sum())==record[valid]<=100000
        observed=np.quantile(np.repeat(values,counts),[.025,.975],method='linear')
        same(observed[0],record[lo])
        same(observed[1],record[hi])
        used.add(key)
    initial=ref['initial_agreement']
    a,b,c,d=[initial[k] for k in ('both_correct','only_first_correct','only_second_correct','both_incorrect')]
    n=a+b+c+d
    assert n==290 and a+d==initial['agree'] and b+c==initial['disagree']==ref['adjudication']['items']==22
    chance=((a+b)*(a+c)+(d+c)*(d+b))/n**2
    same(chance,initial['chance'])
    same((a+d)/n,initial['observed'])
    same(((a+d)/n-chance)/(1-chance),initial['kappa'])
    ci('kappa',initial,'lo','hi','valid')
    ci('kappa_question',initial,'question_lo','question_hi','question_valid')
    cells=totals['strata']
    assert len(cells)==18 and sum(r['n'] for r in cells)==300 and sum(r['N'] for r in cells)==10152
    assert {(w['writer'],w['stratum']) for w in cells}=={('M'+str(i),s) for i in range(1,7) for s in ['disagree','both_correct','both_wrong']}
    for cell,old in zip(cells,ref['strata'],strict=True):
        for k in ('writer','stratum','N','n'):assert cell[k]==old[k]
        assert cell['positive']==old['human_positive_rows']
        same(F(cell['positive']*cell['N'],cell['n']),old['human_positive_weight'])
        for j in ['judge1','judge2']:
            assert sum(cell[j].values())==cell['n']
            assert cell[j]['tp']+cell[j]['fn']==cell['positive']
    metrics={(row['writer'],row['judge']):row for row in ref['judge_metrics']}
    success={}
    for estim in ref['writer_success']:
        w=estim['writer']
        g=[r for r in cells if r['writer']==w or w=='overall']
        weights=[F(r['N'],r['n']) for r in g]
        p=sum(r['positive']*weight for r,weight in zip(g,weights))
        total=sum(r['N'] for r in g)
        neg=total-p
        success[w]=float(100*p/total)
        same(p,estim['positive_weight'])
        same(neg,estim['negative_weight'])
        same(success[w],estim['success_pct'])
        ci(w+'_success',estim,'success_lo_pct','success_hi_pct','valid')
        for j in ('judge1','judge2'):
            t=metrics[w,j]
            counts={}
            for key in ('tp','tn','fp','fn'):
                counts[key]=sum(r[j][key]*weight for r,weight in zip(g,weights))
                same(counts[key],t[key+'_weight'])
                same(sum(r[j][key] for r in g),t[key+'_rows'])
            assert counts['tp']+counts['fn']==p and counts['fp']+counts['tn']==neg
            for key,num,den in [('agreement',counts['tp']+counts['tn'],total),('sensitivity',counts['tp'],p),('specificity',counts['tn'],neg)]:
                value=float(100*num/den) if den else None
                same(value,t[key+'_pct'])
                ci(f'{w}_{j}_{key}',t,key+'_lo_pct',key+'_hi_pct',key+'_valid')
            if neg:
                ess=float(neg*neg)/totals['negative_weight_squares'][w]
                same(ess,t['negative_effective_n'])
                v=float(counts['tn']/neg)
                z=NormalDist().inv_cdf(.975)
                den=1+z*z/ess
                center=(v+z*z/(2*ess))/den
                half=z*math.sqrt(v*(1-v)/ess+z*z/(4*ess*ess))/den
                same(100*(center-half),t['specificity_wilson_lo_pct'])
                same(100*(center+half),t['specificity_wilson_hi_pct'])
    contrast=ref['contrast']
    delta=success['M6']-success['M5']
    same(delta,contrast['estimate_pp'])
    ci('M6_minus_M5',contrast,'lo_pp','hi_pp','valid')
    ci('M6_minus_M5_fixed',contrast,'fixed_N_lo_pp','fixed_N_hi_pp','valid')
    assert len(used)==53
    print(f"A4 matched 18 strata and 53 bootstrap histograms. M6 minus M5 {delta:+.2f} pp [{contrast['lo_pp']:+.2f}, {contrast['hi_pp']:+.2f}].")

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable Python assertions.')
    check(Path(__file__).resolve().parents[1])
