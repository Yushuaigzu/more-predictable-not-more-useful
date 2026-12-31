"""Recalculate exploratory estimates for the paper from frozen observations.

Usage: python -B additional.py RELEASE OUTPUT_DIR
The output files contain aggregates only. No model calls and no writes to RELEASE.
"""
import argparse
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
import intervals

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core"))
import analyze as a
import replay
import materials as mat

FAM = a.FAMILY
def draws(groups, seed=0):
    return a.resample(groups, np.random.default_rng(seed), draws=2000).astype(float)

def stat(est, draws):
    return [float(est), *np.percentile(draws, [2.5, 97.5]).tolist()]

def ci(x, group):
    # Review calculations (seed 0) are separate from primary results (seed 13).
    b = draws(group)
    return stat(x.mean(), b @ x / b.sum(1))

def read(p):
    return json.loads(p.read_bytes())

def lines(p):
    with (gzip.open(p, 'rb') if p.suffix == '.gz' else p.open('rb')) as f:
        for row in f:
            yield json.loads(row)

def handoffs(root, d, shuffle):
    out = {}
    t,g,y = d['tasks'],d['groups'],d['success']
    assert y.shape == (982,6,6) and len(np.unique(g))==661
    z = d['pred'][0]
    z = (z-z.mean((0,1))) / z.std((0,1),ddof=1)
    w,r = np.indices((6,6)).reshape(2,-1)
    design = np.column_stack([np.ones(36), w==r, (w!=r)&(FAM[w]==FAM[r]),
                              np.eye(6)[w,1:], np.eye(6)[r,1:]])
    coef = np.linalg.pinv(design) @ z.reshape(982,36).T
    np.testing.assert_allclose(coef[1],a.delta(z),atol=1e-12)
    out['family_sd'] = float(coef[2].mean())
    out['self_minus_family_sd'] = ci(coef[1]-coef[2],g)
    out['self_pp'] = 100*float(a.delta(y).mean())
    out['task_balanced_best'] = (np.mean([y[t==k].mean(0) for k in a.TASKS],0).argmax(0)+1).tolist()
    i = t!='longmemeval'
    out['no_memory_self_pp'] = ci(100*a.delta(y[i]),g[i])
    out['no_memory_best'] = (1+y[i].mean(0).argmax(0)).tolist()
    out['no_memory_gap_pp'] = float(100*(y[i,5,:]-y[i,4,:]).mean())
    data=root/'data'
    ms=list(lines(data/'inputs/musique/test.jsonl'))
    sid=np.array([row['meta']['source_split'] for row in ms])
    for split in ('dev','train'):
        j=sid==split
        out['msq_'+split]=dict(n=int(j.sum()),no_note_pct=100*float(d['controls'][0,t=='musique'][j].mean()),
            self_pp=ci(100*a.delta(y[t=='musique'][j]),g[t=='musique'][j]))
    out['msq_interaction_p']=float(read(data/'results/dialects_v2/E3.json')['sensitivity']['musique_source_split_sensitivity'][2]['p_two_sided'])
    i=d['matched']
    assert i.sum()==974 and len(np.unique(g[i]))==653 and (i&d['clean']).sum()==938
    out['shuffle_R']=shuffle
    # Whole-token contiguous match. Reference answers in the inputs are lists.
    def tokens(s):
        return re.findall(r'\w+',str(s).lower())
    gold={r['instance_id']:tokens(r['gold_answer']) for r in lines(data/'inputs/longmemeval/test.jsonl')
          if not r['meta']['abstention'] and 0<len(tokens(r['gold_answer']))<=4}
    ix={key:n for n,key in enumerate(gold)}
    x=np.full((len(ix),6,6),np.nan)
    judge=x.copy()
    for row in lines(data/'results/E4/runs.jsonl.gz'):
        key=row['instance_id']
        if row['task']!='longmemeval' or key not in ix: continue
        idx=ix[key],mat.MODELS.index(row['writer']),mat.MODELS.index(row['reader'])
        assert np.isnan(x[idx])
        x[idx]=float((' '+' '.join(gold[key])+' ') in (' '+' '.join(tokens(row['answer']))+' '))
        judge[idx]=row['success']
    assert len(ix)==193 and np.isfinite(x).all()
    out['string_match']=dict(n=len(ix),best=(1+x.mean(0).argmax(0)).tolist(),writer_pct=(x.mean((0,2))*100).tolist(),
          agreement_pct=float(100*(x==judge).mean()),self_pp=float(100*a.delta(x.mean(0))),
          judge_pp=float(100*a.delta(judge.mean(0))))
    out['truncated_notes']=sum(bool(r['truncated']) for r in lines(data/'results/E4/summaries.jsonl')
                             if not r['instance_id'].endswith('_abs'))
    return out

def graphs(root,d,metrics):
    ref=intervals.paths(root)[0]
    with np.load(ref,allow_pickle=False) as h:
        tie=h['tie'].any(2)
    result={'ties_n':int(tie.sum()),'clear_votes':metrics['graph']['clear_votes']}
    for name,entry in metrics['graph'].items():
        if name=='clear_votes':
            continue
        result[name]=dict(entry,residual_with_ci=entry['residual_pp'],residual_pp=entry['residual_pp'][0])
    with np.load(HERE/'core/outcomes.npz',allow_pickle=False) as z:
        cases=mat.worlds('test-d',240)
        notes=read(HERE/'core/synthetic_notes.json')['test']
        paths=np.full((2,240,6,6,4),np.nan)
        for i,case in enumerate(cases):
            authors,_=replay.generate(case,z['ballots_test'][i],notes[i])
            for j,(arm,writer,_,_) in enumerate(mat.notes(case,authors)):
                if arm not in ('explicit','b50'):continue
                x=replay.route(case,arm,z['answers_test'][i,j])
                paths[int(arm=='b50'),i,mat.MODELS.index(writer)]=x[...,0]&x[...,1]
        assert np.isfinite(paths).all()
        for name,obs in zip(('controlled_path','b50_path'),paths):
            path_pp=100*a.delta(obs.mean(-1))
            resampled=draws(np.arange(240),0)@path_pp/240
            result[name]=dict(estimate_pp=float(path_pp.mean()),
                ci95_pp=np.percentile(resampled,[2.5,97.5]).tolist(),
                ci90_pp=np.percentile(resampled,[5,95]).tolist())
        result['order_hits']={k:int(z['order_'+k].sum()) for k in mat.MODES}
    return result

def main():
    if not __debug__: raise RuntimeError('Assertions must be enabled')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('release',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    with np.load(args.release/'code/analysis/derived.npz',allow_pickle=False) as d:
        data=dict(d)
    metrics=intervals.compute(args.release)
    r=handoffs(args.release,data,metrics['shuffle_R'])
    r['graph']=graphs(args.release,data,metrics)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'additional.json').write_text(json.dumps(r,indent=2)+'\n')
    (args.output/'intervals.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
