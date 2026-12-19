"""Validate the delivered notes, judge labels and original outcomes before analysis."""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
OUT=Path(__file__).resolve().parent
SUP=OUT.parent
ROOT=SUP.parent
sys.path.insert(0,str(SUP/'idiolects'))
from manuscript import analyze as a
from dialects_v2 import stats as graph_stats, design
RAW=ROOT/'data'/'scores'
DATA=ROOT/'data'
HIST=DATA/'results'
G=HIST/'dialects_v2/test-d'
CHECK=DATA/'baseline/project/final_prep_2026-12-14/review_recompute'
MS=design.MODELS
ARMS=a.TARGETS
TASKS=a.TASKS
assert __debug__ and np.allclose(a.H,graph_stats.weights(),atol=1e-14,rtol=0)
def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    p=Path(p)
    if not p.exists() and Path(str(p)+'.gz').exists():
        import gzip
        with gzip.open(str(p)+'.gz','rb') as f:
            for line in f: yield json.loads(line)
    else:
        with p.open('rb',buffering=4194304) as f:
            for line in f: yield json.loads(line)
def read(p):
    p=Path(p)
    if not p.exists() and Path(str(p)+'.gz').exists():
        import gzip
        with gzip.open(str(p)+'.gz','rb') as f: return json.loads(f.read())
    return json.loads(p.read_bytes())
def standard(x):
    sd=x.std((0,1),ddof=1)
    assert np.isfinite(x).all() and (sd>0).all()
    return (x-x.mean((0,1)))/sd
def boot(groups,strata=None):
    return a.resample(groups,np.random.default_rng(a.SEED),strata).astype(float)
def verify():
    assert digest(ROOT/'docs'/'PLAN_v1_frozen.md')=='3c422811931ef4edbf7579579842b11872a46014952ed93602b2797b5881f1d0'
    for line in (RAW/'SHA256SUMS').read_text().splitlines():
        h,file=line.split()
        q=RAW/file
        if not q.exists() and Path(str(q)+'.gz').exists():
            import gzip
            with gzip.open(str(q)+'.gz','rb') as f: got=hashlib.file_digest(f,'sha256').hexdigest()
        else:
            got=digest(q)
        assert got==h,file
    assert (RAW/'missing.jsonl').stat().st_size==0
    for t,h in zip(TASKS,('c60c77171eeda1b0e24c59d2d6d1e985a240f16c62b36a5eeb07bbeaeb0514a1','b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7','36c814a1b52191e3d1aee29768f76d6b393f97132a2f7efccfcabb87d13f6088')):
        assert digest(DATA/'inputs'/t/'test.jsonl')==h
def lp(r):
    x=r['logprobs']
    assert len(x)==len(r['token_ids'])>0
    return sum(x)/len(x),sum(x)
def graphs():
    cases=read(G/'cases.json')
    ix={c['uid']:i for i,c in enumerate(cases)}
    dom=np.array([c['domain'] for c in cases])
    assert len(ix)==240 and Counter(dom)=={'shipping':120,'meeting':120}
    notes={}
    for w in MS:
        entries=read(G/f'write_{w}.json')['rows']
        for c,r in zip(cases,entries,strict=True):
            assert c['uid']==r['uid']
            for arm in ARMS:
                text=design.render(c,r['style']['code']) if arm=='explicit' else r['notes'][arm]['note']
                notes[c['uid'],w,arm]=sha(text)
    assert len(notes)==8640
    x=np.full((6,2,240,6,6,2),np.nan)
    for j,m in enumerate(MS):
        for r in rows(RAW/f'A1_scores_{m}.jsonl'):
            u,w,k=r['uid'],r['writer'],r['arm']
            assert r['reader']==m and r['note_sha256']==notes[u,w,k]
            key=(ARMS.index(k),('N','R').index(r['context']),ix[u],MS.index(w),j)
            assert np.isnan(x[key][0])
            x[key]=lp(r)
    assert np.isfinite(x).all()
    score=read(G/'score.json')
    with np.load(CHECK/'test-d.npz',allow_pickle=False) as ref:
        y=np.array([ref[k].mean(-1) for k in ARMS])
        for i,k in enumerate(ARMS):
            np.testing.assert_allclose(y[i].mean(0),score['arms'][k]['matrix'],atol=1e-12)
        assert np.array_equal(ref['domain'],dom) or np.array_equal(ref['domain'],(dom=='shipping'))
    return dict(graph=x,acc=y,domain=dom)
def handoff():
    items={}
    for t in TASKS:
        for r in rows(DATA/'inputs'/t/'test.jsonl'):
            i=r['instance_id']
            if t=='longmemeval' and r['meta']['abstention']: continue
            assert (t,i) not in items
            items[t,i]=r['meta']
    assert Counter(t for t,i in items)==dict(zip(TASKS,(300,400,282)))
    idx={k:i for i,k in enumerate(items)}
    ts=np.array([t for t,i in items])
    lm=ts=='longmemeval'
    qtype=np.array([v['question_type'] for (t,i),v in items.items() if t=='longmemeval'])
    matched=np.array([t!='longmemeval' or len(v['memory_chunks'])==1 for (t,i),v in items.items()])
    assert matched.sum()==974
    groups=np.array([t+'/'+(i.rsplit('-c',1)[0] if t=='alfworld' else i.rsplit('_',1)[-1] if t=='musique' else i) for t,i in items])
    assert [len(np.unique(groups[ts==t])) for t in TASKS]==[150,229,282]
    n=len(items)
    y=np.full((2,n,6,6),np.nan)
    controls=np.full((2,2,n,6),np.nan)
    x=np.full((4,n,6,6),np.nan)
    def getkey(r): return r['task'],r['instance_id']
    def pos(r): return idx[getkey(r)],MS.index(r['writer']),MS.index(r['reader'])
    for r in rows(HIST/'E12/xsur.jsonl'):
        if getkey(r) not in idx:
            assert r['task']=='longmemeval' and r['instance_id'].endswith('_abs')
            continue
        k=pos(r)
        assert np.isnan(x[0][k])
        x[0][k]=-r['xsur']
    lab={}
    for r in rows(RAW/'A3_labels.jsonl'):
        k=tuple(r[s] for s in ('source','instance_id','writer','reader','condition','answer_sha256'))
        assert k not in lab and r['label'] in (0,1)
        lab[k]=r['label']
    assert len(lab)==13536
    assert len({(k[1],k[-1]) for k in lab})==10688
    assert len({(k[1],k[-1]) for k in lab if k[0]=='E4'})==7999
    for src in ('E4','E3'):
        for r in rows(HIST/src/'runs.jsonl'):
            if getkey(r) not in idx:
                assert r['task']=='longmemeval' and r['instance_id'].endswith('_abs')
                continue
            i=idx[getkey(r)]
            assert r['sample']==0 and r['success'] in (0,1)
            if src=='E4':
                assert r['budget']=='medium' and r['condition']=='default'
                cell=y[(slice(None),*pos(r))]
            else:
                assert r['writer'] is None
                cell=controls[:,('none','full').index(r['condition']),i,MS.index(r['reader'])]
            assert np.isnan(cell).all()
            cell[0]=r['success']
            if lm[i]:
                k=(src,r['instance_id'],r['writer'],r['reader'],r['condition'],sha(r['answer']))
                cell[1]=lab.pop(k)
    assert not lab and np.isfinite(y[0]).all() and np.isfinite(y[1,lm]).all()
    assert np.isfinite(controls[0]).all() and np.isfinite(controls[1,:,lm]).all()
    notes={}
    clean=np.ones(n,bool)
    for r in rows(HIST/'E4/summaries.jsonl'):
        if getkey(r) not in idx:
            assert r['task']=='longmemeval' and r['instance_id'].endswith('_abs')
            continue
        assert r['budget']=='medium' and r['sample']==0
        i,w=idx[getkey(r)],r['writer']
        assert (i,w) not in notes
        notes[i,w]=sha(r['text'])
        if not r['first_try_ok'] or r['truncated']: clean[i]=False
    assert len(notes)==5892
    with np.load(CHECK/'history_matrices.npz',allow_pickle=False) as ref:
        order=np.array([idx[k] for k in zip(ref['tasks'],ref['ids'])])
        for k,v in [('x',-x[0]),('gs',groups),('y',y[0]),('none',controls[0,0]),('full',controls[0,1])]:
            np.testing.assert_array_equal(ref[k],v[order])
    for j,m in enumerate(MS):
        for r in rows(RAW/f'A2_scores_{m}.jsonl'):
            k=pos(r)
            c=('N','R','H1','H2').index(r['context'])
            assert c and k[2]==j and r['note_sha256']==notes[k[0],r['writer']]
            assert np.isnan(x[c][k])
            x[c][k]=lp(r)[0]
    assert np.isfinite(x[:2]).all() and np.isfinite(x[2:,matched]).all() and np.isnan(x[2:,~matched]).all()
    # Keep J2 on LME only. Pooling later reuses the actual ALFWorld / MuSiQue outcomes.
    return dict(pred=x[:2],history=x[2:,matched],success=y[0],glm=y[1,lm],controls=controls[0],
                glmctrl=controls[1][:,lm],qtype=qtype,tasks=ts,groups=np.unique(groups,return_inverse=True)[1],
                matched=matched,clean=clean)

if __name__=='__main__':
    verify()
    print('Frozen hashes verified.')
    d=graphs()
    d.update(handoff())
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind=='f')
    np.savez_compressed(OUT/'derived.npz',**d)
    print('Verified 103,680 A1 scores, 105,480 A2 scores and 13,536 A3 labels.')
