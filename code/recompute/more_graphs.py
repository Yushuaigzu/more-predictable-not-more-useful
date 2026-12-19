"""R35、R43–48 的分子分母与跨版本证据。在原答卷与分块之外逐键核对恢复快照及 48 库独立结果。"""
from auditlib import *
from dialects_v2 import audit,refit
from manuscript import analyze
def recheck():
    def compare_document(z,arch):
        total=matched=0
        entries={}
        for tag,rec in arch['cells'].items():
            historic,_=refit.cells(z.read(audit.RESULT+'cells/'+tag+'.csv'),archived=True)
            count=bad=0
            for elt in rec['output']:
                key=(elt['row'],elt['col'])
                bad+=int(historic[key]!=elt['value'])
                count+=1
            entries[tag]=count
            matched+=count-bad
            total+=count
        return dict(total=total,matched=matched,entries=entries)
    original=read(V/'E1.json')['variants']
    local=read(CALC/'E1.json')['variants']
    cv={};diffs=0;total=0
    for v,g in original.items():
        cv[v]={}
        for t,a in g.items():
            frozen=np.asarray(a['confusion'])
            new=np.asarray(local[v][t]['confusion'])
            assert frozen.sum()==new.sum()==a['n']
            n=abs(int(new.trace()-frozen.trace()))
            cv[v][t]=dict(n=int(new.sum()),frozen_hits=int(frozen.trace()),refit_hits=int(new.trace()),delta=n)
            diffs+=int(n!=0)
            total+=1
    with zipfile.ZipFile(SV) as z:
        report=dict(server=compare_document(z,read(REFIT)),local=compare_document(z,read(CALC/'混合/refit.json')))
    report.update(conditions=total,differences=diffs,cv=cv)
    print('两轮复算',report['server'],report['local'],total,diffs,flush=True)
    return report
def swapcheck():
    atol=float(re.search(r'atol=(1e-12), rtol=0',(LIB/'manuscript/analyze.py').read_text())[1])
    n=0;err=0;series={}
    with zipfile.ZipFile(P/'Supplement.zip') as z, np.load(io.BytesIO(z.read('outcomes.npz')),allow_pickle=False) as npz:
        for t in [*TASKS,*analyze.TARGETS]:
            sample=npz[t+'_test'] if t in TASKS else npz['graph_'+t+'_test'].mean(axis=3)
            a,b,change=analyze.swaps(sample)
            delta=analyze.delta(sample)
            e=float(np.max(np.abs(change@analyze.WEIGHT-delta)))
            series[t]=dict(n=len(sample),max_abs=e)
            n+=len(sample);err=max(err,e)
    assert err<=atol
    print('逐矩阵核对',n,err,flush=True)
    return dict(n=n,tolerance=atol,max_abs=err,series=series)
def checks():
    out={}
    for split in ['pilot','pilot_b','pilot-c','notation','bridge','order','pilot-d','test-d']:
        q=V/split
        if (q/'preflights.json').exists():
            raw=read(q/'preflights.json')['attempts']
        else:raw=[dict(source='check_'+m+'.json') for m in M]
        entries=[]
        for a in raw:
            p=(q/'checks' if 'sha256' in a else q)/a['source']
            if 'sha256' in a:assert sha(p)==a['sha256']
            rec=read(p)
            matches=sum(x==y for x,y in zip(rec['a'],rec['b'],strict=True))
            assert matches==rec['matches']
            n=len(rec['a'])
            good=matches>=49
            assert a.get('accepted',good)==good
            label=rec['stage']+'_'+rec['model']
            blocks=a.get('blocks')
            if not good:
                blocks=sum(int(read(f)['started_ns']==rec['started_ns']) for f in (q/'blocks'/label).glob('*.json'))
                assert blocks==0
            entries.append(dict(model=rec['model'],label=label,n=n,matches=matches,accepted=good,blocks=blocks))
        accepted=[d for d in entries if d['accepted']]
        assert len({d['n'] for d in entries})==1
        out[split]=dict(attempts=entries,per_trial=entries[0]['n'],accepted=len(accepted),correct=sum(d['matches'] for d in accepted),
                       n=sum(d['n'] for d in accepted))
        print(split,len(accepted),out[split]['correct'],out[split]['n'],flush=True)
    return out
def recover(check):
    old=read(V/'test-d/recovery.json')
    independent=read(CALC/'九项/复核证据.json')['recovery']
    assert independent['verified']['attempts']==old['attempts']
    assert independent['summary']['disagreements']==0
    stub=read(CALC/'graphs/test-d/details.json')['recovery']['attempts']
    results=[]
    for k,rec in enumerate(old['attempts']):
        m=rec['model']
        a=read(V/'test-d/deployments.json')['attempts']['read_'+m]
        p=next(x for x in a['attempts'] if x['number']==a['attempt'])
        seq=[x for x in check['test-d']['attempts'] if x['label']=='read_'+m and x['accepted']]
        assert p['platform']['determinism']==a['agreement']
        assert len(seq)==2
        row=stub[k]
        assert row['model']==m and row['complete_prompts']==rec['complete_prompts']
        # 由快照独立核对过的总键数减整块唯一提示数，须与回执和恢复程序两边相同。
        snap=independent['comparisons'][k]
        partial=snap['unique_checked']-row['complete_prompts']
        assert snap['prefix_rows']==row['completed_rows'] and snap['conflicts']==row['block_disagreements']==0
        assert partial==rec['partial_prompts'] and snap['unique_checked']==rec['preserved_prompts']
        results.append(dict(**row,final_platform=p['platform']['determinism'],short_checks=[r['matches'] for r in seq],
                            partial_input=partial,preserved_prompts=snap['unique_checked']))
    return dict(attempts=results,preserved=sum(t['preserved_prompts'] for t in results),partial=sum(t['partial_input'] for t in results),
                min_short=min(min(t['short_checks']) for t in results))
def cache():
    caps=re.findall(r'call\(prompt, (\d+)\)',(LIB/'dialects_v2/worker.py').read_text())
    cap=max(map(int,caps))
    results={}
    for split in ['pilot_b','pilot-c','pilot-d','test-d']:
        frozen=read(V/split/'cache_audit.json')
        rows=ts(CALC/'上游'/f'缓存逐库_{split}.tsv')
        measured=read(CALC/'caches.json')
        assert len(measured)==48 and len(rows)==12
        audit={st:{r['模型']:measured[r['服务器相对路径']] for r in rows if r['阶段']==st}
               for st in ('read','write')}
        assert all(audit[stage]==frozen[stage] and set(audit[stage])==set(M) for stage in audit)
        readers=audit['read']
        d=read(CALC/f'graphs/{split}/diagnostics.json')['duplicate_check']['by_reader']
        totals=Counter()
        for m,r in readers.items():
            for key in ['different_cached_text','n']:
                assert r['main'][key]==sum(a[key] for a in r['per_arm'].values())
            totals.update(d[m])
        diff=sum(sum(a['different_cached_text'] for a in r['per_arm'].values()) for r in readers.values())
        vals=dict(**totals,cache_diff=diff)
        if split=='test-d':
            vals['finishes']={}
            for m,r in audit['write'].items():
                n=sum(c.get('finish_length',0) for c in r['per_arm'].values())
                assert n==r['final'].get('finish_length',0)
                vals['finishes'][m]=n
            for k in ['unique_prompts','duplicated_groups']:
                assert len({v[k] for v in d.values()})==1
                vals['per_reader_'+k]=totals[k]//len(d)
            assert cap==max(v['main']['max_generated'] for v in audit['write'].values())
            vals['cap']=cap
        if split=='pilot_b':
            det=read(CALC/'graphs/pilot_b/details.json')
            cnt=read(CALC/'extras.json')['n']['pilot_b']['explicit']
            vals.update(n=cnt,parse_failures={m:cnt-det['explicit_valid'][m] for m in M})
        results[split]=vals
    first={m:read(V/'pilot'/f'write_{m}.json')['rows'] for m in M}
    results['pilot']=dict(rows=sum(map(len,first.values())),notes=sum(len(r['notes']) for data in first.values() for r in data),
           retry=sum(len(r['style']['raw'])>1 and r['style']['code'] is not None for r in first['M6']))
    return results
def reader():
    scores=read(CALC/'graphs/test-d/score.json')
    other=read(CALC/'graphs/test-d/independent.json')['reader_accuracy']
    out={}
    for mid in M:
        count={}
        for c in ['none','table','explicit','implicit']:
            votes=scores['positions'][mid][c]
            count[c]=dict(total=sum(votes.values()),**{k:votes.get(k,0) for k in 'ABCD'})
        v=other[mid]
        out[mid]=dict(positions=count,missing=v['implicit']-v['explicit'],frame=v['own_label']-v['other_label'])
    return out
def main():
    tests=checks()
    q=dict(checks=tests,recovery=recover(tests),swap=swapcheck(),cache=cache(),readers=reader(),replication=recheck())
    print(q['recovery'],q['cache'],flush=True)
    save('more_graphs.json',q)
if __name__=='__main__':main()
