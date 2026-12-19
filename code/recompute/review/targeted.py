"""Independent checks requested by the text of the methods or triggered by inconsistencies. No model calls."""
from records import *
from statcheck import *
from extra import runs, matrix
from fractions import Fraction
import sqlite3
from collections import defaultdict
import yaml
def obs(x):
    return dict(n=len(x),total=sum(x),mean=np.mean(x),sdpop=np.std(x),sdsample=np.std(x,ddof=1))
def code_and_runs():
    ret={};alf,msq,lme=tasks
    model=yaml.safe_load(project_file('idiolects/configs/models.yaml').read_bytes())['models']
    method=(audit_docs/'方法记录.md').read_text().splitlines()
    codebase=REPO/'idiolects/idiolects'
    for m in model:
        a=model[m]
        row,=[l for l in method if l.startswith('| '+m+' ·')]
        assert a['hf_id'] in row and a['revision'] in row
        if m not in names:assert format(a['max_context'],',') in row
        assert js(r/f'E0/model_{m}.json')['revision']==a['revision']
    ret['generators']=list(model)
    meth_key=js(r/'E4/protocol_alfworld.json')['models']
    splits={}
    with zipfile.ZipFile(v1) as z:
        paths=[]
        for x in z.namelist():
            if x.startswith('idiolects/idiolects/') and x.endswith(('.py','.json','.txt')) and not x.endswith('/'):
                if ('project/'+x not in registry().files or not project_file(x).is_file()
                        or z.read(x)!=project_file(x).read_bytes()):paths.append(x)
        ret['v1_runtime_differences']=paths
        for t,s in itertools.product(tasks,['dev','test']):
            splits[t,s]=[json.loads(a) for a in z.read(f'idiolects/data/instances/{t}/{s}.jsonl').splitlines()]
    ret['prompts']={}
    for t in tasks:
        c=js(r/f'E4/protocol_{t}.json')
        assert c['seed']==13 and c['decoding']==dict(max_tokens_answer=128,max_tokens_step=256,temperature=0.,top_p=1.)
        assert c['writer']==dict(max_retries_over_budget=2,max_tokens_factor=3,over_budget_tolerance=1.1,version='c3_v4')
        for m in names:
            a=c['models'][m]
            for f in ['revision','hf_id','max_context','family','size']:
                assert a[f]==model[m][f]
            assert a['max_context']==32768 and a['execution_id'].startswith('vllm-0.10.2_torch-2.8.0_bf16')
        ret['prompts'][t]=dict(n=len(c['prompts']),diffs=[k for k,s in c['prompts'].items() if hashlib.sha256((codebase/'prompts'/k).read_bytes()).hexdigest()!=s])
    ret['E4_maxseq']=[meth_key[m].get('max_num_seqs') for m in names]
    ret['E19_maxseq']=[js(r/'E19_dev/e19_protocol_alfworld.json')['models'][m].get('max_num_seqs') for m in names]
    ret['prefix']={}
    for t in tasks:
        rows=splits[t,'test']
        if t==lme:
            ret['prefix'][t]={'content':obs([sum(len(turn['content'].split()) for s in a['history'] for turn in s['turns']) for a in rows])}
            continue
        def sizes(a):
            raw=render=0
            for i,d in enumerate(a['prefix'],1):
                x,y,z=[d[n].strip() for n in ('thought','action','observation')]
                raw+=len(x.split())+len(y.split())+len(z.split())
                render+=len(f'Step {i} | Thought: {x} | Action: {y} | Observation: {z}'.split())
            return raw,render
        data=list(zip(*(sizes(a) for a in rows)))
        ret['prefix'][t]={'fields':obs(data[0]),'rendered':obs(data[1])}
        if t==alf:
            eps=set()
            for a in rows:
                m=a['meta'];assert m['cut_step']==m['episode_len']*(1 if m['cut']=='early' else 2)//3
                eps.add(a['instance_id'].rsplit('-c',1)[0])
            assert len(eps)==150 and not eps.intersection(a['instance_id'].rsplit('-c',1)[0] for a in splits[t,'dev'])
        if t==msq:
            for a in rows:
                m=a['meta'];links=[q['paragraph_support_idx'] for q in m['raw']['question_decomposition']]
                assert set(links[:2]).issubset(m['prefix_retrieved']) and links[-1] not in m['prefix_retrieved']
                assert m['remaining_gold_steps']>1
    y={};bad={t:Counter() for t in [alf,msq]};ex={};delta_cost={t:[] for t in [alf,msq]}
    for no,row in enumerate(jl(r/'E4/runs.jsonl'),1):
        k=key(row);y[k]=row['success'];t=k[0]
        if t==lme:continue
        actions=[a['action'] for a in row['transcript']];n=len(actions);err=actions.count('<parse-failure>')
        assert row['meta']['fold_system'] and row['meta']['parse_failures']==err
        assert row['steps']==(n if row['success'] else (30 if t==alf else 12))
        z=bad[t];z.update(n=1,steps=n,parse_fails=err,rows_with_parse=int(err>0),rows_without_action=int(err==n),stop=int(row['error']=='parse'))
        reported=row['repeated_work'];val=round(reported*n);assert abs(val-reported*n)<1e-8
        if n-err>0:
            alt=val/(n-err)
            delta_cost[t].append(alt-reported)
            if alt!=reported and abs(alt-reported)>1e-10:
                z.update(changed=1);ex.setdefault(t,dict(line=no,key=k,steps=n,failed=err,numerator=val,recorded=reported,without_failed=alt))
    ret['repeat_work']={'summary':bad,'example':ex,'denominator_only_pp':{t:100*np.mean(a) for t,a in delta_cost.items()}}
    ret['LME_full_truncation']=Counter(str(a['meta']['full_history_truncated']) for a in jl(r/'E3/runs.jsonl') if a['task']==lme and a['condition']=='full')
    ret['matrices']={}
    fam={m:model[m]['family'] for m in names}
    for e in ('E4','E7'):
        reference={(k,'medium'):val for k,val in y.items()}
        if e=='E7':reference.update({(key(x),x['budget']):x['success'] for x in jl(r/'E7/runs.jsonl')})
        before=len(reference)
        for row in csvdata(r/e/'glmm_input.csv'):
            k=key(row);w,b=k[-2:]
            assert reference.pop((k,row['budget']))==float(row['success'])
            assert int(row['self'])==(w==b) and int(row['same_family'])==(w!=b and fam[w]==fam[b])
            assert (row['reader_size']==model[b]['size'] and int(row['budget_words'])==js(r/('E4/protocol_'+k[0]+'.json'))['task_config']['budgets'][row['budget']])
        assert not reference;ret['matrices'][e]=before
    return ret
def directed():
    ret={}
    exact=js(v/'E1.json')['variants'];local=js(base/'archives/acl02-v2-replication-20261212/E1.json')['variants']
    changes=[]
    for arm in exact:
        for t in tasks:
            counts=[np.trace(rec[arm][t]['confusion']) for rec in [exact,local]]
            if counts[0]!=counts[1]:
                changes.append(dict(task=t,arm=arm,hits=counts,n=exact[arm][t]['n'],original=exact[arm][t]['ci95'],other=local[arm][t]['ci95']))
    ret['R05_classification']=changes
    data=csvdata(r/'cells/T20.csv')
    k='Char n-gram LR | All tasks original'
    recalls=[int(Decimal(x['value'])*10) for x in data if x['row']==k and x['col'].startswith('Recall')]
    assert len(recalls)==6
    ret['R04_counts']=dict(hits=recalls,percent=sum(recalls)/60)
    folder=base/'archives/acl02-v2-refit-20261212'
    for mode in ('local','server'):
        doc=js(folder/f'{mode}-refit.json')['cells']
        ret['R10_'+mode]=dict(generated=sum(len(d['output']) for d in doc.values()),different=[b for x in doc.values() for b in x['different']])
    ret['R01_caches']={}
    for m in ['P1','P2','X1','X2','X3']:
        n=[]
        for suffix in 'ab':
            path=r/f'E0/check_{m}_{suffix}.sqlite'
            conn=sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
            try:n.append(conn.execute('select count(*) from cache').fetchone()[0])
            finally:conn.close()
        ret['R01_caches'][m]=[n,js(r/f'E0/model_{m}_det.json')['identical']]
    msq=tasks[1]
    dev=runs('E19_dev','default',msq)
    ids=sorted({k[:2] for k in dev})
    change=matrix(runs('E19_dev_v3','focused_2slot',msq),ids)-matrix(dev,ids)
    obs=change[:,~np.eye(6,dtype=bool)].sum(1)
    vec=np.sort(count(range(len(obs)))@obs)
    low=Fraction(len(vec)-1,40)
    k=low.numerator//low.denominator
    val=(int(vec[k])*(1-(low-k))+int(vec[k+1])*(low-k))*100/(30*len(ids))
    ret['R22_boundary']={'lower':str(val),'scores':vec[k:k+2],'source':js(r/'E19_dev_v3/summary.json')['tasks'][msq]['focused_2slot']['off_diagonal_gain_ci95_pp'][0]}
    order=js(here/'重排核查.json')
    hits=[round(order[k]['link'][5]['est']*960) for k in ['compact','adjacent']]
    ret['R39_boundary']=dict(correct=hits,gap=str(Fraction(100*(hits[0]-hits[1]),960)),source=js(v/'order/score.json')['comparisons']['compact_minus_adjacent']['by_connector'][5]['estimate'])
    return ret
if __name__=='__main__':
    a=code_and_runs();a.update(directed());save('方法与定向复核.json',a);print(json.dumps(a,ensure_ascii=False,default=lambda a:a.tolist())[:3650])
