"""Read-only checks for additional cohorts and archive numbers. No classifier or mixed-model refit."""
import sqlite3
from scipy.stats import binomtest
from records import *
from statcheck import *
from history import matrix
def runs(folder,condition=None,task=None,budget='medium'):
    dd={}
    for x in jl(r/f'{folder}/runs.jsonl'):
        t,i,w,b=k=key(x)
        if condition is not None and x['condition']!=condition:continue
        if task is not None and t!=task:continue
        if x['budget']!=budget or i.endswith('_abs'):continue
        assert k not in dd
        dd[k]=x['success']
    return dd
def boot(x):return ci(means(count(range(len(x))),x))
def paired(p):return sum(a==b for a,b in zip(p['a'],p['b'],strict=True))
def truth(c,t=0):
    k=c['start']
    for row in c['stages'][t]:k=dict(row)[k]
    gold='ABCD'[c['options'][t].index(k)]
    assert gold==c['answer']
    return gold
def tab(split,arms):
    c=js(v/split/'cases.json')
    ix={a['uid']:i for i,a in enumerate(c)}
    y={k:np.full((len(c),6,6),-1,dtype=float) for k in arms}
    for j,b in enumerate(names):
        for row in js(v/split/f'read_{b}.json')['rows']:
            a,k=ix[row['uid']],row['condition']
            if k in arms:
                m=names.index(row['writer'])
                assert y[k][a,m,j]==-1
                y[k][a,m,j]=(row['answer']==truth(c[a],2 if k=='turn3' else 0))
    assert all((a>=0).all() for a in y.values())
    return y
def extra():
    out={};checks={}
    d=js(r/'E0/m5_m6_batch_benchmark/M6.json')['results'][1]
    out['R01.1']=100*d['e0_identical']/d['e0_total'];checks['M6_L20']=[d[k] for k in ('e0_identical','e0_total','max_num_seqs')]
    eq={}
    for m in names:
        runs0=[]
        for j in 'ab':
            p=r/f'E0/check_{m}_{j}.sqlite'
            conn=sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
            try:
                obs=[json.loads(a) for a, in conn.execute('select v from cache')]
                pt={rec['request']['messages'][0]['content']:rec['text'] for rec in obs}
                assert len(pt)==len(obs)
                runs0.append(pt)
            finally:conn.close()
        assert runs0[0].keys()==runs0[1].keys()
        eq[m]=[len(runs0[0]),sum(a==runs0[1][k] for k,a in runs0[0].items())]
    assert len(set(s[0] for s in eq.values()))==1
    checks['E0_old_caches']=eq;out['R01.2']=eq['M1'][0]
    pilot=[x for x in jl(r/'E2/calibration/lme10_pilot/E2/summaries.jsonl') if x['budget']=='loose']
    out['R03.1']=100*np.mean([x['truncated'] for x in pilot]);checks['pilot_trunc']=[sum(x['truncated'] for x in pilot),len(pilot)]
    out['R03.2']=int(csvdata(r/'E2/calibration/power_feasibility/musique.csv')[-1]['n'])
    t20={(a,b):n for a,b,n in list(csv.reader((r/'cells/T20.csv').read_text().splitlines()))[1:]}
    out.update({'R04.2':float(t20['Char n-gram LR | All tasks original','Recall M6']),
        'R04.5':100*js(r/'E11/attribution_by_condition.json')['longmemeval|default|P1|S|words|t0.0'],
        'R04.6':float(t20['Char n-gram LR | T2 MSQ original','Macro-F1'])})
    for key0,variant,t in [('R05.3','first12',tasks[2]),('R05.8','full',tasks[0])]:
        a=js(v/'E1.json')['variants'][variant][t]
        assert a['estimate']==np.trace(a['confusion'])/np.sum(a['confusion'])
        out[key0]=100*a['ci95'][1]
    refit=base/'archives/acl02-v2-refit-20261212/server-refit.json'
    assert refit.read_bytes()==(v/'refit.json').read_bytes()
    cells=js(refit)['cells']
    for i,c,n,j in [('R10.4','T09',0,1),('R12.1','T12',10,0),('R12.2','T12',2,2),('R13.2','T13',0,2),('R14.1','T14',0,0)]:
        out[i]=float(re.findall(r'-?\d+\.?\d*',cells[c]['output'][n]['value'])[j])
    out['R43.1']=len(cells['T14']['output'])
    alf,msq,lme=tasks
    with zipfile.ZipFile(v1) as pack:
        ids={}
        for t,s in itertools.product(tasks,['test','dev']):
            f=pack.read('idiolects/data/instances/'+t+'/'+s+'.jsonl')
            ids[t,s]=[json.loads(x)['instance_id'] for x in f.splitlines()]
        old=pack.read('idiolects/data/instances/musique/dev_source_v1.jsonl')
        out['R41.2']=len(set(json.loads(x)['instance_id'] for x in old.splitlines()))
    def subset(t,s='test',lim=None):
        return sorted((t,i) for i in ids[t,s][:lim] if not i.endswith('_abs'))
    off=~np.eye(6,dtype=bool)
    sample150={t:subset(t,lim=150) for t in tasks}
    e4=runs('E4')
    e7=matrix(runs('E7',task=alf,budget='loose'),subset(alf))
    out['R13.1']=100*boot(delta(e7))[1]
    err=Counter(a['label'] for a in jl(r/'E8/errors_msq_untruncated.jsonl'))
    checks['E8']=err
    out['R15.1']=100*err['wrong-in-summary']/sum(err.values())
    cf=[a for a in jl(r/'E9/content.jsonl') if a['budget']=='medium']
    a0='default|-|S|words|t0.0';a1='default|P1|S|words|t0.0'
    kr=[a for a in cf if a['task']==msq and a['writer']=='M4' and a['condition']==a0]
    assert len(kr)==400 and all(np.isclose(a['kfr'],np.mean(a['fact_hits'])) for a in kr)
    out['R16.2']=100*np.mean([np.mean(a['fact_hits']) for a in kr])
    entries={k:{key(a)[:3] for a in cf if a['task']==alf and a['condition']==k and a['kfr'] is not None} for k in (a0,a1)}
    rewritten={key(a)[:3] for a in jl(r/'E10/summaries.jsonl') if a['task']==alf and a['transform']=='P1'}
    assert entries[a1]==rewritten=={(*i,w) for i in sample150[alf] for w in names}
    out['R17.1']=len(entries[a0]&entries[a1]&rewritten)
    out['R17.2']=ranking(matrix(e4,sample150[lme]).mean(0))[-1]
    dif=matrix(runs('E14','stranger',msq),sample150[msq])-matrix(e4,sample150[msq])
    out['R18.1']=100*dif[:,off].mean()
    out['R18.2']=100*matrix(runs('E14','schema',lme),sample150[lme]).mean()
    e15=runs('E15')
    def pair(t):
        return np.array([[e15[*i,w,b] for w,b in itertools.product(['X3','M3'],repeat=2)] for i in sample150[t]])
    x=np.vstack([pair(t) for t in tasks])
    assert len(x)==443
    out['R19.1']=100*boot(x[:,1]-x[:,3])[0]
    out['R19.2']=100*(pair(alf)@[-1,1,1,-1]).mean()
    e16=runs('E16_R2',task=alf)
    out['R20.1']=100*delta(matrix(e16,sorted(set(k[:2] for k in e16)))).mean()
    out['R20.2']=100*boot(delta(matrix(e4,sample150[alf])))[0]
    before,after=[{(i,b):z for (t,i,w,b),z in runs('E18_msq_intervention','ctrl_'+name).items()} for name in ['stem_only','conjecture']]
    assert before.keys()==after.keys() and len(before)==636
    d=np.array([[after[i,b]-before[i,b] for b in names] for i in sorted(set(k[0] for k in before))])
    checks['E18_M2']=[np.sum(d[:,1]>0),np.sum(d[:,1]<0)]
    out['R21.1']=binomtest(checks['E18_M2'][0],sum(checks['E18_M2'])).pvalue
    out['R21.2']=100*d.mean()
    edev=runs('E19_dev','default')
    mm={t:matrix(edev,subset(t,'dev')) for t in tasks}
    for i,t,k in [('R22.1',msq,'surgical_wr'),('R22.2',lme,'surgical_w')]:
        change=matrix(runs('E19_dev_v2',k,t),subset(t,'dev'))-mm[t]
        out[i]=100*boot(change[:,off].mean(1))[0]
    out['R42.1']=100*boot(delta(mm[alf]))[1]
    out['R42.2']=mm[lme].size
    wbest=mm[lme].sum((0,2)).argmax()
    mat=matrix(e4,subset(lme)).mean(0)
    out['R37.1']=100*(mat[wbest]-mat.diagonal()).sum()/5
    checks['R37_lme']=dict(selected=names[wbest],rows=mm[lme].mean((0,2)),scores=mat[wbest],own=mat.diagonal())
    groups={}
    for a in jl(r/'E1/source_episodes_musique_S.jsonl'):
        group=groups.setdefault(a['protocol_hash'],{})
        assert a['instance_id'] not in group
        group[a['instance_id']]=a['won']
    old,new=[z for z in groups.values() if len(z)==1165]
    assert old.keys()==new.keys() and sum(old.values())==323 and sum(new.values())==319
    checks['R41']=np.array([[sum((old[k],new[k])==(a,b) for k in old) for b in [0,1]] for a in [0,1]])
    out['R41.1']=checks['R41'][0,0]
    orig=js(v/'pilot/attempts/check_M3_initial.json');again=js(v/'pilot/check_M3.json')
    assert orig['prompts']==again['prompts']
    checks['A_M3']=[(p['workers'],paired(p)) for p in (orig,again)]
    out['R23.1']=paired(again)
    assert js(v/'pilot/blocked.json')['proceed'] is False
    out['R23.2']=sum(len(js(p)['rows']) for p in (v/'pilot').glob('read_M?.json'))
    a=tab('pilot_b',['other_label','turn3'])
    b=tab('pilot-c',['own_label','other_label'])
    out['R24.1']=stats(delta(a['other_label']))['p']
    out['R24.2']=100*stats(delta(a['turn3']))['ci95'][0]
    out['R25.1']=stats(delta(b['own_label']-b['other_label']))['p']
    budgets=set(a['notes']['b10']['budget'] for m in names for a in js(v/f'pilot-c/write_{m}.json')['rows'])
    assert len(budgets)==1
    out['R25.2']=budgets.pop()
    partial={p.name:paired(js(p)) for p in sorted((v/'pilot-c/checks').glob('*.json'))}
    checks['pre_C']=partial
    assert sum(x<50 for x in partial.values())==2
    out['R44.1'],=set(x for k,x in partial.items() if k.startswith(('read_M3','write_M4')))
    for m in ['M5','M6']:
        folder=v/'test-d'
        snapshot,=(folder/'attempts').glob(f'read_{m}_recovery_*.json');saved=js(snapshot)['blocks']
        done=json.loads((folder/f'read_{m}.json').read_bytes())['blocks']
        for f,sha in saved.items():
            p=folder/f'blocks/read_{m}'/f
            assert sha==done[f]==hashlib.sha256(p.read_bytes()).hexdigest()
        checks['blocks_'+m]=[len(saved),len(done)-len(saved)]
    out['R44.2']=checks['blocks_M5'][0]
    for i,k in [('R46.1','b30'),('R46.2','b50')]:
        res=js(v/'pilot-d/diagnostics.json')['writing'][k]['masked']['held_out']
        out[i]=100*sum(x['hits'] for x in res.values())/sum(x['n'] for x in res.values())
    droot=v/'notation'
    prof=js(droot/'profile.json')
    templates=prof['templates'];n=len(templates)
    observations=np.zeros((6,n))
    for row in prof['rows']:
        for j,x in enumerate(row['templates']):
            if x is not None:observations[j,templates.index(x)]+=1
    assert list(observations.sum(1))==prof['counts']
    wt=observations/observations.sum(1,keepdims=True)
    cases=js(droot/'cases.json')
    lookup=js(droot/'manifest.json')['references']
    obs={}
    for j,m in enumerate(names):
        for rec in js(droot/f'read_{m}.json')['rows']:
            assert rec['raw']==rec['answer'] in 'ABCD'
            obs[rec['uid'],int(rec['writer']),j]=rec['raw']
    for arm in ['native','layers','fixed']:
        yy=np.array([[[obs[c['uid'],keyid,j]==truth(c) for j in range(6)] for keyid in lookup[c['uid']][arm]] for c in cases])
        if arm=='native':
            policy=js(v/'order/protocol.json')['policy']
            selector=[templates.index([c,'; ','chain']) for c in policy['connectors']]
            train=yy[:,selector].mean(0)
            assert np.array_equal(policy['training_accuracy'],train)
            checks['R40_train']=train
        score=wt@yy
        checks['R38_'+arm]=dict(mean=stats(score.mean((1,2))),delta=stats(delta(score)))
        if arm=='layers':out['R38.2']=stats(score.mean((1,2)))['ci95'][0]*100
        if arm=='fixed':out['R38.1']=delta(score).mean()*100
    save('补充核查.json',checks);save('X.json',dict(sorted(out.items())))
    print('Extended checks',len(out))
    for i,_,_,_,_,val,*_ in sample():
        if i in out:print(i,val,out[i])
if __name__=='__main__':extra()
