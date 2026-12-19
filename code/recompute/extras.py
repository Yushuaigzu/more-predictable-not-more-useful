"""重建批次门槛、布局和上限的计数，含提交失败的开发阶段。"""
from auditlib import *
from dialects_v2 import design as d,notation
from manuscript import analyze
from parse import parse
import inspect
def extra():
    cases=read(V/'test-d/cases.json')
    notes=read(V/'pilot_b/write_M1.json')['rows']
    updates={len(x['updates']) for x in cases}
    assert len(updates)==1
    all_n={}
    for s in ['pilot_b','pilot-c','pilot-d','test-d']:
        budgets={}
        for m in M:
            q=read(V/s/f'write_{m}.json')['rows']
            for j,item in enumerate(q):
                for name,n in item['notes'].items():
                    budgets.setdefault(name,set()).add(n['budget'])
            all_n.setdefault(s,dict(n=0,notes=0,explicit=0,ballots=0))
            k=all_n[s]; k['n']+=len(q);k['notes']+=sum(len(b['notes']) for b in q)
            k['ballots']+=sum(len(b['style']['raw']) for b in q)
        for n,b in zip(d.BUDGETS,['b'+str(n) for n in d.BUDGETS]):
            assert budgets[b]=={n}
        all_n[s]['budget']=list(d.BUDGETS)
        all_n[s]['explicit']=sum(r['condition']=='explicit' for r in read(V/s/'read_M1.json')['rows'])
    preflight={}
    for s in ['pilot-d','test-d','order']:
        f=V/s
        rec=read(f/'preflights.json')
        preflight[s]=[]
        for trial in rec['attempts']:
            p=f/'checks'/trial['source']
            assert sha(p)==trial['sha256']
            r=read(p)
            n=len(r['a']);good=sum(a==b for a,b in zip(r['a'],r['b'],strict=True))
            assert good==trial['matches'] and (good>=49)==trial['accepted']
            preflight[s].append(dict(n=n,correct=good,accepted=good>=49))
    for stage,name in [('first','attempts/check_M3_initial'),('second','check_M3')]:
        q=read(V/'pilot'/(name+'.json'))
        preflight[stage]=dict(n=len(q['a']),correct=sum(a==b for a,b in zip(q['a'],q['b'],strict=True)))
    bridge=defaultdict(set)
    for m in M:
        for r in read(V/'bridge'/f'read_{m}.json')['rows']:
            bridge[r['uid'],m].add((r['condition'],r['writer'].split('.')[0]))
    assert len({len(v) for v in bridge.values()})==1
    cn=read(V/'notation/cases.json')
    tmp=read(CALC/'graphs/notation/profile.json')['templates']
    words={len(notation.render(c,t,'fixed').split()) for t in tmp for c in cn}
    assert len(words)==1
    bal=Counter(c['domain']+'-'+c['answer'] for c in cn)
    domains=Counter(c['domain'] for c in cn)
    assert len(set(bal.values()))==len(set(domains.values()))==1
    from dialects_v2 import ledger,score
    guard=int(re.search(r'matches"\] >= (\d+)',inspect.getsource(ledger.verify_preflights))[1])
    distinct=int(re.search(r'distinct\)>=(\d+)',inspect.getsource(score.style_check))[1])
    q=analyze.bounds(np.arange(1001))
    r=read(CALC/'locations.json')
    out=dict(groups=len(r['titles']),updates=updates.pop(),bridge=min(map(len,bridge.values())),n=all_n,preflight=preflight,
      guard=guard,minimum_distinct=distinct,spare_paths=len(cases[0]['stages'][0][0])-1,
      notation=dict(domain_n=min(domains.values()),option_n=min(bal.values()),chains=sum(t[2]=='chain' for t in tmp),words=words.pop()),
      quantiles=[n/10 for n in q])
    print({k:v for k,v in out.items() if k not in ('n','preflight')},all_n['pilot_b'])
    save('extras.json',out)
if __name__=='__main__':extra()

