"""R23–R40 合成图重计。读取现成选择和笔记，替换所有统计保存函数。"""
from auditlib import *
from dialects_v2 import (worker as w,design as d,legacy,order,notation,score,score_d,stats,phase_b as b,
             ledger,route_check,verify_d,verify_results as vr,diagnostics,bridge,pairing,sensitivity,notation_verify)
import gc
def publish(path,data,*args,**kwargs):
    name=str(Path(path).relative_to(V))
    compare(name,data)
def compare(name,data):
    data=json.loads(json.dumps(data,default=native,allow_nan=False))
    ref=read(V/name)
    diff=list(cmp_tree(data,{k:ref[k] for k in data if k in ref}))
    save('graphs/'+name,data)
    if diff:print('超差',name,len(diff),str(diff[:4])[:450],flush=True)
    return diff
def raw(split,stage='read'):
    folder=V/split
    p=read(folder/'protocol.json')['protocol']
    return {m:w.verified(folder,stage,m,p) for m in M}
def checks(folder):
    info=read(folder/'preflights.json')
    pairs,correct,count=0,0,0
    raw_blocks=[]
    for a in info['attempts']:
        f=folder/'checks'/a['source']
        assert sha(f)==a['sha256']
        rec=read(f)
        hits=sum(x==y for x,y in zip(rec['a'],rec['b'],strict=True))
        assert hits==a['matches'] and a['accepted']==(hits>=49)
        if a['accepted']:
            count+=1
            pairs+=len(rec['a'])
            correct+=hits
        raw_blocks.append(a['blocks'])
    files=list((folder/'blocks').glob('*/*.json'))
    assert len(files)==sum(raw_blocks)
    return dict(accepted=count,pairs=pairs,correct=correct,blocks=len(files))
def recovery():
    folder=V/'test-d'
    result=[]
    for f in sorted((folder/'attempts').glob('read_*_recovery_*.json')):
        rec=read(f)
        mid=rec['old_progress']['model']
        prefix=rec['old_progress']['n']
        joined=read(folder/f'read_{mid}.json')
        completed=[]
        for k,h in sorted(rec['blocks'].items()):
            p=folder/'blocks'/('read_'+mid)/k
            assert sha(p)==h==joined['blocks'][k]
            completed.extend(read(p)['rows'])
        assert len(completed)==prefix and joined['rows'][:prefix]==completed
        distinct=len(set(x['prompt_sha256'] for x in completed))
        result.append(dict(saved_blocks=len(rec['blocks']),remaining_blocks=len(joined['blocks'])-len(rec['blocks']),
                           complete_prompts=distinct,model=mid,completed_rows=prefix,block_disagreements=0))
    return dict(attempts=result)
def writer_check(cases,writers):
    lens=Counter()
    for m in M:
        b.check_writer(cases,writers[m])
        for c,row in zip(cases,writers[m],strict=True):
            note=d.render(c,row['style']['code'])
            facts=[(a,z) for layer in c['stages'][0] for a,z in layer]
            d.verify_note(note,facts)
            lens[len(note.split())]+=1
    assert len(lens)==1
    return dict(words=next(iter(lens)),validated=sum(lens.values()),edges=sum(map(len,cases[0]['stages'][0])),
           starts=len(cases[0]['stages'][0][0]),ballots=sum(len(q['style']['raw']) for rows in writers.values() for q in rows),
           budgets={k:sorted(set(row['notes'][k]['budget'] for m in M for row in writers[m]))[0] for k in writers[M[0]][0]['notes']})
def analyze_d(split):
    folder=V/split
    cases=read(folder/'cases.json')
    writers=raw(split,'write')
    readers=raw(split)
    info=writer_check(cases,writers)
    for m in M:
        assert [x['style'] for x in writers[m]]==read(folder/f'choices_{m}.json')['rows']
    meth=read(folder/'protocol.json')['method']
    out=score_d.score(cases,writers,readers,meth,split=='pilot-d')
    compare(split+'/score.json',out)
    info['preflight']=checks(folder)
    info['domains']=Counter(x['domain'] for x in cases)
    info['unique']=sum(len({r['prompt_sha256'] for r in records}) for records in readers.values())
    info['repeat']=sum(map(len,readers.values()))-info['unique']
    info['hits']={k:round(y['n']*y['endpoint']) for k,y in out['paths'].items()}
    info['zero_uncut']=sum(not any(writers[m][i]['notes'][a]['truncated'] for m in M for a in ('b5','b50')) for i in range(len(cases)))
    if split=='test-d':info['recovery']=recovery()
    del readers
    gc.collect()
    verify_d.run(folder)
    save('graphs/'+split+'/details.json',info)
def synth():
    for split in ['pilot-d','test-d']:
        analyze_d(split)
    weights,refit=pairing.training(np.random.default_rng(pairing.SEED))
    compare('pairing/predictor.json',refit)
    pairing.evaluate()
    sensitivity.run()
def pilots():
    blocked=[]
    cases=read(V/'pilot/cases.json')
    for m in M:
        vals=read(V/f'pilot/write_{m}.json')['rows']
        codes=[d.style_code(c,r['style']['raw'][-1]) for c,r in zip(cases,vals,strict=True)]
        blocked.append(dict(model=m,invalid=sum(x is None for x in codes),
                            retry=sum(len(r['style']['raw'])>1 for r in vals),n=len(codes)))
    save('graphs/pilot.json',blocked)
    for split in ['pilot_b','pilot-c']:
        folder=V/split
        cases=read(folder/'cases.json')
        writers=raw(split,'write')
        readers=raw(split)
        info=writer_check(cases,writers)
        out=score.aggregate(cases,writers,readers)
        if split=='pilot-c':
            base,_,_=vr.observed(folder,cases)
            out['positions']={m:{k:dict(Counter(r['raw'] for r in readers[m] if r['condition']==k)) for k in base} for m in M}
        compare(split+'/score.json',out)
        indep=vr.run(folder)
        diagnostics.run(split)
        info['explicit_valid']={m:sum(x['condition']=='explicit' and x['answer'] is not None for x in readers[m]) for m in M}
        info['invalid']=sum(x['answer'] is None for m in M for x in readers[m])
        info['valid']=out['read_count']-info['invalid']
        info['positions']={m:dict(Counter(r['raw'] for r in readers[m] if r['condition']=='explicit')) for m in M}
        save('graphs/'+split+'/details.json',info)
    baseline=dict(out['controls'],explicit=out['arms']['explicit']['acc'],implicit=out['arms']['implicit']['acc'],readers=indep['reader_accuracy'])
    assert read(V/'bridge/cases.json')==cases
    compare('bridge/score.json',bridge.summarize(cases,writers,raw('bridge'),baseline))
    route_check.bridge(V/'bridge')
def sequence():
    profile=notation.calibrate()
    compare('notation/profile.json',profile)
    for split in ['pilot-c']:
        report=notation.stability(profile,split)
        if (V/split/'notation_holdout.json').exists():compare(split+'/notation_holdout.json',report)
        else:save('graphs/'+split+'/notation_holdout.json',report)
    cases=read(V/'notation/cases.json')
    jobs,manifest=notation.layout(cases,profile)
    assert manifest==read(V/'notation/manifest.json')
    nt=notation.analyze(cases,profile,raw('notation'),jobs,manifest)
    compare('notation/score.json',nt)
    notation_verify.verify_all(V/'notation')
    choices={x['template'][0]:x['native']['by_reader'] for x in nt['by_template'] if x['template'][1:]==['; ','chain']}
    train=np.array([choices[l] for l in order.LINKS])
    plan=dict(common=int(train.mean(1).argmax()),individual=train.argmax(0).tolist(),training_accuracy=train.tolist(),connectors=list(order.LINKS))
    order_plan=read(V/'order/protocol.json')['policy']
    assert all(v==order_plan[k] for k,v in plan.items())
    cases=read(V/'order/cases.json')
    readers=raw('order')
    out=order.summarize(cases,readers,plan)
    compare('order/score.json',out)
    arms,ctrl,counts=order.matrix(cases,readers)
    arms.update({k:ctrl[:,i] for i,k in enumerate(d.BASE)})
    info=dict(arms={k:dict(hits=int(z.sum()),n=z.size) for k,z in arms.items()},
              balanced=Counter(x['domain']+'-'+x['answer'] for x in cases),connectors=len(plan['connectors']),
              layouts=len(order.MODES),records_per_world=len(list(order.jobs(cases[0]))),edges=sum(map(len,cases[0]['stages'][0])),
              policy=plan,preflight=checks(V/'order'))
    info['reader_increases']=sum(v['estimate']>0 for v in out['comparisons']['adjacent_minus_shuffled']['by_reader'])
    save('graphs/order/details.json',info)
def allfiles():
    compare('ledger-test-d.json',ledger.reconcile(ARC,'test-d',True))
if __name__=='__main__':
    # 只改本进程的函数绑定。保留输入路径及归档散列，重放脚本完全不调用原保存实现。
    for mod in [w,vr,verify_d,score]:mod.save=publish
    for group,fn in [('d',synth),('pilots',pilots),('order',sequence),('ledger',allfiles)]:
        if len(sys.argv)==1 or group in sys.argv:fn()
