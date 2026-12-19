"""Rebuild prompts from graphs and recorded choices. Match the request hashes before counting tokens."""
from records import *
from statcheck import *
letters='ABCD'
phrases=['is mapped to','is paired with','is linked to','is connected to','goes directly to','has next node']
separators=['. ','; ','| ','/ ',', ','\n']
options_sep=['X Y. X Y.','X Y; X Y','X Y| X Y','X Y/ X Y','X Y, X Y','X Y\nX Y']
links=[' ',' -> ','-','->',':','→']
def sha(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def walk(edges,x):
    s=[x]
    for layer in edges:s.append(dict(layer)[s[-1]])
    return s
def graph_check(gs):
    graphs=[];schedule=Counter()
    for c in gs:
        schedule[c['domain'],c['answer']]+=1
        seq=c['stages']
        for i,e in enumerate(seq):
            assert len(e)==3
            for j,layer in enumerate(e):
                assert len(layer)==len(dict(layer))==len(set(y for x,y in layer))==4
                if j:assert set(dict(layer))==set(dict(e[j-1]).values())
            assert c['options'][i][letters.index(c['answer'])]==walk(e,c['start'])[-1]
            if i>0:
                assert e[:2]==seq[0][:2]
                assert sorted([x for x in e[2] if x not in seq[i-1][2]])==sorted(c['updates'][i-1])
        graphs.append(sha([sorted(ly) for ly in seq[0]]))
    assert len(set(graphs))==len(gs) and len(schedule)==8 and len(set(schedule.values()))==1
    return set(graphs)
def rules(c):
    return f"In this {c['domain']} log, follow {' -> '.join(c['roles'])}. Each layer is a one-to-one mapping of all four IDs onto the next four. An ID starts with the first letter of its role. A later update replaces the earlier link."
def table(edges):
    return '\n'.join('; '.join(' -> '.join(pair) for pair in layer) for layer in edges)
def row(opts):
    return ' '.join(f'{l}) {s}' for l,s in zip(letters,opts))
finish="Choose the best answer. Respond with the single letter A, B, C, or D only."
def direct(c,note):
    return '\n'.join((rules(c),'Notes:',note,f"Which {c['roles'][-1]} is reached from {c['start']} after all three links?",row(c['options'][0]),finish))
def note_order(c,connector):
    g=c['stages'][0]
    paths=[walk(g,x) for x,y in g[0]]
    triples=[list(zip(p,p[1:])) for p in paths]
    raw=sum(g,[])
    by_path=list(itertools.chain(*triples))
    by_layer=list(itertools.chain(*zip(*triples)))
    chunks=[[connector.join(q)+';' for q in pairs] for pairs in (raw,by_layer,by_path,paths)]
    assert len(raw)==12 and sorted(chunks[0])==sorted(chunks[1])==sorted(chunks[2])
    return [' '.join(p) for p in chunks]
def ordering():
    from lengths import prompt_counts
    root=v/'order'
    p=js(root/'protocol.json')
    assert p['policy']['connectors']==links
    gs=js(root/'cases.json');own=graph_check(gs)
    seen=[]
    for split in ['pilot','pilot_b','pilot-c','pilot-d','test-d','notation','order']:
        g=js(v/split/'cases.json')
        seen+=list(graph_check(g))
    assert len(set(seen))==len(seen)
    idx={c['uid']:i for i,c in enumerate(gs)}
    modes=['shuffled','aligned','adjacent','compact']
    prompts={};bykey={}
    for i,c in enumerate(gs):
        for k,text in [('none','(none)'),('table',table(c['stages'][0]))]:prompts[i,k,'-']=direct(c,text)
        for j,l in enumerate(links):
            for k,note in zip(modes,note_order(c,l)):
                prompts[i,k,str(j)]=direct(c,note)
    bykey={k:sha(p) for k,p in prompts.items()}
    yn=np.full((len(gs),6,6,4),np.nan);yn0=np.full((len(gs),6,2),np.nan)
    lens=np.zeros(yn.shape,int)
    for j,m in enumerate(names):
        rows=js(root/f'read_{m}.json')['rows']
        lengths=list(prompt_counts(m,(prompts[k] for k in prompts)))
        tok=dict(zip(prompts,lengths,strict=True))
        for rec in rows:
            i,k,l=idx[rec['uid']],rec['condition'],rec['writer']
            assert rec['prompt_sha256']==bykey[i,k,l] and rec['answer']==rec['raw'] in letters
            success=rec['raw']==gs[i]['answer']
            if k in modes:
                z=(i,int(l),j,modes.index(k))
                assert np.isnan(yn[z])
                yn[z]=success;lens[z]=tok[i,k,l]
            else:yn0[i,j,int(k=='table')]=success
        print('Order',m,len(rows),lens[:,:,j,:].mean((0,1)),flush=True)
    assert np.isfinite(yn).all() and np.isfinite(yn0).all()
    gap=np.ptp(lens[:,:,:,:3],axis=3)
    assert np.max(gap)==0
    report={'unique_graphs_all':len(seen),'prompts':len(prompts)*6,'gap':np.max(gap),'groups':gap.size,'mean_length':lens.mean((0,1)),
            'matches':int((gap==0).sum()),'controls':yn0.sum((0,1))}
    def desc(x):
        return dict(correct=x.sum(),worlds=stats(x.mean((1,2))),reader=[stats(vv) for vv in x.mean(1).T],
                    link=[stats(vv) for vv in x.mean(2).T])
    for i,k in enumerate(modes):report[k]=desc(yn[:,:,:,i])
    for i,j in [(2,0),(1,0),(2,1),(3,2)]:report[modes[i]+'-'+modes[j]]=desc(yn[:,:,:,i]-yn[:,:,:,j])
    # Ordering includes implicit path cues. Check where the two representations coincide by chance.
    aa=yn[:,:,:,2]-yn[:,:,:,0]
    subset=np.array([note_order(c,links[0])[0]!=note_order(c,links[0])[1] for c in gs])
    report['changed_alignment']=[subset.sum(),aa[subset].mean()]
    report['more_paths']={str(d):stats(aa[np.array([next(i for i,p in enumerate(c['stages'][0][0]) if p[0]==c['start']) for c in gs])==d].mean((1,2))) for d in range(4)}
    # Use the original frozen calibration scores from a different experiment, then evaluate here.
    train=np.array(p['policy']['training_accuracy'])
    a=train.argmax(0); b=train.mean(1).argmax()
    assert list(a)==p['policy']['individual'] and b==p['policy']['common']
    fixed=yn[:,b,:,3].mean(1);ind=yn[:,a,range(6),3].mean(1)
    report['adapt']={'common':stats(fixed),'paired':stats(ind-fixed),'personal':stats(ind)}
    raw=js(root/'independent.json')
    report['archived_usage_means']=[raw['prompt_token_mean'][k] for k in modes]
    report['mean_diff']=np.array(report['mean_length'])-np.array(report['archived_usage_means']).T
    d=report['adjacent-shuffled'];cp=report['compact-adjacent']
    ans={'R39.1':100*d['link'][2]['est'],'R39.2':100*d['reader'][3]['ci95'][1],'R39.3':100*cp['link'][5]['ci95'][1],
         'R39.4':sum(c['domain']=='shipping' for c in gs),'R39.5':100*cp['reader'][2]['est'],'R39.6':100*report['shuffled']['worlds']['ci95'][1],
         'R39.7':100*d['reader'][0]['ci95'][0],'R39.8':yn0[:,:,1].sum(),
         'R40.1':100*report['adapt']['paired']['ci95'][0],'R40.2':100*report['adapt']['common']['ci95'][0]}
    save('重排核查.json',report);save('O.json',ans)
    print('order',ans,report['mean_diff'])
if __name__=='__main__':ordering()
