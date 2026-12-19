"""Rebuild ballots, rendered documents, individual answer maps and endpoints by their keys."""
from graph_text import *
from collections import defaultdict
from lengths import prompt_counts
budgets=['b50','b30','b20','b10','b5']
arms=['explicit','implicit','own_label','other_label',*budgets,'turn3','turn5','fresh5']
basearms=['none','table']
armturn={'turn3':2,'turn5':4,'fresh5':4}
def choose(c,ballot):
    choice=[];ties=[];hashes=[]
    raw=ballot['raw']; assert len(raw)==24
    for n,order in enumerate(c['menu']):
        title=('Wording for '+c['roles'][n]+' to '+c['roles'][n+1]) if n<3 else 'Separator between mappings'
        opts=[f'X {p} Y' for p in phrases] if n<3 else options_sep
        hits=Counter()
        for offset,vote in enumerate(raw[6*n:6*n+6]):
            pos=(ord(vote)-65+offset)%6
            hits[order[pos]]+=1
            line='\n'.join(f'{chr(65+a)}) {opts[order[(offset+a)%6]]}' for a in range(6))
            hashes.append(sha(rules(c)+'\nChoose the single expression you would naturally use in your own compact handoff notes. X and Y stand for IDs.\n'+title+'\n'+line+'\nPick exactly one. Answer only A, B, C, D, E, or F.'))
        most=[x for x in order if hits[x]==max(hits.values())]
        ties.append(len(most)>1);choice.append(most[0])
        assert [hits[k] for k in range(6)]==ballot['counts'][n]
    assert choice==ballot['code'] and ties==ballot['tie'] and hashes==ballot['prompt_sha256']
    return choice
def controlled(c,choice,skip='-'):
    g=c['stages'][0];omit=dict(g[0]).get(skip)
    seq=[f'{a} {phrases[choice[i]]} {b}' for i,layer in enumerate(g) for a,b in layer if i!=1 or a!=omit]
    note=separators[choice[3]].join(seq)
    assert len(note.split())==(60 if skip=='-' else 55)
    return note
def query(c,k,doc,edge,x,opts):
    f,t=map(int,edge)
    label={'own_label':'You wrote these notes.\n','other_label':'Another AI model wrote these notes.\n'}.get(k,'')
    route=' -> '.join(c['roles'][f:t+1]);steps='one link' if t-f==1 else 'two links'
    return '\n'.join([rules(c),label+'Notes:',doc,'Use the notes to follow '+route+'. If a link is missing, a one-to-one mapping lets you eliminate targets assigned to other sources.',
                      f"Starting at {x}, which {c['roles'][t]} do you reach after {steps}?",row(opts),finish])
def layout(c,s):
    chunks=re.split(r'([A-Z]\d\d)',s.strip().upper())
    nodes=chunks[1::2]; width={16:4,24:2}.get(len(nodes))
    if not width or chunks[0] or chunks[-1]:return 0
    edges=[]
    for j,sep in enumerate(chunks[2:-1:2],1):
        if not sep:return 0
        if j%width:
            if sep.strip() not in ('','→',':','->','-'):return 0
            edges.append([nodes[j-1],nodes[j]])
        elif sep.strip() not in ('',';',','):return 0
    return width//2 if sorted(edges)==sorted(sum(c['stages'][0],[])) else 0
def trigrams(s):
    x='  '+re.sub(r'[a-z]\d\d','#',s.lower())+'  '
    return set(zip(x,x[1:],x[2:]))
def writers(root,gs):
    data={};labels=[];cmp=[];total=0
    for m in names:
        f=root/f'write_{m}.json'
        raw=f.read_bytes()
        assert js(root/f'write_{m}.done.json')['sha256']==hashlib.sha256(raw).hexdigest()
        doc=json.loads(raw)
        assert doc['revision']==js(r/'E4/protocol_alfworld.json')['models'][m]['revision']
        choices=js(root/f'choices_{m}.json')['rows']
        for i,(c,item,opt) in enumerate(zip(gs,doc['rows'],choices,strict=True)):
            assert item['style']==opt and c['uid']==item['uid']
            style=choose(c,opt)
            for key,a in item['notes'].items():
                lim=int(key[1:]) if key.startswith('b') else 50
                assert a['budget']==lim and len(a['raw'])==1+int(len(a['raw'][0].split())>lim)
                raw=a['raw'][-1]
                clip=len(raw.split())>lim
                assert a['truncated']==clip and a['note']==(' '.join(raw.split()[:lim]) if clip else raw)
                assert a['words']==len(a['note'].split())<=lim
                if key.startswith('b'):
                    assert table(c['stages'][0]) in a['prompt'] and (f'at most {lim} whitespace-separated words') in a['prompt']
                total+=1
            data[i,m]=item
    groups=[len(set(tuple(data[i,m]['style']['code']) for m in names)) for i in range(len(gs))]
    tie=np.array([[data[i,m]['style']['tie'] for m in names] for i in range(len(gs))])
    info={'notes':total,'codes':Counter(groups),'tie_rate':tie.mean((0,2)),'any_tie':tie.any((1,2)).sum(),'all_author_ties':tie.any(2).sum(),
          'workers':[js(root/f'write_{m}.json')['workers'] for m in names]}
    detector=re.compile(r'\b(?:'+'|'.join(p.replace(' ',r'\s+') for p in phrases)+r')\b',re.I)
    arrays={}
    for k in budgets:
        items=[data[i,m]['notes'][k] for i,c in enumerate(gs) for m in names]
        kinds=np.array([[layout(c,data[i,m]['notes'][k]['note']) for m in names] for i,c in enumerate(gs)])
        arrays['layout_'+k]=kinds
        arrays['clip_'+k]=np.array([x['truncated'] for x in items]).reshape(-1,6)
        info[k]=dict(n=len(items),mean_words=np.mean([x['words'] for x in items]),ok=np.mean([len(a['raw'])==1 for a in items]),
                     menu=sum(bool(detector.search(a['note'])) for a in items),clipped=sum(a['truncated'] for a in items),
                     layers=(kinds==1).sum(0),chains=(kinds==2).sum(0),valid_graphs=(kinds>0).all(1).sum())
    by=[]
    for i in range(len(gs)):
        s,t=([trigrams(data[i,m]['notes'][k]['note']) for m in names] for k in ['b50','turn2'])
        sim=np.array([[len(x&y)/len(x|y) for y in t] for x in s])
        by.append([np.diag(sim).mean(),sim[~np.eye(6,dtype=bool)].mean()])
    info['same']=np.mean(by,axis=0)[0];info['change']=stats(-np.diff(by,axis=1).ravel())
    arrays['tie']=tie
    return data,info,arrays
def tables(gs,ws,bridge=False):
    # Build the set of expected request hashes. Recorded row order does not affect decoding.
    p={};opts={};firstprompts=[]
    for i,c in enumerate(gs):
        g=c['stages'][0];starts=sorted(dict(g[0]))
        for dest in (1,2):
            opts[i,0,dest]=sorted(dict(g[dest]),key=lambda node:sha([c['uid'],'options',dest,node]))
        for turn in [0,2,4]:opts[i,turn,3]=c['options'][turn]
        if bridge:continue
        for k in basearms+arms:
            for m in (['-'] if k in basearms else names):
                for hidden in (starts if k=='implicit' else ['-']):
                    if k=='none':material='(none)'
                    elif k=='table':material=table(g)
                    elif k in ('explicit','implicit','own_label','other_label'):
                        material=controlled(c,ws[i,m]['style']['code'],hidden)
                    else:material=ws[i,m]['notes'][k]['note']
                    for edge in ('02','23'):
                        turn=armturn.get(k,0) if edge=='23' else 0
                        for src in sorted(dict(g[int(edge[0])])):
                            prompt=query(c,k,material,edge,src,opts[i,turn,int(edge[1])])
                            p[i,k,'.'.join((m,hidden,edge,src))]=sha(prompt)
                            if k=='explicit' and src==starts[0] and edge=='02':firstprompts.append(prompt)
    return p,opts,firstprompts
def read_maps(split):
    root=v/split;gs=js(root/'cases.json');n=len(gs)
    bridge=split=='bridge';idx={c['uid']:i for i,c in enumerate(gs)}
    if not bridge:
        ws,info,arrays=writers(root,gs)
    else:ws=None;info={};arrays={}
    hashes,opts,examples=tables(gs,ws,bridge)
    if not bridge:
        assert len(hashes)==n*736
        assert len(examples)==n*6
        lengths=np.asarray([list(prompt_counts(m,examples)) for m in names]).reshape(6,n,6)
        gap=np.ptp(lengths,axis=-1)
        info['controlled_token_diag']={'groups':gap.size,'varied':np.sum(gap>0),'range':[gap.min(),gap.max()],'means':lengths.mean((1,2))}
    print('Prepared',split,n,len(hashes),flush=True)
    wanted=basearms+(['explicit','implicit'] if bridge else arms)
    correct={k:np.full((n,1 if k in basearms else 6,6,4),-1,dtype=np.int8) for k in wanted}
    output={k:a.copy() for k,a in correct.items() if k in ('explicit','own_label','other_label')}
    last=np.full((n,6,6,4,4),-1,dtype=np.int8)
    paths=defaultdict(Counter);positions={};checks={};hour=[]
    for j,m in enumerate(names):
        raw=(root/f'read_{m}.json').read_bytes()
        done=js(root/f'read_{m}.done.json')
        assert done['sha256']==hashlib.sha256(raw).hexdigest()
        doc=json.loads(raw);del raw
        assert doc['revision']==js(r/'E4/protocol_alfworld.json')['models'][m]['revision']
        rows=doc['rows'];seen={};disagreed=set();freq=Counter();pos=defaultdict(Counter);groups=defaultdict(dict)
        assert len(rows)==(224 if bridge else 736)*n
        for rec in rows:
            i,k,code=idx[rec['uid']],rec['condition'],rec['writer']
            writer,miss,edge,x=code.split('.')
            a=rec['raw'];h=rec['prompt_sha256']
            assert a==rec['answer'] in letters
            if seen.setdefault(h,a)!=a:disagreed.add(h)
            if not bridge:assert h==hashes[i,k,code],(i,k,code)
            freq[h]+=1;pos[k][a]+=1
            t=int(edge[1]);turn=armturn.get(k,0) if t==3 else 0
            lookup=groups[i,k,writer,miss]
            assert (edge,x) not in lookup
            lookup[edge,x]=opts[i,turn,t][letters.index(a)]
        positions[m]=pos
        checks[m]={'unique':len(seen),'answer_disagreement':len(disagreed),'groups':sum(u>1 for u in freq.values()),'doubled':len(rows)-len(seen),'workers':doc['workers']}
        for (i,k,w,miss),lookup in groups.items():
            c=gs[i];a=names.index(w) if w!='-' else 0
            z=armturn.get(k,0);g=c['stages'][z];starts=sorted(dict(g[0]))
            assert len(lookup)==(16 if bridge else 8)
            for ix,x in enumerate(starts):
                gold=walk(g,x)
                mid=lookup['02',x];end=lookup['23',mid]
                final=lookup['23',gold[2]]==gold[-1]
                if k=='implicit':
                    last[i,a,j,starts.index(miss),ix]=final
                    if x!=miss:continue
                assert correct[k][i,a,j,ix]==-1
                correct[k][i,a,j,ix]=end==gold[-1]
                if k in output:output[k][i,a,j,ix]=c['options'][0].index(end)
                paths[k].update(n=1,ok=int(gold[-1]==end),recovered=int(gold[-1]==end and mid!=gold[2]),first=int(mid==gold[2]),final=int(final))
                if bridge:
                    mid3=lookup['12',lookup['01',x]]
                    paths[k].update(correct3=int(lookup['23',mid3]==gold[-1]),orig=int(x==c['start']),orig2=int(x==c['start'] and end==gold[-1]))
        del lookup,doc,rows,groups,seen,freq
        print(split,m,checks[m],flush=True)
    assert all(np.all(a>=0) for k,a in correct.items() if not (bridge and k=='implicit'))
    info.update(paths=paths,positions=positions,checks=checks)
    if not bridge:
        assert np.all(last>=0)
        arrays.update(correct)
        arrays.update({'choices_'+k:a for k,a in output.items()})
        arrays['last']=last
        arrays['domain']=np.array([c['domain'] for c in gs])
        np.savez(here/(split+'.npz'),**arrays)
    save(split+'_check.json',info)
if __name__=='__main__':
    for split in ['bridge','pilot-d','test-d']:read_maps(split)
