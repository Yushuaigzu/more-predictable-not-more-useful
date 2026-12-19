"""V1. Join on the full four-part key, never on row order. No fitting, generation or remote access."""
from records import *
from statcheck import *
import string,io
from scipy.stats import norm
def fmt(ms):
    return re.sub(r'\s+',' ',re.sub(r'\b(a|the|an)\b',' ',(ms or '').lower().translate(str.maketrans('','',string.punctuation)))).strip()
def matrix(dd,ids):
    return np.array([[[dd[*k,a,b] for b in names] for a in names] for k in ids],float)
def conf(a):
    m=np.array(a)
    return [np.trace(m)/m.sum(),np.mean(2*m.diagonal()/(m.sum(0)+m.sum(1))),m.diagonal()/m.sum(1)]
def orig():
    # Immutable split files. Require exact hash of the current rows vs the frozen archive.
    with zipfile.ZipFile(v1) as z:
        prereg=z.read('docs/prereg_v1.md')
        sets={}
        for task,split in itertools.product(tasks,['test','dev']):
            data=z.read(f'idiolects/data/instances/{task}/{split}.jsonl')
            assert hashlib.sha256(data).hexdigest().encode() in prereg
            rows=[json.loads(line) for line in io.BytesIO(data)]
            sets[task,split]={x['instance_id']:x for x in rows}
            assert len(sets[task,split])==len(rows)
            if split=='test':
                protocol=js(r/f'E4/protocol_{task}.json')
                assert hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==protocol['instance_hash']
        for f in ['E4/runs.jsonl','E4/summaries.jsonl','E12/xsur.jsonl']:
            with z.open('idiolects/results/'+f) as s, (r/f).open('rb') as cur:
                assert hashlib.file_digest(s,'sha256').digest()==hashlib.file_digest(cur,'sha256').digest()
    return sets
def main():
    ans={};checks={}
    sets=orig()
    alf,msq,lme=tasks
    def mainid(t,i):return t!=lme or not i.endswith('_abs')
    ids=sorted((t,i) for t in tasks for i in sets[t,'test'] if mainid(t,i))
    primary=set(ids)
    for split in ['dev','test']:
        for k,x in sets[lme,split].items():assert x['meta']['abstention']==k.endswith('_abs')
    expected={(t,i,w,b) for t in tasks for i in sets[t,'test'] for w in names for b in names}
    summaries={};xs={};ys={};errs=Counter();mismatch=0;steps=[];versions=Counter();lm_tokens=Counter()
    for row in jl(r/'E4/summaries.jsonl'):
        k=key(row)[:3];assert k not in summaries
        summaries[k]=row['text']
        assert row['sample']==0 and row['budget']=='medium' and row['budget_words']=={alf:120,msq:100,lme:300}[k[0]]
        assert row['n_words']==len(row['text'].split())<=int(1.1*row['budget_words'])
        versions[row['component_versions']['writer_version']]+=1
    for row in jl(r/'E12/xsur.jsonl'):
        k=key(row);assert k not in xs
        xs[k]=row['xsur']
        assert row['component_versions']['writer_version']=='c3_v4'
    for row in jl(r/'E4/runs.jsonl'):
        k=key(row);assert k not in ys and row['budget']=='medium' and row['condition']=='default' and row['sample']==0
        ys[k]=row['success'];t,i,w,b=k
        assert row['success'] in (0,1)
        if t==alf:
            if row['error']=='parse':errs[w,b]+=1
            if w==b:steps.append(row['steps'])
        if t==msq:
            golds=sets[t,'test'][i]['gold_answer']
            mismatch+=int((fmt(row['answer']) in set(map(fmt,golds)))!=bool(ys[k]))
        if t==lme:lm_tokens[row['meta']['judge']['max_tokens']]+=1
    assert xs.keys()==ys.keys()==expected and set(summaries)=={k[:3] for k in expected}
    assert all(sum(k[0]==t for k in primary)==n for t,n in zip(tasks,[300,400,282]))
    x,y=matrix(xs,ids),matrix(ys,ids)
    print('Joined rows',len(ys),y.shape,'MSQ EM differences',mismatch,flush=True)
    checks['raw']={'all':len(ys),'summaries':len(summaries),'writer':versions,'primary':len(ids),'cells':y.size,'msq_em_error':mismatch,
                   'parse_errors':sum(errs.values()),'parse_by_M4':[errs[m,'M4'] for m in names],'judge_max':lm_tokens}
    L=list(sets[lme,'test'].values());memwords=[sum(len(turn['content'].split()) for sess in a['history'] for turn in sess['turns']) for a in L]
    srclog=list(jl(r/'E1/source_log_alfworld.jsonl'))
    trn=list(a['won'] for a in jl(r/'E1/musique_source_train/source_episodes_train_S.jsonl'))
    checks['sample']={'alf_sources':len(srclog),'alf_wins':sum(a['won'] for a in srclog),'msq_trn':len(trn),'msq_win':sum(trn),
                      'msq_test':dict(Counter(a['meta']['source_split'] for a in sets[msq,'test'].values())),
                      'lme_words':[np.mean(memwords),np.std(memwords)],
                      'lme_chunk_primary':dict(Counter(len(a['meta']['memory_chunks']) for a in L if not a['meta']['abstention']))}
    ans.update({'R02.1':checks['sample']['msq_test']['train'],'R02.2':sum(len(a['meta']['memory_chunks'])==2 for a in L),
                'R02.3':len(srclog),'R02.4':sum(t==alf for t,i in ids),'R02.5':y.size,'R02.6':np.mean(memwords),'R02.7':sum(trn),
                'R02.8':sum(mainid(lme,i) for i in sets[lme,'dev']),'R15.2':np.mean(steps),
                'R16.1':sum(36 for a in L if not a['meta']['abstention'] and a['meta']['question_type']=='temporal-reasoning'),
                'R43.2':len(ys)})
    # Attribution, no model calls. Confusion counts are sufficient for accuracy and macro-F1, not bootstrap limits.
    text=[[summaries[*k,w] for w in names] for k in ids]
    keep=np.array([min(len(re.findall('[a-z]+',d.lower())) for d in grouptext)>=12 for grouptext in text])
    held=np.array([t for t,i in ids])
    mb=js(r/'E11/modernbert_cv_all.json')['reports']
    attr=js(v/'E1.json')['variants']
    checks['heldout']={t:{'n':sum(keep & (held==t)),**{variant:conf(m[t]['confusion']) for variant,m in attr.items()}} for t in tasks}
    ans.update({'R04.1':sum(t==alf for t,i,m in summaries),'R04.3':conf(mb['cv']['confusion'])[1],
                'R04.4':100/len(set(m for t,i,m in summaries)),'R04.7':100*js(r/'E11/attribution_by_condition.json')['musique|default|-|S|words|t0.0'],
                'R04.8':100*conf(mb['para_P2']['confusion'])[0],
                'R05.1':np.sum(keep&(held!=msq))*6,'R05.2':int(sum(~keep)),'R05.4':checks['heldout'][msq]['middle12'][1],
                'R05.5':checks['heldout'][lme]['middle12'][0]*100,'R05.6':len(ids),'R05.7':checks['heldout'][lme]['first12'][0]*100})
    nbytes=np.array([[len(d.encode()) for d in xx] for xx in text]);nwords=np.array([[len(d.split()) for d in xx] for xx in text])
    scored=np.load(here/'篇级计分长度.npy',allow_pickle=False).reshape(x.shape)
    assert np.allclose(scored.mean((0,1)),js(v/'normalizations.json')['mean_tokens'],rtol=0,atol=1e-12)
    checks['tokens']=scored.mean((0,1))
    scales={'token':x,'byte':x*scored/nbytes[:,:,None],'word':x*scored/nwords[:,:,None]}
    checks['scale']={};checks['transfer']={}
    groups=[group(*k) for k in ids]
    for label,a in scales.items():
        z=(a-a.mean((0,1)))/a.std((0,1),ddof=1)
        checks['scale'][label]=[delta(z).mean(),ranking(-z.mean(0)),ranking(-np.mean([z[held==t].mean(0) for t in tasks],axis=0))]
        ds={t:(a[held==t],y[held==t],np.array(groups)[held==t]) for t in tasks}
        est,predictor,rng=transfer(ds)
        checks['transfer'][label]=est
    tx,by,wo=[checks['transfer'][k] for k in scales]
    ans.update({'R08.1':by['equal'][2,1],'R08.2':tx['equal'][0,0],'R08.3':tx['equal'][2,2],'R08.4':wo['equal'][1,1],
                'R08.5':by['equal'][1,1],'R08.6':tx[lme][2,1],'R08.7':wo['equal'][0,1],'R08.8':tx[alf][0,2]})
    z=(x-x.mean((0,1)))/x.std((0,1),ddof=1)
    bytask={}
    for k,b in [(t,held==t) for t in tasks]+[('pooled',np.ones(len(ids),dtype=bool)),('R05_set',keep)]:
        nll,success=z[b].mean(0),y[b].mean(0)
        c=count(np.array(groups)[b]);dr=delta(z[b]);du=delta(y[b])
        p=perreader(nll)
        local=(x[b]-x[b].mean((0,1)))/x[b].std((0,1),ddof=1)
        bytask[k]=dict(n=len(du),cluster=len(set(np.array(groups)[b])),raw=ranking(-x[b].mean(0)),zrank=ranking(-nll),within=ranking(-local.mean(0)),yrank=ranking(success),
                       own=(nll<nll.diagonal()).sum(0)+1,lowest=nll.argmin(0)+1,adjusted=p,center=np.diag(nll-nll.mean(0)-nll.mean(1)[:,None]+nll.mean()),
                       nll_mean=dr.mean(),nll_ci=ci(means(c,dr)),nll_mat=nll,success_mat=success,success_ci=ci(means(c,du)),
                       success_t=stats(du),narrow=stats(du,.015)['tost'],nll_local=delta(local).mean(),by_reader=perreader(success),sr=success.mean())
    checks['historical']=bytask
    m=bytask['pooled']
    ans.update({'R06.1':bytask[msq]['zrank'][2],'R06.2':m['yrank'][0],'R06.3':m['own'][2],'R06.4':sum(m['adjusted']<0),
                'R06.5':m['own'][1],'R06.6':m['nll_mat'][0,0],'R06.7':bytask[msq]['raw'][0],'R06.8':nbytes[:,2].mean(),
                'R10.1':bytask[msq]['success_mat'][1,5]*100,'R10.3':m['success_mat'][4,5]*100,'R10.5':bytask[lme]['success_mat'][2,5]*100,
                'R10.6':bytask[alf]['success_t']['tost'],'R10.8':m['success_mat'][5,2]*100,'R35.8':len(ids)})
    # R10.2 用已登记的 V1 服务端 F0520。工作区同名文件只作历史登记。
    relative='idiolects/results/E4/musique_source_split_sensitivity.csv'
    filename=v1.relative_to(PACKAGE).as_posix()+'!'+relative
    registered=registry().record(filename)
    assert registered['原F编号']=='F0520'
    assert registered['SHA-256']==registry().history[relative]['SHA-256']
    raw=registry().read_bytes(filename)
    row=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))[2]
    assert row['term']=='self:is_train (interaction)' and (int(row['n_dev']),int(row['n_train']))==(92,308)
    ans['R10.2']=2*norm.sf(abs(float(row['beta'])/float(row['se'])))
    refit=js(v/'refit.json')
    assert (base/'archives/acl02-v2-refit-20261212/server-refit.json').read_bytes()==(v/'refit.json').read_bytes() or js(base/'archives/acl02-v2-refit-20261212/server-refit.json')==refit
    pvals=[float(x['value']) for x in refit['cells']['T09']['output'] if x['col']=='One-sided p']
    order=np.argsort(pvals)
    holm=np.minimum(1,np.maximum.accumulate(np.sort(pvals)*np.array([3,2,1])))[np.argsort(order)]
    ans['R10.7']=holm[1]
    checks['refit']={'one_sided_display':pvals,'passes_from_rounded':sum(holm<.05),'holm_exact':[float(refit['checks']['equivalence']['refit'][task]['primary_holm_p']) for task in tasks]}
    # R07: compare distances actually supplied to mediation, not the latest predictions.
    def dist(c):
        m=np.asarray(c);err=m/m.sum(1)[:,None];d=1-(err+err.T)/2
        np.fill_diagonal(d,0);return d
    arch=dist(js(r/'diagnostics/diagnostics.json')['section2']['e11_attribution']['modernbert_all_tasks']['confusion'])
    curr=dist(js(r/'E11/modernbert_confusion.json')['confusion'])
    d=csvdata(r/'E12/mediation_input.csv')
    assert all(abs(float(i['dist'])-arch[names.index(i['writer']),names.index(i['reader'])])<1e-10 for i in d)
    corr=np.corrcoef([float(i['dist']) for i in d],[float(i['self']) for i in d])[0,1]
    ans['R07.1']=1/(1-corr*corr)
    ans['R07.2']=np.sum(np.triu(abs(curr-arch)>1e-12,1))
    checks['R07']={'n':len(d),'diff':np.sum(abs(curr-arch)>1e-12)*len(ids),'vif':ans['R07.1']}
    # R09, R11, R14. E3 is a reference, not replicated six times per author.
    ref={(a['task'],a['instance_id'],a['condition'],a['reader']):a['success'] for a in jl(r/'E3/runs.jsonl')}
    bases={cond:np.array([[ref[t,i,cond,b] for b in names] for t,i in ids]) for cond in ['full','none']}
    ans['R09.1']=len({i for t,i,c,b in ref if t==lme and mainid(t,i)})
    ans['R09.2']=100*np.mean([u for (t,i,c,b),u in ref.items() if t==lme and not mainid(t,i) and c=='full'])
    sub=(held==alf)&(bases['full'].sum(1)!=bases['none'].sum(1))
    ans['R11.2']=100*delta(y[sub]).mean()
    ix=np.arange(6)!=4
    subdelta=delta(y[held==alf][:,ix][:,:,ix],family[ix])
    ans['R11.1']=100*ci(means(count(range(len(subdelta))),subdelta))[1]
    ans['R14.2']=100*np.mean([bases['full'][held==t,5].mean() for t in tasks])
    checks['R09']={t:{k:a[held==t].mean(0) for k,a in bases.items()} for t in tasks}
    checks['R11']={'n':sub.sum(),'positive':np.sum((held==alf)&(bases['full'].sum(1)>bases['none'].sum(1)))}
    np.savez(here/'history_matrices.npz',x=x,y=y,gs=groups,tasks=held,ids=[i for _,i in ids],keep=keep,**bases)
    save('历史核查.json',checks);save('H.json',ans)
    print(ans)
if __name__=='__main__':main()
