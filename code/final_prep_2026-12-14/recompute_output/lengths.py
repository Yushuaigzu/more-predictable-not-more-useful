"""R02、R06、R08、R39 的离线分词。读取本地词表和对话模板，不载入任何权重。"""
from auditlib import *
from dialects_v2 import audit, legacy, normalizations as norm, order, order_verify, design
from scripts import compute_paper_diagnostics as diag
from idiolects import config,textutil
from idiolects.tasks.longmemeval import render_session
import pandas as pd
def length(t,m,prompt):
    return len(t[m].apply_chat_template([dict(role='user',content=prompt)],tokenize=True,
               add_generation_prompt=True,**(config.models()[m].get('chat_kwargs') or {})))
def lengths(t):
    root=V/'order'
    cases=read(root/'cases.json')
    mat=np.empty((len(cases),6,6,4),int)
    raw={m:read(root/f'read_{m}.json')['rows'] for m in M}
    for i,c in enumerate(cases):
        jobs=list(order.jobs(c))
        for j,link in enumerate(order.LINKS):
            order_verify.verify_notes(c,link,order.displays(c,link))
        for k,(uid,arm,link,prompt) in enumerate(jobs):
            for j,m in enumerate(M):
                row=raw[m][26*i+k]
                assert (row['uid'],row['condition'],row['writer'],row['prompt_sha256'])==(uid,arm,link,design.digest(prompt))
                if k>=2:mat[i,j,int(link),order.MODES.index(arm)]=length(t,m,prompt)
    gap=np.ptp(mat[:,:,:,:3],axis=-1)
    match=gap==0
    observed=dict(token_matched=int(match.sum()),comparisons=match.size,matched_by_reader=match.sum((0,2)).tolist(),
                  token_gap_max=int(gap.max()),prompt_token_mean={k:mat[:,:,:,j].mean((0,2)).tolist() for j,k in enumerate(order.MODES)})
    frozen=read(root/'independent.json')
    print('顺序分词核对',observed,list(cmp_tree(observed,{k:frozen[k] for k in observed})),flush=True)
    save('order_length.json',observed)
def lme(t,z):
    info={}
    template=config.prompt('reader_lme_full')
    for split in ['dev','test']:
        data=audit.cases(z,'longmemeval',split)
        maxima={m:0 for m in M}
        hist=Counter()
        for row in data:
            meta=row['meta']
            hist[str(len(meta['memory_chunks']))]+=1
            rendered='\n\n'.join(render_session(s,index=i) for i,s in enumerate(row['history'],1))
            full=template.format(prefix=rendered,question_date=meta['question_date'],question=meta['question'])
            for m in M:maxima[m]=max(maxima[m],length(t,m,full))
        info[split]=dict(chunk_counts=hist,max_full_tokens_by_model=maxima,
            max_full=max(maxima.values()),n_instances=len(data),n_primary_qa=sum(not x['instance_id'].endswith('_abs') for x in data),
            n_abstention=sum(x['instance_id'].endswith('_abs') for x in data))
        print(split,info[split],flush=True)
    save('lme_length.json',info)
def spans(t,z):
    notes={(s['task'],s['instance_id'],s['writer']):s['text'] for s in audit.rows(z,'E4/summaries.jsonl') if audit.primary(s['task'],s['instance_id'])}
    ids=sorted({k[:2] for k in notes})
    nll=legacy.records(z,'E12/xsur.jsonl',column='xsur')
    outcome=legacy.records(z,'E4/runs.jsonl')
    assert len(notes)==len(ids)*6 and set(nll)==set(outcome)
    xs=legacy.matrix(nll,ids)
    ys=legacy.matrix(outcome,ids)
    words,byte_len=[np.zeros(xs.shape[:2],int) for _ in range(2)]
    counts=np.empty(xs.shape,int)
    for i,k in enumerate(ids):
        if i%200==0:print('正文计分跨度',i,flush=True)
        for j,w in enumerate(M):
            doc=notes[(*k,w)]
            byte_len[i,j]=len(doc.encode())
            words[i,j]=textutil.count_words(doc)
            for a,r in enumerate(M):counts[i,j,a]=diag._count_scored_tokens(t[r],r,doc)
    scales=norm.scale(xs,counts,byte_len,words)
    values={key:norm.analyze(ids,x,ys) for key,x in scales.items()}
    report=dict(n=counts.size,notes=len(notes),mean_tokens=counts.mean((0,1)),results=values)
    archived=read(V/'normalizations.json')
    print('归一化超差',list(cmp_tree(report,{k:archived[k] for k in report})),flush=True)
    save('normalizations.json',report)
    df=pd.DataFrame([(task,i,w,r) for task,i in ids for w in M for r in M],columns=['task','instance_id','writer','reader'])
    out=dict(n_xsur_total_rows=len(nll),n_xsur_primary_rows=counts.size,mean_scored_tokens_by_reader=dict(zip(M,counts.mean((0,1)))),
             mean_bytes_by_writer=dict(zip(M,byte_len.mean(0))))
    for field,x in zip(['token_nll','utf8_byte_nll','word_nll'],scales.values()):
        df['x']=x.ravel()
        out[field]=diag._xsur_matrix_metrics(df,'x')
    out['utf8_byte_per_task_z_check']={k:dict(dself=v['cell_fit_dself'],perm_p_neg_Z=v['perm_p_neg_Z']) for k,v in out['utf8_byte_nll']['per_task_z'].items()}
    save('section2.json',out)
if __name__=='__main__':
    t=get_tokens()
    if len(sys.argv)==1 or 'order' in sys.argv:lengths(t)
    with audit.snapshot() as z:
        if len(sys.argv)==1 or 'spans' in sys.argv:spans(t,z)
        if len(sys.argv)==1 or 'lme' in sys.argv:lme(t,z)
