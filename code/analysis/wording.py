"""Non-ID tokens, a secondary sensitivity analysis. No score or outcome influences the mask."""
import re
from sources import G,RAW,HIST,OUT,MS,ARMS,rows,read,np
from graph_notes.scorer import jobs,tekken_bytes,checked_snapshot
from idiolects import config

def byte_map():
    # Inverse GPT-style byte-to-unicode mapping used by the ByteLevel decoders.
    standard=[*range(33,127),*range(161,173),*range(174,256)]
    missing=[i for i in range(256) if i not in standard]
    return {chr(c):b for c,b in zip(standard+list(range(256,256+len(missing))),standard+missing)}

def decoder(m):
    path=checked_snapshot(m)
    assert read(path/'VERIFIED.json')['revision']==config.models()[m]['revision']
    if m=='M3': return tekken_bytes()
    doc=read(path/'tokenizer.json')
    vocab={v:k for k,v in doc['model']['vocab'].items()}
    vocab.update({x['id']:x['content'] for x in doc['added_tokens']})
    if m=='M6':
        assert doc['decoder']['type']=='Sequence'
        def raw(s):
            if re.fullmatch(r'<0x[\dA-Fa-f]{2}>',s):
                return bytes([int(s[3:-1],16)])
            return s.replace('▁',' ').encode()
        return {i:raw(s) for i,s in vocab.items()}
    assert doc['decoder']['type']=='ByteLevel'
    bm=byte_map()
    return {i:bytes(bm[c] for c in s) for i,s in vocab.items() if all(c in bm for c in s)}

def mask(text,ids,vocab):
    # Drop every token overlapping an identifier, including fused prefix whitespace.
    # Use exact byte positions because a single Unicode character can be split across tokens.
    note=text.encode()
    pieces=[vocab[i] for i in ids]
    data=b''.join(pieces)
    index=note.find(data)
    assert index>=0 and note.rfind(data)==index,(note[:75],data[:75])
    omit=bytearray(len(note))
    for hit in re.finditer(rb'[A-Z][0-9]{2}',note):
        omit[hit.start():hit.end()]=b'111'
    keep=[]
    for s in pieces:
        end=index+len(s)
        keep.append(not any(omit[index:end]))
        index=end
    return keep,int(note!=data)

def build():
    cases=read(G/'cases.json')
    ix={c['uid']:k for k,c in enumerate(cases)}
    table=jobs(HIST)
    val=np.full((6,2,240,6,6),np.nan)
    counts=np.zeros_like(val,dtype=np.int16)
    seen=np.zeros_like(val,dtype=bool)
    boundary={}
    for reader,m in enumerate(MS):
        vocab=decoder(m)
        partial=0
        for r,job in zip(rows(RAW/f'A1_scores_{m}.jsonl'), table,strict=True):
            assert all(r[k]==v for k,v in job.fields(m).items())
            key=ARMS.index(job.arm),('N','R').index(job.context),ix[r['uid']],MS.index(job.writer),reader
            assert not seen[key]
            seen[key]=True
            keep,trimmed=mask(job.note,r['token_ids'],vocab)
            partial+=trimmed
            lp=[p for p,k in zip(r['logprobs'],keep,strict=True) if k]
            counts[key]=len(lp)
            if lp: val[key]=sum(lp)/len(lp)
        print(m,'boundary exclusions',partial,'zero remaining',int((counts[...,reader]==0).sum()),flush=True)
        boundary[m]=partial
    assert seen.all() and np.array_equal(np.isfinite(val),counts>0)
    assert (counts[0]>0).all()
    np.savez_compressed(OUT/'non_id.npz',score=val,count=counts,boundary=np.array(list(boundary.values())))
if __name__=='__main__':build()
