"""Static, offline text parsing only. No networks, weights, classifier or generation API."""
import base64,os
os.environ['TOKENIZERS_PARALLELISM']='false'
from records import base, r, v, jl, js, here, key, save
from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tiktoken import Encoding
import numpy as np
M=['M'+str(i+1) for i in range(6)]
def model_dir(m):
    return base/'idiolects/data/tokenizers'/m
def template(m):
    p=model_dir(m)
    config=js(p/'tokenizer_config.json')
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    text=env.from_string(config['chat_template'])
    def render(content,generation=False):
        return text.render(messages=[{'role':'user','content':content}],bos_token=config.get('bos_token',''),eos_token=config['eos_token'],add_generation_prompt=generation,enable_thinking=False)
    return render
def tokenizer(m):
    p=model_dir(m)
    if m=='M3':
        cfg=js(p/'tekken.json')
        n=cfg['config']['default_vocab_size']-cfg['config']['default_num_special_tokens']
        return Encoding('recorded-tekken-v3',pat_str=cfg['config']['pattern'],mergeable_ranks={base64.b64decode(t['token_bytes']):t['rank'] for t in cfg['vocab'][:n]},special_tokens={})
    return Tokenizer.from_file(str(p/'tokenizer.json'))
def note_count(m,docs):
    hdr='NOTES FROM EARLIER WORK ON THIS TASK:\n'
    tk=tokenizer(m)
    if m=='M3':
        h=tk.encode_ordinary(hdr)
        for d in docs:
            tok=tk.encode_ordinary(hdr+d)
            common=next((i for i,(x,y) in enumerate(zip(h,tok)) if x!=y),len(h))
            yield len(tok)-common-int(common!=len(h))
        return
    shell=template(m)('PLACEHOLDER')
    front,end=shell.split('PLACEHOLDER')
    start=len(front)+len(hdr)
    for d in docs:
        tok=tk.encode(front+hdr+d+end,add_special_tokens=False)
        yield sum(start<=a<b<=start+len(d) for a,b in tok.offsets)
def prompt_counts(m,prompts):
    tk=tokenizer(m)
    if m=='M3':
        # one BOS plus the two delimiters wrapping a single user turn in v3.
        for p in prompts:yield 3+len(tk.encode_ordinary(p))
    else:
        front,end=template(m)('PLACEHOLDER',True).split('PLACEHOLDER')
        for p in prompts:yield len(tk.encode(front+p+end,add_special_tokens=False).ids)
if __name__=='__main__':
    data=sorted((key(a)[:3],a['text']) for a in jl(r/'E4/summaries.jsonl') if not a['instance_id'].endswith('_abs'))
    docs=[x[1] for x in data]
    assert all(d.strip()==d and d for d in docs)
    arr=np.zeros((len(docs),6),dtype=int)
    for j,m in enumerate(M):
        arr[:,j]=list(note_count(m,docs))
        print(m,len(docs),arr[:,j].mean(),flush=True)
    assert np.all(arr>0)
    np.save(here/'篇级计分长度.npy',arr,allow_pickle=False)
