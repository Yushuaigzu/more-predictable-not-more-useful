"""本地复算公共设置。仅写本文件所在目录。"""
import os, sys, json, hashlib, csv, io, re, tempfile, pathlib, zipfile, math
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache
OUT=Path(__file__).resolve().parent
DOC=OUT.parent
ROOT=DOC.parent
LIB=ROOT/'idiolects'
RES=LIB/'results'
V=RES/'dialects_v2'
P=RES/'paper'
ARC=ROOT/'archives'
SV=ARC/'acl02-v1-20261212-8bc86f2'/'server.zip'
REFIT=ARC/'acl02-v2-refit-20261212'/'server-refit.json'
REC=DOC/'实验结果记录.md'
STORY=ROOT/'02ACL_新故事_摘要与引言_2026-12-14.md'
CALC=(OUT/os.environ.get("RECONCILE_RUN","计算")).resolve()
assert CALC!=OUT and CALC.is_relative_to(OUT)
CALC.mkdir(exist_ok=True,parents=True)
sys.dont_write_bytecode=True
sys.path.insert(0,str(LIB))
os.environ.update(TMPDIR=str(CALC),TMP=str(CALC),TEMP=str(CALC),PYTHONDONTWRITEBYTECODE='1',
                  MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1',R_DATATABLE_NUM_THREADS='1',RAYON_NUM_THREADS='1',
                  TOKENIZERS_PARALLELISM='false',USE_TORCH='0',USE_TF='0',USE_FLAX='0',
                  HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',
                  CUDA_VISIBLE_DEVICES='',GIT_OPTIONAL_LOCKS='0',XDG_CACHE_HOME=str(CALC/'cache'),
                  HF_HOME=str(CALC/'cache/hf'),MPLCONFIGDIR=str(CALC/'cache/mpl'))
for env in ['IDIOLECTS_RESULTS','IDIOLECTS_MODEL_RUNTIME','IDIOLECTS_DATA']: os.environ.pop(env,None)
tempfile.tempdir=str(CALC)
def protect(action, args):
    if action in {'socket.connect','socket.getaddrinfo','socket.sendto','socket.bind'}:
        raise PermissionError('禁止联网 '+action)
    if action=='open':
        p,mode,flags=args
        if isinstance(p,(str,bytes,Path)) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            path=Path(os.fsdecode(p)).resolve()
            if path!=Path(os.devnull) and not path.is_relative_to(OUT): raise PermissionError(str(path))
    elif action in {'os.remove','os.mkdir','os.rmdir','os.rename','os.link','os.symlink'}:
        for p in args[:2 if action in {'os.rename','os.link','os.symlink'} else 1]:
            if not Path(os.fsdecode(p)).resolve().is_relative_to(OUT):raise PermissionError(str(p))
sys.addaudithook(protect)
import numpy as np
TASKS=['alfworld','musique','longmemeval']
TS=TASKS+['pooled']
M=['M'+str(k) for k in range(1,7)]
def native(x):
    if isinstance(x,(np.ndarray,np.generic)):return x.tolist()
    if isinstance(x,(Path,)):return str(x)
    if isinstance(x,(set,)):return sorted(x)
    raise TypeError(type(x))
def save(name,d):
    f=CALC/name
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x',encoding='utf8') as w:json.dump(d,w,ensure_ascii=False,indent=1,allow_nan=False,default=native)
    print('已写入',f.relative_to(OUT),flush=True)
def read(p):
    with Path(p).open(encoding='utf8') as f:return json.load(f)
def rows(p):
    with Path(p).open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def table(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    if isinstance(p,bytes):return hashlib.sha256(p).hexdigest()
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def same(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
def cmp_tree(a,b,key='',tol=1e-9):
    """返回超过绝对容差的叶子。适用于带混合数值和诊断文本的输出。"""
    if isinstance(a,(np.ndarray,np.generic)):a=a.tolist()
    if isinstance(b,(np.ndarray,np.generic)):b=b.tolist()
    if isinstance(a,dict) and isinstance(b,dict):
        for k in sorted(set(a)|set(b)):
            if k not in a or k not in b:yield (key+'.'+k, '存在' if k in a else '无', '存在' if k in b else '无')
            else:yield from cmp_tree(a[k],b[k],key+'.'+k,tol)
    elif isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)) and len(a)==len(b):
        for i,(x,y) in enumerate(zip(a,b)):yield from cmp_tree(x,y,f'{key}[{i}]',tol)
    elif isinstance(a,(float,int)) and isinstance(b,(float,int)) and abs(a-b)<=tol:pass
    elif a!=b:yield (key,a,b)
def peek(x,key):
    if key=='':return x
    for k in re.split(r'\.|\[|\]',key):
        if k:x=x[int(k)] if isinstance(x,(list,tuple,np.ndarray)) else x[k]
    return x
def get_tokens():
    # 只读分词词表。无权重、无远程 tokenizer 回退。
    from idiolects.tokenization import NativeMistral
    from transformers import AutoTokenizer
    ans={}
    for m in M:
        src=LIB/'data/tokenizers'/m
        assert src.is_dir()
        ans[m]=NativeMistral(src/'tekken.json') if m=='M3' else AutoTokenizer.from_pretrained(str(src),local_files_only=True,trust_remote_code=False)
    return ans
