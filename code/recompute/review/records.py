"""Independent checks of the cited source, with a second result from row-level reconstruction."""
import csv, json, re, zipfile, hashlib, sys
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from collections import Counter
from sample import sample
import os
from catalog import AUDIT, PACKAGE, CODE, FROZEN, PROJECT, OLD, registry, ts
from catalog import REPO, project_file, project_rel
from guard import runpath
audit_docs=FROZEN.parent
audit_root=audit_docs/'review_recompute'
base=PROJECT
parent=runpath(os.environ['RELEASE_NAME'])
here=Path(os.environ['REVIEW_SUBDIR']).resolve()
if here!=parent/'审查' or not here.is_dir():
    raise ValueError('审查输出必须在本批次内')
r=base/'idiolects/results'
v=r/'dialects_v2'
v1=base/'archives/acl02-v1-20261212-8bc86f2/server.zip'
from contextlib import contextmanager
import io
e16_path=r/'E16_R2/runs.jsonl'
e16_sha='439009ac479172cbaa799d6e71250e52d2d5b36f86463132233ce5f27f8f9a35'
@contextmanager
def read_verified(p):
    # 仅当 F1257 本地路径缺失时使用 F0373。初查两个对象均存在且逐字节相同。
    try:
        stream=p.open('rb',buffering=4194304)
    except FileNotFoundError:
        if p!=e16_path:raise
        name=p.relative_to(base).as_posix()
        with zipfile.ZipFile(v1) as pack:
            row=json.loads(pack.read('ARCHIVE_MANIFEST.json'))['files'][name]
            data=pack.read(name)
        if [len(data),hashlib.sha256(data).hexdigest()]!=row or row!=[49281005,e16_sha]:
            raise ValueError('F0373 与原先读取的 F1257 不同')
        stream=io.BytesIO(data)
        print('F1257 路径缺失，按已核验的 F0373 只读回放',file=sys.stderr)
    with stream:yield stream
def jl(p):
    with read_verified(p) as f:
        for line in f:
            yield json.loads(line)
@lru_cache(None)
def js(p):return json.loads(p.read_bytes())
def save(p,obj):
    with (here/p).open('x',encoding='utf8') as out:out.write(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
def csvdata(p):
    with p.open(buffering=4*1024*1024,newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def key(x):
    return x['task'],x['instance_id'],x.get('writer'),x.get('reader')
def take(s,keys):
    for k in re.findall(r'[^.\[\]]+',keys):
        s=s[int(k) if isinstance(s,list) else k]
    return s
def reference(ref):
    f,addr=ref.split('::')
    if '!' in f:
        pack,path=f.split('!')
        with zipfile.ZipFile(base/pack) as z:data=z.read(path)
    else:
        path=f
        if not addr.startswith('L') and path.endswith('.json'):
            return take(js(project_file(path)),addr)
        data=project_file(path).read_bytes()
    if re.fullmatch(r'L[0-9]+(-L?[0-9]+)?',addr):
        a,*b=map(int,re.findall('[0-9]+',addr))
        if path.endswith('.csv'):
            return list(csv.reader(data.decode('utf-8-sig').splitlines()))[a-1]
        return '\n'.join(data.decode().splitlines()[a-1:(b or [a])[0]])
    return take(json.loads(data),addr)
if __name__=='__main__':
    for ident,_,_,line,seq,val,src,h,text in sample():
        try:
            result=' / '.join(str(reference(q))[:125] for q in src.split(' | '))
        except Exception as e:result=repr(e)
        print(ident,line,val,result)
