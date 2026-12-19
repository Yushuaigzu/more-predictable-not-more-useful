"""Inspect direct file references, including line bounds, JSON addresses and archive members."""
from records import *
from sample import ref
from collections import defaultdict
from contextlib import contextmanager
import io,numpy as np
@contextmanager
def stream(path):
    if '!' in path:
        filename,member=path.split('!')
        with zipfile.ZipFile(base/filename) as z, z.open(member) as f:yield f
    else:
        with read_verified(base/path) as f:yield f
def process():
    out={};sources=defaultdict(lambda:defaultdict(list));errors=[]
    for name in ['方法记录','实验结果记录','覆盖对照表']:
        content=(audit_docs/(name+'.md')).read_text()
        cites=[]
        for i,line in enumerate(content.splitlines(),1):
            for k in ref.findall(line):
                path,key=k.split('::')
                sources[path][key].append((name,i))
                cites.append(k)
        assert len(cites)==content.count('[来源:')
        out[name]=dict(n=len(cites),unique=len(set(cites)))
    types=Counter()
    for path,groups in sources.items():
        typ=path.split('.')[-1];types[typ]+=1
        with stream(path) as f:
            if typ=='npz':
                with np.load(io.BytesIO(f.read()),allow_pickle=False) as z:
                    for key in groups:
                        if key not in z.files:errors.append((path,key,groups[key]))
                        else:assert z[key].shape==(240,6,6,4)
                continue
            if typ=='json':
                buf=f.read();doc=json.loads(buf);nl=len(buf.splitlines())
            else:nl=sum(1 for _ in f)
        for key,uses in groups.items():
            if re.fullmatch(r'L\d+(?:-L?\d+)?',key):
                nums=list(map(int,re.findall(r'\d+',key)))
                if not 0<nums[0]<=nums[-1]<=nl:errors.append((path,key,nl,uses[:4]))
            else:
                assert typ=='json'
                try:take(doc,key)
                except (KeyError,IndexError,TypeError,ValueError,AttributeError) as e:errors.append((path,key,str(e),uses[:4]))
    out.update(totals=dict(paths=len(sources),unique=sum(map(len,sources.values())),types=types),errors=errors)
    save('出处寻址.json',out)
    print(out['totals'],len(errors),errors[:8])
if __name__=='__main__':process()
