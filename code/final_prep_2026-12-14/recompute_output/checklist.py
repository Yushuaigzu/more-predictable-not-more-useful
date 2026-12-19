"""按 F 编号从文件指纹表回读字节。只读核验，可选择一个或多个实验。"""
import argparse,subprocess,io,zipfile,csv,hashlib
from contextlib import ExitStack
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
ALF=Path('/home/user/.local/share/machine-idiolects/alfworld')
def digest(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()
def safe_path(name):
    p=(ROOT/name).resolve()
    assert p.is_relative_to(ROOT) or p.is_relative_to(ALF),p
    return p
def check(folder,selected=()):
    p=(OUT/folder).resolve()
    assert p.is_relative_to(OUT) and (p/'文件指纹.tsv').is_file()
    with (p/'文件指纹.tsv').open(encoding='utf-8-sig',newline='') as f:
        data=list(csv.DictReader(f,delimiter='\t'))
    chosen=set(selected)
    seen=set();archive={};members=0;count=0;failures=[]
    groups={}
    with ExitStack() as stack:
        for row in data:
            categories={v.partition('·')[0] for v in row['关联实验与用途'].split()}
            if not categories or (chosen and categories.isdisjoint(chosen)):continue
            name=row['相对路径或绝对外部路径']
            try:
                if name=='idiolects/analysis/power.R@6dba79a':
                    b=subprocess.check_output(['git','--no-pager','show','6dba79a:idiolects/analysis/power.R'],cwd=ROOT)
                    value=hashlib.sha256(b).hexdigest();size=len(b)
                elif '!' in name:
                    container,part=name.split('!',1)
                    if container not in archive:archive[container]=stack.enter_context(zipfile.ZipFile(safe_path(container)))
                    z=archive[container]
                    with z.open(part) as f:value=digest(f)
                    size=z.getinfo(part).file_size
                    members+=1
                else:
                    fp=safe_path(name)
                    with fp.open('rb') as f:value=digest(f)
                    size=fp.stat().st_size
                if value!=row['SHA256'] or size!=int(row['字节']):failures.append([row['编号'],name])
                for k in categories:groups.setdefault(k,[]).append(value+'  '+name)
            except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
                failures.append([row['编号'],name,str(exc)])
            seen.update(categories)
            count+=1
    import json
    fingerprints=json.loads((p/'文件组校验.json').read_text())
    unknown=chosen-seen
    if unknown:raise ValueError('没有这些实验编号 '+str(unknown))
    for k in chosen or seen:
        new=hashlib.sha256(('\n'.join(sorted(groups.get(k,[])))+'\n').encode()).hexdigest()
        if new!=fingerprints[k]:failures.append(['文件组',k])
    print('关联文件',count,'其中压缩包成员',members,'实验及通用组',len(chosen or seen),'错误',len(failures),flush=True)
    if failures:
        for f in failures[:12]:print(f)
        raise SystemExit(1)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',help='recompute_output下的报表相对路径，如 交付验证/报表')
    ap.add_argument('unit',nargs='*',help='空缺时核验所有关联材料，否则仅核验给定项，如 R02 R04')
    a=ap.parse_args()
    check(a.folder,a.unit)

