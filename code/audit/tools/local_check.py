"""项目外部输入与项目实存文件独立计数。只在本阶段目录中保存核对结果。"""
from pathlib import Path
import os,csv,sys,hashlib,stat,json,zipfile,subprocess,concurrent.futures,collections
WORK=Path(__file__).resolve().parents[1]
ROOT=WORK.parent
AUD=WORK/'核查'
TAB=ROOT/'final_prep_2026-12-14/recompute_output/交付验证/报表'
os.chdir(ROOT)
os.environ['GIT_OPTIONAL_LOCKS']='0'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readtsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def save(p,cols,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(cols)
        w.writerows(rows)
def git(*args):
    return subprocess.check_output(['git','--no-optional-locks','--no-pager',*args],cwd=ROOT)
def enumerate_tree():
    files={};dirs=[];special=[]
    def walk(path):
        for d in sorted(os.scandir(path),key=lambda e:e.name):
            p=Path(d.path)
            if p.parts[0]==WORK.name or d.name in ['.git','__pycache__']:continue
            if d.is_dir(follow_symlinks=False):
                dirs.append(p.as_posix())
                walk(p)
            elif d.is_file(follow_symlinks=False):
                st=d.stat(follow_symlinks=False)
                files[p.as_posix()]=(st.st_size,st.st_mtime_ns)
            else:special.append(str(p))
    walk('.')
    return files,dirs,special
def scan():
    (AUD/'git_HEAD.txt').write_bytes(git('rev-parse','HEAD'))
    (AUD/'git状态.txt').write_bytes(git('-c','core.quotepath=false','status','--porcelain=v1','-unormal'))
    (AUD/'git跟踪.txt').write_bytes(git('-c','core.quotepath=false','ls-files'))
    print('开始遍历',flush=True)
    files,dirs,special=enumerate_tree()
    print('目录',len(dirs),'文件',len(files),'字节',sum(x[0] for x in files.values()),'特殊',special,flush=True)
    save(AUD/'文件快照.tsv',['路径','字节','mtime_ns'],[(p,*v) for p,v in files.items()])
    (AUD/'目录清单.txt').write_text('\n'.join(dirs)+'\n')
    assert not special
    def digest(p):
        h=sha(p)
        st=Path(p).stat()
        assert (st.st_size,st.st_mtime_ns)==files[p],p
        return h
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        hashes=dict(zip(files,pool.map(digest,files)))
    save(AUD/'本地散列.tsv',['路径','字节','SHA256'],[(p,v[0],hashes[p]) for p,v in files.items()])
    print('本地已散列',len(hashes),flush=True)
    check()
def check():
    local={x['路径']:(int(x['字节']),x['SHA256']) for x in readtsv(AUD/'本地散列.tsv')}
    old=readtsv(TAB/'文件指纹.tsv')
    res=[]
    zips={}
    for row in old:
        n,p,b,h,label=row.values()
        if '!' in p:
            k,m=p.split('!',1)
            if k not in zips:zips[k]=zipfile.ZipFile(k)
            z=zips[k]
            with z.open(m) as f:obs=z.getinfo(m).file_size,hashlib.file_digest(f,'sha256').hexdigest()
            kind='归档成员'
        elif p.startswith('/'):
            obs=(Path(p).stat().st_size,sha(p)) if Path(p).is_file() else (None,None)
            kind='外部输入'
        elif '@' in p and p not in local:
            k,rev=p.rsplit('@',1);data=git('show',rev+':'+k)
            obs=(len(data),hashlib.sha256(data).hexdigest())
            kind='Git对象'
        else:
            obs=local.get(p,(None,None))
            kind='本地文件'
        status='一致' if obs==(int(b),h) else '缺失' if obs[0] is None else '不一致'
        res.append([n,p,kind,b,h,*obs,status,label])
    for z in zips.values():z.close()
    save(AUD/'原指纹核对.tsv',['文件编号','路径','类型','记录字节','记录SHA256','现有字节','现有SHA256','状态','原标注'],res)
    print(collections.Counter((r[2],r[7]) for r in res),flush=True)
    for row in res:
        if row[7]!='一致':print(row[:8],flush=True)
if __name__=='__main__':scan()
