"""只读采集输入指纹。压缩包按压缩前的原始文件字节计 SHA-256，也保留外层包的 SHA-256。"""
from auditlib import *
import subprocess
def git(*args):
    return subprocess.check_output(['git','--no-pager',*args],cwd=ROOT)
def direct():
    def walk(base,ext):
        for root,ds,fs in os.walk(base):
            ds[:]=[d for d in ds if d not in ('__pycache__','.git','.venv','.pytest_cache','figures')]
            for name in fs:
                p=Path(root)/name
                if p.suffix.lower() in ext:yield p
    yield from [REC,STORY,DOC/'协调者裁定_2026-12-14.md',DOC/'brief_codex_reconcile.md',
                ROOT/'02ACL_引用核对_2026-12-14.bib',LIB/'requirements.txt',LIB/'README.md']
    for d in ['analysis','configs','idiolects','manuscript','scripts','dialects_v2']:
        yield from walk(LIB/d,{'.py','.r','.json','.txt','.yaml','.md','.jinja'})
    yield from walk(ROOT/'docs',{'.md','.yaml','.json','.txt'})
    for p in sorted(RES.glob('E*')):
        if not p.is_dir():continue
        exts={'.json','.jsonl','.csv','.md','.yaml','.txt'}
        if p.name=='E0':exts.add('.sqlite')
        yield from walk(p,exts)
    for p in [RES/'cells',RES/'diagnostics',V,P]:
        yield from walk(p,{'.json','.jsonl','.csv','.txt','.md','.py','.r'})
    yield P/'Supplement.zip'
    for pattern in ['memory_audit.json','lme_oracle_audit.json','idle_pool/E0_serial_M[56]/status.json']:
        yield from (RES/'operations').glob(pattern)
    for task in ['longmemeval','musique']:
        yield from walk(LIB/'data/raw'/task,{'.json','.jsonl','.zip'})
    yield from walk(LIB/'data/instances',{'.json','.jsonl'})
    for m in M:
        yield from walk(LIB/'data/tokenizers'/m,{'.json','.txt','.jinja','.model'})
    yield from walk(ARC,{'.zip','.json','.md','.sha256','.py'})
def fingerprints():
    git_head=git('rev-parse','HEAD').decode().strip()
    tree={}
    for v in git('ls-tree','-r','-z','HEAD').split(b'\0'):
        if v:
            h,f=v.split(b'\t',1)
            tree[os.fsdecode(f)]=h.split()[2].decode()
    hashes={};git_blob={};changes=[]
    paths=sorted(set(direct()))
    print('工作区与归档',len(paths),'份文件',flush=True)
    for i,p in enumerate(paths):
        k=str(p.relative_to(ROOT))
        assert p.is_file(),k
        size=p.stat().st_size
        hashes[k]=[size,sha(p)]
        if k in tree:
            git_blob[k]=tree[k]
            gitsha=hashlib.sha1(('blob '+str(size)+'\0').encode())
            with p.open('rb') as f:
                while block:=f.read(1024*1024):gitsha.update(block)
            if gitsha.hexdigest()!=tree[k]:changes.append(k)
    server=read(SV.parent/'server-manifest.json')
    checks=Counter();mirror=Counter();changed=[]
    def tag(p):return str(p.relative_to(ROOT))
    with zipfile.ZipFile(SV) as archive:
        for item in archive.infolist():
            if item.is_dir():continue
            k=item.filename
            with archive.open(item) as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            data=[item.file_size,digest]
            if k in server['files']:
                assert server['files'][k]==data,k
                checks['server_manifest']+=1
            else:checks['metadata']+=1
            if k.startswith(('idiolects/','docs/','operations/idle_pool/E0_serial_')):
                hashes[tag(SV)+'!'+k]=data
                if k in hashes:
                    equal=hashes[k]==data
                    mirror['same' if equal else 'different']+=1
                    if not equal:changed.append(k)
    for p in [P/'Supplement.zip',LIB/'data/raw/musique/official_data.zip']:
        with zipfile.ZipFile(p) as archive:
            for item in archive.infolist():
                if item.is_dir():continue
                if p.name=='official_data.zip' and item.filename not in ['data/musique_ans_v1.0_train.jsonl','data/musique_ans_v1.0_dev.jsonl']:continue
                with archive.open(item) as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                hashes[tag(p)+'!'+item.filename]=[item.file_size,digest]
    for d in sorted(ARC.glob('acl02-v2-*')):
        fp=d/'SHA256SUMS'
        if not fp.exists():continue
        for row in fp.read_text().splitlines():
            m=re.fullmatch(r'([\da-f]{64})\s+\*?(.+)',row.strip())
            if not m:continue
            name=tag(d/m[2])
            if name not in hashes:continue
            assert hashes[name][1]==m[1],name
            checks['v2_sums']+=1
    assert sha(SV)==(SV.parent/'server.zip.sha256').read_text().split()[0]
    assert sha(REFIT)==sha(V/'refit.json')
    pre=git('show','6dba79a:idiolects/analysis/power.R')
    hashes['idiolects/analysis/power.R@6dba79a']=[len(pre),sha(pre)]
    lock={f.parent.name:read(f).get('git') for f in sorted(V.glob('*/lock.json'))}
    print('归档校验',checks,'工作区历史对照',mirror,'索引条目',len(hashes),flush=True)
    print('已跟踪文件与 HEAD 有别',changes,flush=True)
    return dict(head=git_head,v1=server['head'],prereg=server['prereg'],locks=lock,
                checks=checks,mirror=mirror,changed=changed,tracked_changes=changes,blob=git_blob,files=hashes)
if __name__=='__main__':save('integrity.json',fingerprints())

