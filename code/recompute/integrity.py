"""只读采集输入指纹。压缩包按压缩前的原始文件字节计 SHA-256，也保留外层包的 SHA-256。"""
from auditlib import *
def direct():
    data=registry()
    old=read(OLD/'integrity.json')['files']
    keep=set()
    for name,v in old.items():
        if '!' in name or name.endswith('@6dba79a'):
            continue
        if name in data.history and data.history[name]['方式']=='仅历史登记':
            r=data.history[name]
            assert r['方式']=='仅历史登记' and tuple(v)==nh(r)
            continue
        key='project/'+name
        assert data.source[name]==key,name
        keep.add((Path(name),data.path(key)))
    return sorted(keep)

def fingerprints():
    data=registry()
    old=read(OLD/'integrity.json')
    git_head=(AUDIT/'核查/git_HEAD.txt').read_text().strip()
    tree={r['路径']:r['HEAD对象'] for r in ts(AUDIT/'核查/Git基准树.tsv')}
    assert git_head==old['head'] and len(tree)==275
    for name,obj in old['blob'].items():
        assert tree[name]==obj,name
    for r in ts(AUDIT/'Git修改版依赖.tsv'):
        name=r['路径']
        if r['Git状态'] in ('M','??') and name in data.source:
            assert r['现文件SHA-256']==sha(data.path(data.source[name])),name
    historical={k:list(nh(r)) for k,r in data.history.items() if r['方式']=='仅历史登记'}
    assert len(historical)==71 and all(old['files'][k]==v for k,v in historical.items())
    hashes={};git_blob={};changes=[]
    paths=sorted(set(direct()))
    print('工作区与归档',len(paths),'份文件',flush=True)
    for i,(relative,p) in enumerate(paths):
        k=str(relative)
        assert p.is_file(),k
        size=p.stat().st_size
        hashes[k]=[size,sha(p)]
        assert tuple(hashes[k])==nh(data.record('project/'+k))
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
    for p in [P/'Supplement.zip',INPUTS/'raw/musique/official_data.zip']:
        with zipfile.ZipFile(p) as archive:
            for item in archive.infolist():
                if item.is_dir():continue
                if p.name=='official_data.zip' and item.filename not in ['data/musique_ans_v1.0_train.jsonl','data/musique_ans_v1.0_dev.jsonl']:continue
                with archive.open(item) as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                hashes[tag(p)+'!'+item.filename]=[item.file_size,digest]
    for fp in sorted(registry().path(k) for k in registry().files if k.startswith('project/archives/acl02-v2-') and k.endswith('/SHA256SUMS')):
        d=fp.parent
        for row in fp.read_text().splitlines():
            m=re.fullmatch(r'([\da-f]{64})\s+\*?(.+)',row.strip())
            if not m:continue
            name=tag(d/m[2])
            if name not in hashes:continue
            assert hashes[name][1]==m[1],name
            checks['v2_sums']+=1
    assert sha(SV)==(SV.parent/'server.zip.sha256').read_text().split()[0]
    assert sha(REFIT)==sha(V/'refit.json')
    pre=registry().read_bytes(POWER)
    hashes['idiolects/analysis/power.R@6dba79a']=[len(pre),sha(pre)]
    lock={split:read(V/split/'lock.json').get('git') for split in sorted(old['locks'])}
    assert len(lock)==8 and lock==old['locks']
    assert checks==old['checks']=={'server_manifest':2698,'metadata':1,'v2_sums':52}
    assert server['head']==old['v1'] and server['prereg']==old['prereg']
    assert changes==old['tracked_changes'] and git_blob==old['blob']
    assert set(hashes)==set(old['files'])-set(historical)
    different={k for k,v in hashes.items() if v!=old['files'][k]}
    assert different=={'final_prep_2026-12-14/实验结果记录.md','final_prep_2026-12-14/协调者裁定_2026-12-14.md'}
    assert changed==old['changed']
    # 原树被裁去的 71 项不冒充实物，另以旧指纹核对它们曾在 V1 的交集。
    skipped=Counter()
    for k,v in historical.items():
        key=tag(SV)+'!'+k
        if key in hashes:skipped['same' if hashes[key]==v else 'different']+=1
    assert mirror+skipped==old['mirror']
    bundles={}
    for key,tip in [('D01',server['head']),('D02','a1e3ed74486541cfe271c9c5075f5c169d849ac1')]:
        b=registry().read_bytes('vendor/git/'+key+'/history.bundle')
        header=b.split(b'\n\n',1)[0].decode().splitlines()
        assert header[0]=='# v2 git bundle' and tip+' refs/heads/master' in header
        assert 'e5e4c4b623c407d18826572da0bf7399a4c29089 refs/tags/prereg-v1' in header
        bundles[key]=dict(header=header,sha256=sha(b))

    print('归档校验',checks,'工作区历史对照',mirror,'索引条目',len(hashes),flush=True)
    print('已跟踪文件与 HEAD 有别',changes,flush=True)
    return dict(head=git_head,v1=server['head'],prereg=server['prereg'],locks=lock,
                checks=checks,mirror=mirror,changed=changed,tracked_changes=changes,blob=git_blob,files=hashes,history_only=historical,mirror_history_only=skipped,changed_docs=sorted(different),bundles=bundles)
if __name__=='__main__':save('integrity.json',fingerprints())

