"""An independent byte check of the read-only delivery, table scopes and frozen code. Run last."""
from records import *
from sample import body
from pathlib import PurePosixPath
from collections import defaultdict
from datetime import datetime,timezone
import io, subprocess
home=audit_docs
bundle=home/'recompute_output/交付验证/报表'
def sha(x):return hashlib.sha256(x).hexdigest()
def sha_stream(fp):
    dg=hashlib.sha256()
    while block:=fp.read(4194304):dg.update(block)
    return dg.hexdigest()
def sha_file(p):
    with read_verified(p) as f:return sha_stream(f)
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f,delimiter='\t'))[1:]
def fingerprints():
    reg=registry()
    checked=reg.old_files()
    status=Counter()
    errors=[]
    actual_bytes=0
    for k,path,size,dig,kind,pos,cur in checked:
        status[kind]+=1
        if kind=='已实校':
            row=reg.record(pos)
            assert dig==row['SHA-256'] and int(size)==int(row['字节数'])
            actual_bytes+=size
    stamp=js(parent/'清单核验.json')
    assert stamp['manifest']==reg.digest and stamp['original']==status
    assert len(checked)==3450 and status=={'已实校':3378,'仅历史登记':71,'旧稿缺版':1}
    return dict(total=len(checked),types=status,size_counted=actual_bytes,errors=errors)
def scope():
    data=list(jl(bundle/'逐项数字.jsonl'))
    byid={x['uid']:x for x in data}
    assert len(data)==len(byid)
    stats=Counter((x['section'],x['status']) for x in data)
    main=Counter(x['status'] for x in data if not x.get('aux'))
    difs=Counter(x['cause'] for x in data if x['rid']>0 and x['status']=='不一致')
    intersect=[]
    for code,label,pool,l,j,val,src,_,row in sample():
        s=f'{code[:3]}.L{l}.{j}'
        if s not in byid:intersect.append([code,s,'no_id']);continue
        x=byid[s]
        if x['status']!='一致' or x['shown']!=val:intersect.append([code,s,x['status'],x['shown'],val])
    checks={}
    for row in (bundle/'SHA256SUMS').read_text().splitlines():
        s,k=row.split(None,1);checks[k]=s==sha_file(bundle/k)
        if k.endswith('.md'):
            # 增修对账表只在尾部追加，旧版逐字节校验；新全文另核对现行版本签名。
            size=(bundle/k).stat().st_size
            assert s==sha((home/k).read_bytes()[:size])
    assert all(checks.values())
    cov=(home/'覆盖对照表.md').read_text().splitlines()
    inv=(home/'实验清单_独立盘点.md').read_text().splitlines()
    exp=(home/'实验结果记录.md').read_text().splitlines()
    current={re.match(r'\| \[(R\d\d)\]',s)[1]:s.split('|')[-2].strip()[:2] for s in exp[22:70]}
    typ={f'R{int(k):02}':v for k,v in js(OLD/'scope.json')['section'].items()}
    assert set(current)==set(typ) and {k for k,v in current.items() if v=='正文'}==body|{'R09','R11','R29','R31','R34','R37'}
    assert len(typ)==48 and {k for k,v in typ.items() if v=='正文'}==body
    assert set(re.findall(r'<a id="(R\d\d)">','\n'.join(exp)))==set(typ)
    assert set(re.findall(r'<a id="(U\d\d)">','\n'.join(exp)))=={f'U{i:02}' for i in range(1,21)}
    targets=Counter();index_issues=[];recs=set();heads=[]
    for i,row in enumerate(cov[55:323],1):
        idx,name,state,recommend,handling,ref,level,limits=[x.strip() for x in row.strip('|').split('|')]
        assert int(idx)==i
        loc=int(re.search(r'实验清单_独立盘点.md::L(\d+)',name)[1])
        if not inv[loc-1].startswith('| **'+idx+'**'):index_issues.append([idx,'source',loc])
        primary=re.findall(r'\[(R\d\d)\]',ref)
        if primary:
            recs.update(primary)
            if typ[primary[0]]!=level:index_issues.append([idx,'position',level,typ[primary[0]]])
        if recommend=='正文' and level!='正文':heads.append([idx,primary])
        targets[recommend+'/'+handling+'/'+level]+=1
    assert not index_issues and len(recs)==48
    return dict(main=main,splits={a+'/'+b:n for (a,b),n in stats.items()},deviations=difs,
                bundle=checks,intersection_diagnostic=intersect,inventory=len(cov[55:323]),index_issues=index_issues,
                coverage_counts=targets,represented=sorted(recs),formerly_main=heads)
def timestamp(t):return datetime.fromtimestamp(t,tz=timezone.utc).isoformat()
def archive_check():
    out={}
    history={}
    reg=registry()
    for split in ['pilot-c','pilot-d','test-d','notation','order']:
        folder=v/split;arch=base/f'archives/acl02-v2-{split}'
        lock=js(folder/'lock.json');proto=js(folder/'protocol.json')
        assert proto['protocol']==lock['protocol']==sha(json.dumps({k:x for k,x in proto.items() if k!='protocol'},sort_keys=True,separators=(',',':')).encode())
        assert proto['design']['sha256']==sha(json.dumps(js(folder/'cases.json'),sort_keys=True,separators=(',',':')).encode())
        files=proto['inputs'].copy()
        a=folder/'analysis_lock.json';nn=0
        if a.exists():
            a=js(a);nn=len(a['sha256']);assert a['protocol']==lock['protocol']
            if split=='test-d':assert a['git']==lock['git'] and a['sha256']==js(folder/'score.json')['analysis']
            files.update(a['sha256'])
        issue=[];current=[]
        with zipfile.ZipFile(arch/'frozen-code.zip') as z:
            for name,s in files.items():
                opts=[p for p in z.namelist() if p.endswith('/'+name)]
                if not any(sha(z.read(p))==s for p in opts):issue.append([name,opts])
                if not any('project/'+p in reg.files and project_file(p).exists() and sha_file(project_file(p))==s for p in opts):current.append(name)
        bad=[];num=0;time_only={};wrong=[]
        with zipfile.ZipFile(arch/'records.zip') as z:
            manifest=json.loads(z.read('SHA256.json'))
            for m in z.infolist():
                if m.is_dir() or m.filename=='SHA256.json':continue
                num+=1
                p=folder/m.filename
                with z.open(m) as f:
                    dig=sha_stream(f)
                    if dig!=manifest.get(m.filename):wrong.append(m.filename)
                    local=p.relative_to(base).as_posix()
                    if local in reg.history:
                        # 两个对应工作区原路径仅登记历史指纹。压缩包成员仍按真实字节及包内签名双重核验。
                        old=reg.history[local]
                        packed=(arch/'records.zip').relative_to(PACKAGE).as_posix()+'!'+m.filename
                        assert old['方式']=='仅历史登记' and 'project/'+local not in reg.files
                        assert int(old['字节数'])==m.file_size and old['SHA-256']==dig==reg.record(packed)['SHA-256']==manifest[m.filename]
                        history[local]=dict(status=old['方式'],member=packed,size=m.file_size,member_sha256=dig)
                        continue
                    if not p.is_file() or dig!=sha_file(p):
                        if m.filename=='deployments.json' and p.is_file():
                            x=json.loads(z.read(m));y=js(p).copy()
                            times=[x.pop('checked_at'),y.pop('checked_at')]
                            if x==y:
                                time_only[m.filename]=times
                                continue
                        bad.append(m.filename)
            assert len(manifest)==num
        prefix=(folder/'checks').relative_to(PACKAGE).as_posix()+'/'
        checks=[reg.path(p) for p in reg.files if p.startswith(prefix) and '/' not in p[len(prefix):] and p.endswith('.json')]
        first=min(js(p)['started_ns'] for p in checks)/1.e9
        out[split]=dict(n=lock['n'],git=lock['git'],protocol_inputs=len(proto['inputs']),scoring_files=nn,union=len(files),frozen_mismatch=issue,
                        current_mismatch=current,records=num,record_mismatch=bad,timestamp_only=time_only,manifest_mismatch=wrong,locked=timestamp(lock['locked_at']),first=timestamp(first),elapsed=first-lock['locked_at'])
        print(split,issue,current,len(bad),flush=True)
    assert set(history)=={'idiolects/results/dialects_v2/notation/cache_audit.json',
                          'idiolects/results/dialects_v2/pilot-c/queue_status.json'}
    save('快照历史指纹对照.json',history)
    return out
def main():
    a=scope();save('材料覆盖.json',a);print(str(a)[:1000],flush=True)
    z=fingerprints();save('文件复核.json',z);print(str(z)[:300],flush=True)
    q=archive_check();save('锁定与快照.json',q)
if __name__=='__main__':main()
