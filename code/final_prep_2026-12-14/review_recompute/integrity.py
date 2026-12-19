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
    records=table(bundle/'文件指纹.tsv');errors=[];n=Counter();files={};sizes=0
    assert len(set(x[0] for x in records))==len(records)
    try:
        for idx,(k,path,z,s,_) in enumerate(records,1):
            file,_,member=path.partition('!');f=(base/file).resolve()
            assert f.is_relative_to(base) or f.is_relative_to(Path('/home/user/.local/share/machine-idiolects/alfworld')) and f.name=='game.tw-pddl'
            try:
                if file=='idiolects/analysis/power.R@6dba79a':
                    buf=subprocess.check_output(['git','-C',str(base),'show','6dba79a:idiolects/analysis/power.R'])
                    size,dig=len(buf),sha(buf)
                elif member:
                    if f not in files:files[f]=zipfile.ZipFile(f)
                    with files[f].open(member) as g:dig=sha_stream(g)
                    size=files[f].getinfo(member).file_size
                elif f==e16_path:
                    # types 计索引中的路径类别。文件的实际可访问性在回放日志及报告里单列。
                    with read_verified(f) as g:
                        dig=sha_stream(g);size=g.tell()
                else:
                    size=f.stat().st_size;dig=sha_file(f)
                if (int(z),s)!=(size,dig):errors.append([k,path,size,dig])
                sizes+=size;n['member' if member else 'git' if file.endswith('@6dba79a') else 'actual']+=1
            except Exception as e:errors.append([k,path,str(e)])
            if idx%1000==0:print('fingerprints',idx,flush=True)
    finally:
        for z in files.values():z.close()
    return dict(total=len(records),types=n,size_counted=sizes,errors=errors)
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
        if k.endswith('.md'):assert s==sha_file(home/k)
    cov=(home/'覆盖对照表.md').read_text().splitlines()
    inv=(home/'实验清单_独立盘点.md').read_text().splitlines()
    exp=(home/'实验结果记录.md').read_text().splitlines()
    typ={re.match(r'\| \[(R\d\d)\]',s)[1]:s.split('|')[-2].strip() for s in exp[22:70]}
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
    return dict(main=main,splits={a+'/'+b:n for (a,b),n in stats.items()},deviations=difs,
                bundle=checks,intersection_diagnostic=intersect,inventory=len(cov[55:323]),index_issues=index_issues,
                coverage_counts=targets,represented=sorted(recs),formerly_main=heads)
def timestamp(t):return datetime.fromtimestamp(t,tz=timezone.utc).isoformat()
def archive_check():
    out={}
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
                if not any((base/p).exists() and sha_file(base/p)==s for p in opts):current.append(name)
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
                    if not p.is_file() or dig!=sha_file(p):
                        if m.filename=='deployments.json' and p.is_file():
                            x=json.loads(z.read(m));y=js(p).copy()
                            times=[x.pop('checked_at'),y.pop('checked_at')]
                            if x==y:
                                time_only[m.filename]=times
                                continue
                        bad.append(m.filename)
            assert len(manifest)==num
        first=min([js(p)['started_ns'] for p in (folder/'checks').glob('*.json')])/1.e9
        out[split]=dict(n=lock['n'],git=lock['git'],protocol_inputs=len(proto['inputs']),scoring_files=nn,union=len(files),frozen_mismatch=issue,
                        current_mismatch=current,records=num,record_mismatch=bad,timestamp_only=time_only,manifest_mismatch=wrong,locked=timestamp(lock['locked_at']),first=timestamp(first),elapsed=first-lock['locked_at'])
        print(split,issue,current,len(bad),flush=True)
    return out
def main():
    a=scope();save('材料覆盖.json',a);print(str(a)[:1000],flush=True)
    z=fingerprints();save('文件复核.json',z);print(str(z)[:300],flush=True)
    q=archive_check();save('锁定与快照.json',q)
if __name__=='__main__':main()
