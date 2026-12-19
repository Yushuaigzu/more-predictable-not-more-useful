"""逐件核对报表的 N 编号、SHA-256、成员、数值路径和按单元归集的摘要。"""
import hashlib,json,re
from collections import Counter,defaultdict
from phase4 import MATCHES, ORIGINAL, FITS
from pathlib import Path
from catalog import REPO,RUNS,area_name,valid,regular,nh,sha256,ts,registry

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def sealed(folder):
    seals={}
    for line in (folder/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        digest,name=line.split('  ',1)
        assert len(valid(name).parts)==1 and name not in seals and re.fullmatch('[a-f0-9]{64}',digest)
        p=folder/name
        regular(p)
        assert digest==sha256(p),p
        seals[name]=digest
    expected={p.name for p in folder.iterdir() if p.is_file() and p.name!='SHA256SUMS'}
    assert set(seals)==expected and expected
    return len(seals)

def expand(cell):
    assert cell and cell!='—'
    for group in cell.split('、'):
        a,sep,b=group.partition('–')
        assert re.fullmatch(r'N[0-9]{4,5}',a)
        if not sep:yield a
        else:
            assert re.fullmatch(r'N[0-9]{4,5}',b) and int(b[1:])>int(a[1:])
            for i in range(int(a[1:]),int(b[1:])+1):yield f'N{i:04}'

def check_report(batch,version,selected=()):
    reg=registry()
    assert version in ('现稿','旧口径')
    target=batch/'报表'/version
    numbers=ts(target/'数字对账.tsv')
    paths=ts(target/'数字文件.tsv')
    summed=read(target/'核对统计.json')
    catalog=ts(target/'文件指纹.tsv')
    linked=ts(target/'实验文件.tsv')
    reported=read(target/'文件组校验.json')
    names={}
    fingerprints={}
    kinds=Counter()
    groups=defaultdict(set)
    covered=defaultdict(set)
    for n,r in enumerate(catalog,1):
        code,name=r['编号'],r['包内路径']
        assert code==f'N{n:04}' and code not in names and name not in fingerprints
        names[code]=name
        if name.startswith('runs/'):
            path=RUNS/valid(name).relative_to('runs')
            assert path.is_relative_to(batch) and not path.is_relative_to(batch/'报表')
            expected=regular(path),sha256(path)
            kinds['本批产物']+=1
        else:
            expected=nh(reg.record(name))
            kinds['归档成员' if '!' in name else '包内实物']+=1
        assert expected==(int(r['字节']),r['SHA256']),(name,expected)
        fingerprints[name]=expected[1]
        for category in r['关联实验与用途'].split():
            unit,_,use=category.partition('·')
            assert unit and use and unit in reported,(unit,use)
            groups[unit].add(name)
    for r in linked:
        u,code,name=r['单元'],r['文件编号'],r['路径']
        assert names[code]==name and fingerprints[name]==r['SHA256'] and name in groups[u]
        covered[u].add(name)
    assert set(groups)==set(covered)==set(reported)
    assert len(groups)==(51 if version=='旧口径' else 50)
    assert set(selected)<=set(groups),(set(selected)-set(groups))
    for unit in sorted(groups):
        assert covered[unit]==groups[unit]
        content='\n'.join(sorted(fingerprints[p]+'  '+p for p in groups[unit]))+'\n'
        assert hashlib.sha256(content.encode()).hexdigest()==reported[unit],unit
    assert len(paths)==len(numbers)==(5311 if version=='旧口径' else 5360)
    seen=set();status=Counter()
    with (target/'逐项数字.jsonl').open(encoding='utf8') as f:
        for q,r,t in zip(map(json.loads,f),paths,numbers,strict=True):
            uid=q['uid']
            assert uid not in seen and uid==r['数值编号']==t['编号']
            assert (q['section'],q['shown'],q['calc'],q['status'])==(t['计数范围'],t['稿面显示'],t['复算原值'],t['判定'])
            for part,label in [('result','结果文件与附加凭据'),('script','生成与核验脚本'),('up','直接上游'),('reproduction','recompute_output')]:
                files=[names[code] for code in expand(r[label])]
                assert len(files)==len(set(files))==len(q['paths'][part])
                assert set(files)==set(q['paths'][part]),(uid,label)
            seen.add(uid)
            if q['section']!='旁证':status[q['status']]+=1
    if version=='旧口径':
        assert status=={'一致':5251,'不一致':31,'未复算':5}
    else:
        evidence=read(batch/'原环境核验.json')['values']
        assert {q['position'] for q in evidence.values()}==set(FITS)
        assert len(evidence)==22
        expected=Counter({'一致':5360-len(evidence)})
        for entry in evidence.values():
            s=('不一致' if not entry['server_exact'] else '一致' if entry['local_exact'] else ORIGINAL)
            assert s==entry['status']
            expected[s]+=1
        assert status==expected
    matched=sum(status[k] for k in MATCHES)
    assert summed['total']==dict(total=sum(status.values()),computed=matched+status['不一致'],
                matched=matched,different=status['不一致'],unverified=status['未复算'])
    return dict(records=len(catalog),kinds=dict(kinds),links=len(linked),groups=len(groups),status=dict(status),
                main=sum(status.values()),rows=len(seen),selected={k:len(groups[k]) for k in selected})

def completed(batch,manifest):
    data=read(batch/'批次.json')
    assert data['complete'] is True and data['name']==batch.name and data['manifest']==manifest
    assert data['layout']==registry().layout
    assert len(data['stages'])==29 and 'report' in data['stages']
    assert read(batch/'清单核验.json')['manifest']==manifest
    assert data['audit']==sha256(batch/'访问结论.json')
    assert data['outputs']==sha256(batch/'批次文件.tsv')
    inventory=ts(batch/'批次文件.tsv')
    names=set()
    for row in inventory:
        item=row['批内路径']
        p=batch/valid(item)
        assert item not in names and nh(row)==(regular(p),sha256(p)),item
        names.add(item)
    actual=set()
    for p in batch.rglob('*'):
        assert not p.is_symlink()
        if p.is_file() and not p.is_relative_to(batch/'访问'):actual.add(p.relative_to(batch).as_posix())
    assert actual==names|{'批次文件.tsv','访问结论.json','批次.json'}
    assert data['entry']==sha256(REPO/'recompute/recompute.py')
    assert data['common']==sha256(REPO/'recompute/auditlib.py')
    for name,r in data['stages'].items():
        valid(name)
        assert r['log']==sha256(batch/'日志'/(name+'.txt'))
        assert r['script']==sha256(REPO/'recompute'/(name+'.py'))
    audit=read(batch/'访问结论.json')
    assert not audit['exclusions'] and set(data['stages'])<=set(audit['observers'])
    assert audit['distinct_frozen_inputs']==len(registry().registered)
    isolation=read(batch/'隔离.json')
    assert isolation['manifest_sha256']==manifest and isolation['restricted'] and isolation['socket_probe']=='EPERM'
    assert isolation['landlock_abi']>=3 and isolation['writable']==area_name(batch)
    assert isolation['layout_sha256']==registry().layout and isolation['readable_files']==len(registry().registered)
    assert {'socket','connect','sendto'}<=set(isolation['seccomp_deny'])
    for v in ['旧口径','现稿']:sealed(batch/'报表'/v)
    sealed(batch/'报表')
    return data
