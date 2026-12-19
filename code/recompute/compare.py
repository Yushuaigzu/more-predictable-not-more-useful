"""比较同一发布清单下的两次独立复算。仅消除批次根、随机临时名及其可验证的派生指纹。"""
import argparse,hashlib,json,re,sys
from pathlib import Path
from collections import Counter
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from attest import session
from catalog import sha256,registry,PACKAGE,REPO,area_name,area_path,valid,ts,put,dump_table,regular
from evidence import read,completed,sealed

def stable(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False)

def digest(x):
    if not isinstance(x,bytes):x=x.encode()
    return hashlib.sha256(x).hexdigest()

def normalize_paths(name,obj,batch):
    """在固定键上验证并剥去私有临时目录。永不替换数据内容或任意路径。"""
    def temporary(path,suffix):
        p=Path(path)
        assert p.parent!=batch and p.is_relative_to(batch),(p,batch)
        parts=p.relative_to(batch).parts
        assert re.fullmatch(r'tmp[\w-]{6,24}',parts[0])
        assert '/'.join(parts[1:])==suffix
        return '<本批临时目录>/'+suffix
    if name=='errors.json':
        expected=['E8/errors_msq_untruncated.jsonl','E8/msq_taxonomy_sensitivity.json']
        obj['outputs_written']=[temporary(v,s) for v,s in zip(obj['outputs_written'],expected,strict=True)]
    elif name=='interventions/E18.json':
        for key in ['dev','test']:
            d=obj['reserve']['overlap_checks'][key]
            d['path']=temporary(d['path'],'instances/musique/'+key+'.jsonl')
    return obj

def localize(p,batch):
    prefix='runs/'+batch.name+'/'
    if p.startswith(prefix):
        assert (batch/valid(p[len(prefix):])).is_file()
        return 'runs/<本批>/'+p[len(prefix):]
    assert not p.startswith('runs/')
    return p

def canonical_details(row,batch):
    row['paths']={k:[localize(s,batch) for s in paths] for k,paths in row['paths'].items()}
    return row

def observations(batch):
    """按日志独立复核所有打开的包内文件和守卫覆盖情况，不以相同事件总数替代。"""
    record=read(batch/'访问结论.json')
    scripts=read(batch/'批次.json')['stages']
    summary=Counter();labels=[];files=set();scopes=set();network=0;logs=0
    for p in sorted((batch/'访问').iterdir()):
        regular(p)
        assert p.suffix=='.jsonl'
        logs+=1
        seen=0
        for line in p.read_text(encoding='utf8').splitlines():
            kind,item=json.loads(line)
            summary[kind]+=1
            if kind=='启动':
                seen+=1
                assert p.name.startswith(item+'.')
                labels.append(item)
            elif kind=='包内读':
                how,_,path=item.partition(' ')
                assert not path.startswith('03/acceptance/') and '.git' not in path.split('/') and '..' not in path.split('/')
                assert not path.startswith('/') and not path.startswith('~')
                if how in ('open','sqlite'):
                    if path in registry().registered:files.add(path)
                    else:assert not area_path(path).is_file(),path
            elif kind in ('批次写','批次读'):
                value=item.partition(' ')[2]
                assert value.startswith(area_name(batch)+'/') or value==area_name(batch)
                assert '..' not in value.split('/')
            elif kind=='运行环境':
                path=item.partition(' ')[2]
                assert '.git' not in path.split('/') and '/machine-idiolects/alfworld' not in path
                assert not path.startswith((str(PACKAGE)+'/',str(REPO)+'/'))
                assert not path.startswith(str(REPO.parent)+'/')
            elif kind=='子进程':
                scopes.add(Path(item.split(' ',1)[0]).name)
            else:raise AssertionError((p,kind,item[:120]))
        assert seen==1
    assert sorted(labels)==record['observers'] and len(set(labels))==logs
    assert not record['exclusions'] and set(scripts)<=set(labels)
    # 主入口汇总时正在向自己的日志追加只读事件。其他计数均须严格相同。
    for k,v in record['events'].items():
        if k=='批次读':assert 0<=summary[k]-v<=logs+2
        elif k=='批次写':assert 0<=summary[k]-v<=2
        else:assert summary[k]==v,(k,v,summary[k])
    assert set(registry().registered)==files and record['distinct_frozen_inputs']==len(files)
    assert '主入口' in labels and len([v for v in labels if v.startswith('review_one-')])==17
    assert {'environment-ALF','supplement-check','supplement-replay','supplement-classify'}<=set(labels)
    assert not scopes&{'git','ssh','scp','rsync','wget','curl','sftp'}
    return dict(processes=sorted(labels),opened=len(files),commands=sorted(scopes),exclusions=0,network='seccomp + Python audit',
        events=dict(summary),logged_files=logs,registered=sorted(files))

def files_in(batch):
    paths={}
    for p in batch.rglob('*'):
        assert not p.is_symlink()
        if p.is_dir():continue
        regular(p)
        name=p.relative_to(batch).as_posix()
        if name.split('/')[0] not in ('日志','访问'):paths[name]=p
    return paths

def value_sample(path,batch):
    rel=path.relative_to(batch).as_posix()
    if path.suffix=='.json':
        return stable(normalize_paths(rel,read(path),batch)).encode()
    return path.read_bytes()

def same_arrays(a,b):
    import numpy as np
    if a.suffix=='.npy':
        aa=np.load(a,allow_pickle=False);bb=np.load(b,allow_pickle=False)
        return aa.dtype==bb.dtype and aa.shape==bb.shape and np.array_equal(aa,bb)
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        return set(x.files)==set(y.files) and all(x[k].dtype==y[k].dtype and x[k].shape==y[k].shape and np.array_equal(x[k],y[k]) for k in x.files)

def positions(a,b,version,dest):
    expected=5311 if version=='旧口径' else 5360
    path='报表/'+version+'/逐项数字.jsonl'
    out=[]
    with (a/path).open(encoding='utf8') as left,(b/path).open(encoding='utf8') as right:
        for x,y in zip(map(json.loads,left),map(json.loads,right),strict=True):
            ra=canonical_details(x,a)
            rb=canonical_details(y,b)
            ha,hb=digest(stable(ra)),digest(stable(rb))
            fields=sorted(k for k in set(ra)|set(rb) if k not in ra or k not in rb or stable(ra[k])!=stable(rb[k]))
            assert ha==hb and not fields,(version,x['uid'],fields[:8])
            out.append([x['uid'],x['current_position'],x['section'],x['shown'],x['ref'],x['calc'],x['status'],x['evidence'],ha,hb,'相同'])
    assert len(out)==len({r[0] for r in out})==expected
    dump_table(dest/(version+'逐项比较.tsv'),['编号','现稿位置','分层','显示','来源值','复算值','判定','本批证据','甲行SHA-256','乙行SHA-256','结论'],out)
    result=Counter(r[6] for r in out if r[2]!='旁证')
    assert sum(result.values())==expected-(24 if version=='旧口径' else 0)
    return dict(count=expected,main=dict(result),differences=0)

def normalized_baselines(record):
    for k,rows in record.items():
        assert not rows['differences']
        x=rows.pop('equal_bytes');y=rows.pop('equal_content')
        assert not set(x)&set(y)
        rows['same']=sorted(x+y)
    return record

def report_projection(batch,name,content):
    """列出可变字段及其复查条件。已逐文件重算了受批次名影响的 N 号、摘要和单元散列。"""
    p=batch/name
    leaf=p.name
    if leaf=='逐项数字.jsonl':return '逐项表单独核对'
    if leaf=='SHA256SUMS':
        sealed(p.parent)
        return [s.split('  ',1)[1] for s in p.read_text(encoding='utf8').splitlines()]
    if leaf=='双口径验收.json':
        data=read(p)
        for version,rec in data['versions'].items():
            assert rec.pop('seal')==sha256(p.parent/version/'SHA256SUMS')
        normalized_baselines(data['frozen_baselines'])
        return data
    if leaf=='完整性检查.json':
        data=read(p)
        normalized_baselines(data['cross_run'])
        for file,proof in data['export']['pages'].items():
            assert proof.pop('sha256')==sha256(p.parent/file)
        return data
    if leaf=='文件组校验.json':
        return sorted(read(p))
    if leaf in ('文件指纹.tsv','实验文件.tsv'):
        rows=ts(p)
        for q in rows:
            k='包内路径' if leaf=='文件指纹.tsv' else '路径'
            path=q[k]
            if path.startswith('runs/'):
                local=localize(path,batch)
                key=path[len('runs/'+batch.name+'/'):]
                assert content[key]
                q[k]=local
                if leaf=='文件指纹.tsv':
                    assert q['路径表达式']=='@/'+path and int(q['字节'])==(batch/key).stat().st_size
                    q['路径表达式']='@/'+local
                    q.pop('字节')
                q['SHA256']=content[key]
        return rows
    if leaf=='代码数据索引.md':
        index={r['编号']:r for r in ts(p.parent/'文件指纹.tsv')}
        result=[]
        for line in p.read_text(encoding='utf8').splitlines():
            m=re.match(r'^\| (N\d{4,5}) \| ',line)
            if m:
                row=index[m[1]]
                assert row['SHA256'] in line and row['包内路径'] in line
                assert f"{int(row['字节']):,}" in line
                line=m[1]+' '+localize(row['包内路径'],batch)
            else:line=line.replace('checklist.py '+batch.name,'checklist.py <本批>')
            result.append(line.replace('runs/'+batch.name+'/','runs/<本批>/'))
        return result
    if leaf=='数字对账表.md':
        return p.read_text(encoding='utf8').replace('runs/'+batch.name+'/','runs/<本批>/')
    if p.suffix=='.json':return read(p)
    return digest(p.read_bytes())

def compare(a,b,dest):
    audit1=observations(a);audit2=observations(b)
    assert {k:v for k,v in audit1.items() if k!='events'}=={k:v for k,v in audit2.items() if k!='events'}
    inputs=audit1['registered']
    dump_table(dest/'两批读取集合.tsv',['包内实物','甲','乙'],[(n,'已观察','已观察') for n in inputs])
    audit1.pop('registered');audit2.pop('registered')
    versions={v:positions(a,b,v,dest) for v in ('旧口径','现稿')}
    print('逐项数字行',versions,flush=True)
    first,second=files_in(a),files_in(b)
    assert set(first)==set(second),(sorted(set(first)-set(second)),sorted(set(second)-set(first)))
    rows=[];content={}
    def verified(n,mode,description):
        rows.append([n,sha256(first[n]),sha256(second[n]),mode,description])
    for name,p in sorted(first.items()):
        if name.startswith('报表/'):continue
        v=second[name]
        if name=='批次.json':
            x,y=read(p),read(v)
            assert set(x)==set(y)
            for item in ('manifest','layout','entry','common','python','complete'):assert x[item]==y[item]
            assert {k:q['script'] for k,q in x['stages'].items()}=={k:q['script'] for k,q in y['stages'].items()}
            verified(name,'逐批实校','批次名、命令、耗时、日志和产物摘要分别校验')
            continue
        if name=='批次文件.tsv':
            assert [q['批内路径'] for q in ts(p)]==[q['批内路径'] for q in ts(v)]
            verified(name,'逐批实校','逐件读取，产物 SHA-256 与各自的批次清单相同')
            continue
        if name=='访问结论.json':
            verified(name,'逐批实校','逐份日志复核。进程与输入集合相同，允许事件次数变化')
            continue
        if name=='隔离.json':
            x=read(p);y=read(v)
            assert x.pop('writable')==area_name(a) and y.pop('writable')==area_name(b) and x==y
            verified(name,'相同策略','仅写入批次目录不同')
            continue
        if sha256(p)==sha256(v):
            content[name]=sha256(p)
            verified(name,'字节相同','')
        elif p.suffix in ('.npy','.npz'):
            assert same_arrays(p,v),name
            content[name]=sha256(p)
            verified(name,'数组相同','逐一核对数组名、形状、类型与全部值')
        else:
            va=value_sample(p,a);vb=value_sample(v,b)
            assert va==vb,(name,digest(va),digest(vb))
            content[name]=digest(va)
            label='临时路径' if name in ('errors.json','interventions/E18.json') else 'JSON 键序或空白'
            verified(name,'内容相同',label)
    for name in sorted(first):
        if not name.startswith('报表/'):continue
        if sha256(first[name])==sha256(second[name]):
            verified(name,'字节相同','')
            continue
        x=report_projection(a,name,content)
        y=report_projection(b,name,content)
        assert stable(x)==stable(y),(name,digest(stable(x)),digest(stable(y)))
        verified(name,'报表复查通过','核验批次相对路径、关联 N 号及本批重新计算的摘要，判定与数据逐项比对')
    assert len(rows)==len(first)
    dump_table(dest/'全部产物比较.tsv',['批内路径','甲SHA-256','乙SHA-256','核验','变动范围'],rows)
    timings=[]
    for source in (a,b):
        for label,entry in read(source/'批次.json')['stages'].items():
            assert 0<=entry['seconds'] and entry['log']==sha256(source/'日志'/(label+'.txt'))
            timings.append([source.name,label,entry['seconds'],entry['script'],entry['log']])
        assert set(q.name for q in (source/'日志').iterdir())=={k+'.txt' for k in read(source/'批次.json')['stages']}
    dump_table(dest/'运行日志核验.tsv',['批次','分组','耗时秒','脚本SHA-256','日志SHA-256'],timings)
    result=dict(left=a.name,right=b.name,manifest=registry().digest,layout=registry().layout,positions=versions,files=len(rows),
        compared=Counter(q[3] for q in rows),access={a.name:audit1,b.name:audit2},differences=[],
        rule='数字逐字段相同，数学结果无新容差。仅工作路径、JSON 键序、日志与耗时及其已重核的派生摘要可变。')
    put(dest/'两批比较.json',result)
    print('全部批次产物',result['files'],result['compared'],'差异 0',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('first')
    ap.add_argument('second')
    ap.add_argument('--output',help='未使用的比较批次名')
    a=ap.parse_args()
    with session('批次比较',[a.first,a.second],a.output) as (dest,inputs,status):
        assert status[a.first]==status[a.second]
        compare(*inputs,dest)
if __name__=='__main__':main()
