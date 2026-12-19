"""导出后进行跨批次、来源、链接、单元格和行数核验。只读原文件。"""
from makebook import *
from stages import missing,groups
from collections import Counter
from verifyloc import original
def baseline_names(alt):
    pref='project/'+project_rel(alt)+'/'
    return {k[len(pref):] for k in registry().files if k.startswith(pref) and k.endswith('.json')
            and not k.startswith(pref+'报表/') and k[len(pref):] not in ('批次.json','integrity.json')}

def temp_equivalent(name,field,a,b):
    if name=='errors.json' and field.startswith('.outputs_written'):
        rel='E8/'
    elif name=='interventions/E18.json' and field in {'.reserve.overlap_checks.dev.path','.reserve.overlap_checks.test.path'}:
        rel='instances/musique/'
    elif name=='interventions/E18.json' and field=='.reserve.reserve_path':
        target='idiolects/results/E1/musique_source_train/test_unused_reserve_106.jsonl'
        return a==str(ROOT/target) and b.endswith('/'+target)
    else:return False
    if not Path(a).is_relative_to(CALC):return False
    parts=Path(a).relative_to(CALC).parts
    other=Path(b).parts[-len(parts):]
    return (len(parts)==len(other) and len(parts)>1 and parts[1:]==other[1:]
            and all(re.fullmatch(r'tmp[\w-]{6,24}',k) for k in (parts[0],other[0]))
            and '/'.join(parts[1:]).startswith(rel))

def legacy_versions():
    """分开验证稿件签名和定位快照文件签名。两个 5,249 行版本的 SHA-256 不同。"""
    from catalog import dump_table
    receipt=read(OLD/'报表/完整性检查.json')['cross_run']
    released=read(OLD/'locations.json')
    scope=read(OLD/'scope.json')
    final=get('历史分层','sha256')
    assert final==released['sha256']==scope['sha256']!=sha(REC)
    assert released['rows']==scope['rows'] and released['titles']==scope['titles']
    expected={OLD.name:final}
    snapshots={OLD.name:released}
    for name in ['计算','独立复跑']:
        entry=receipt[name]
        assert not entry['differences'] and 'scope.json' in entry['equal_bytes']
        assert sha(OUT/name/'scope.json')==sha(OLD/'scope.json')
        revision,=[r for r in entry['other'] if r[0]=='locations.json']
        assert revision[:3]==['locations.json','记录修订',final] and len(revision)==4
        assert re.fullmatch(r'[a-f0-9]{64}',revision[3])
        expected[name]=revision[3]
        snapshots[name]=read(OUT/name/'locations.json')
    assert len({*expected.values(),sha(REC)})==4
    for name,(rows,titles,skipped,gaps) in {'计算':(4555,40,225,3),'独立复跑':(5249,48,271,8),OLD.name:(5249,48,273,8)}.items():
        x=snapshots[name]
        assert x['sha256']==expected[name]
        assert (len(x['rows']),len(x['titles']),len(x['skipped']),len(x['gaps']))==(rows,titles,skipped,gaps)
        assert len({(t['line'],t['nth']) for t in x['rows']})==rows
    prev=snapshots['独立复跑']
    assert prev['titles']==released['titles'] and prev['gaps']==released['gaps']
    expected_changes={
        'key':{(64,1),(64,2),(1694,1),(1694,2)},
        'extra':{(5,3),(7,3),(64,1),(64,2),(1694,1),(1694,2)},
        'near':{(5,2),(5,3),(7,1),(7,2),(7,3),(74,1),(74,2),(74,6),(74,7),
                (1088,3),(1088,4),(1088,5),(1214,9),(1694,1)}}
    observed={k:set() for k in expected_changes}
    changes=[]
    for left,right in zip(prev['rows'],released['rows'],strict=True):
        assert set(left)==set(right)
        fields={k for k in left if left[k]!=right[k]}
        if not fields:continue
        assert fields<=set(expected_changes),(left['line'],left['nth'],fields)
        pos=(left['line'],left['nth'])
        for field in fields:observed[field].add(pos)
        if 'key' in fields:
            assert left['src']=='idiolects/results/E19_dev/summary.json' and left['key']=='tasks'
            key={(64,1):'writer_stats.n',(64,2):'n_primary_runs',(1694,1):'writer_stats.n',(1694,2):'n_primary'}[pos]
            assert right['key']=='tasks.alfworld.default.'+key
        changes.append([*pos,left['val'],left['src'],','.join(sorted(fields)),left['key'],right['key'],
                        left['extra'],right['extra'],left['near'],right['near']])
    assert observed==expected_changes and len(changes)==17
    dump_table(CALC/'报表/历史定位差异.tsv',['行','序','两版显示','两版来源文件','变化字段','独立复跑键','交付验证键',
            '独立复跑附加来源','交付验证附加来源','独立复跑邻文','交付验证邻文'],changes)
    print('旧定位稿件签名逐版核对',expected,'同为 5249 行的两版相差 17 行，显示值变化 0',flush=True)
    return expected

def compare_batch():
    """先核登记的每一份历史基线。同义字段逐一验证，不跳过新的数值差异。"""
    result={}
    signatures=legacy_versions()
    names=baseline_names(OLD)
    assert len(names)==91
    for alt in [OUT/'计算',OUT/'独立复跑',OLD]:
        same_bytes=[];same_values=[];separate=[];different=[]
        group=baseline_names(alt)
        assert names-group==({'order_replay.json'} if alt.name=='独立复跑' else set()) and not group-names
        for name in sorted(group):
            f=CALC/name
            p=alt/name
            assert f.is_file(),name
            if sha(f)==sha(p):
                same_bytes.append(name)
                continue
            a=read(f);b=read(p)
            if name in ('locations.json','scope.json'):
                assert a['sha256']==sha(REC) and len(a['rows'])==5360
                assert len(b['rows'])==(4555 if name=='locations.json' and alt.name=='计算' else 5249)
                key=alt.name if name=='locations.json' else OLD.name
                assert b['sha256']==signatures[key],(alt.name,name)
                if name=='scope.json':assert b==read(OLD/'scope.json')
                separate.append([name,'记录修订',a.get('sha256'),b.get('sha256'),len(a['rows']),len(b['rows'])])
                continue
            if name=='additional.json':
                for model in ('M5','M6'):
                    v=b['E0'][model].pop('recovered_count')
                    assert v==a['E0'][model]['serial_receipt_count']==get('九项/复核证据','serial.'+model+'.identical')
                    b['E0'][model]['serial_receipt_count']=v
                separate.append([name,'旧版 recovered_count 仅作历史核对。本批分别读取串行回执与两轮原文'])
            diff=list(cmp_tree(a,b,tol=1.e-12))
            if not diff and name!='additional.json':same_values.append(name)
            for field,u,v in diff:
                if name=='extras.json' and field=='.groups' and alt.name=='计算' and (u,v)==(48,40):
                    separate.append([name,field,'定位快照的单元总数从 40 改为 48'])
                elif temp_equivalent(name,field,u,v):
                    separate.append([name,field,'保留相同文件名和相对路径，仅工作根目录变化'])
                else:different.append([name,field,str(u)[:110],str(v)[:110]])
        result[alt.name]=dict(compared=len(group),equal_bytes=same_bytes,equal_content=same_values,other=separate,
                not_in_batch=sorted(names-group),differences=different)
        print('对照批次',alt.name,len(same_bytes),len(same_values),len(separate),len(different),different[:5],flush=True)
        assert not different,(alt.name,different[:6])
        assert set(same_bytes)|set(same_values)|{v[0] for v in separate}==group
    return result

def markdown(text):
    start=0;n=0;tables=0;defined=set()
    for i,s in enumerate(text.splitlines(),1):
        m=re.match('<a id="([^"]+)"></a>',s)
        if m:
            assert m[1] not in defined,m[1]
            defined.add(m[1])
        if not s.startswith('|'):
            start=0
            continue
        assert s.endswith('|'),i
        fields=len(re.split(r'(?<!\\)\|',s))-2
        if not start:start=i;cols=fields;tables+=1
        assert fields==cols,(i,fields,cols,s[:200])
        if i==start+1:assert '---' in s and not re.search(r'[^| :\-]',s),s[:160]
        if i>start+1:n+=1
    return dict(tables=tables,lines=n,anchors=sorted(defined))
def fileproof(c,name,target):
    data=(target/name).read_text(encoding='utf8')
    m=markdown(data)
    m['sha256']=sha(target/name)
    return data,m
def checklinks(pages,target):
    refs=Counter()
    for k,(text,info) in pages.items():
        for dst in re.findall(r'\[[^\n\[\]]*\]\(([^()\s]+)\)',text):
            page,_,anchor=dst.partition('#')
            if not page:page=k
            if page in pages:
                if anchor:assert anchor in pages[page][1]['anchors'],(page,anchor)
                refs['文档导航']+=1
            else:
                dest=(target/page).resolve()
                assert dest.is_relative_to(PACKAGE) and (dest.is_file() or page=='SHA256SUMS'),(k,page,dest)
                refs['项目文件']+=1
    return dict(refs)
def tsv_rows(name,target):
    with (target/name).open('r',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f,delimiter='\t')
def after(c,items,p,target):
    pages={name:fileproof(c,name,target) for name in ['数字对账表.md','代码数据索引.md']}
    data=pages['数字对账表.md'][0]
    index=pages['代码数据索引.md'][0]
    links=checklinks(pages,target)
    ids=re.findall(r'^\| ((?:R\d{2}\.L\d+|B\d{2})\.\d+) \|',data.split('<a id="issues">')[0],re.M)
    other=[i for i in ids if i.startswith(('B30.','B31.','B32.'))]
    assert len(set(other))==len(other)==(16 if c.version=='旧口径' else 0)
    ids=[i for i in ids if i not in other]
    expected=[q['uid'] for q in items]
    assert ids==expected,(len(ids),len(expected),list((set(ids)-set(expected)))[:8])
    assert data.rstrip().split('## ')[-1] and data.rsplit('\n## ',1)[1].startswith('不一致清单')
    assert len(set(re.findall(r'^### R[0-9]{2}',index,re.M)))==49
    assert len(set(re.findall(r'^### R[0-9]{2}',data,re.M)))==49
    listed=re.findall(r'^\| (N\d{4,5}) \| [^\n]*\| \u0060([a-f0-9]{64})\u0060 \|$',index,re.M)
    assert len(listed)==len(c.labels),(len(listed),len(c.labels))
    assert all(c.src[c.byid[k]][1]==v for k,v in listed)
    assert set(c.byid[k] for k,_ in listed)==set(c.labels)
    assert not missing(items),missing(items)[:4]
    tsvs={}
    for fname in ('数字对账.tsv','数字文件.tsv','实验文件.tsv','文件指纹.tsv'):
        n=0
        for obj in tsv_rows(fname,target):
            assert None not in obj and None not in obj.values()
            if fname=='数字对账.tsv':
                q=items[n]
                assert (obj['编号'],obj['复算原值'],obj['未换算原值'],obj['判定'],obj['稿面显示'])==(q['uid'],q['calc'],q['ref'],q['status'],q['shown'])
            elif fname=='数字文件.tsv':assert obj['数值编号']==expected[n]
            elif fname=='文件指纹.tsv':
                path=obj['路径表达式']
                assert obj['包内路径']==identity(path)
                assert c.ids[path]==obj['编号'] and c.src[path][1]==obj['SHA256']
            else:
                path=c.byid[obj['文件编号']]
                assert identity(path)==obj['路径'] and c.src[path][1]==obj['SHA256']
            n+=1
        tsvs[fname]=n
    assert tsvs['数字对账.tsv']==tsvs['数字文件.tsv']==len(items)
    assert tsvs['文件指纹.tsv']==len(c.src)
    tallies=Counter()
    for item,q in zip(rows(target/'逐项数字.jsonl'),items,strict=True):
        assert item['uid']==q['uid'] and item['calc']==q['calc'] and item['status']==q['status']
        assert all(item['paths'].values())
        assert {k:v for k,v in item.items() if k!='paths'}==q
        for kind,pathlist in item['paths'].items():
            actual=c.proofs[q['uid']] if kind=='reproduction' else c.indexlinks[q['uid']][kind]
            assert set(pathlist)=={identity(v) for v in actual}
        assert item['section']=='旁证' or item['status'] in (*MATCHES,'不一致','未复算')
        if item['section']!='旁证':tallies[item['status']]+=1
    assert p['total']['matched']==tallies['一致']+tallies[ORIGINAL] and p['total']['different']==tallies['不一致'] and p['total']['unverified']==tallies['未复算']
    assert read(target/'核对统计.json')==p
    assert SOURCE_HEAD==sha(REC) and sha(STORY)==STORY_HEAD
    return dict(pages={name:v[1] for name,v in pages.items()},links=links,export_rows=tsvs,ids=len(ids),non_quantitative_positions=len(other),
         direct_paths=len(c.labels),hash_records=len(c.src),stage_producers=len(items),status=tallies)
def compare_basis(c):
    data=calc('integrity')
    original_files=data['files']
    result={}
    for alt in [OUT/'计算',OLD]:
        older=read(alt/'integrity.json')['files']
        keys=set(original_files)&set(older)
        changes=[p for p in keys if older[p]!=original_files[p]]
        result[alt.name]=dict(compared=len(keys),changes=sorted(changes),historical_only=sorted(set(older)-set(original_files)),
                         added=sorted(set(original_files)-set(older)))
        if alt==OLD:
            assert set(older)-keys==set(data['history_only']) and len(set(older)-keys)==71
            assert sorted(changes)==data['changed_docs']
            assert set(original_files)==keys
    return result
