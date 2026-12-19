"""导出后进行跨批次、来源、链接、单元格和行数核验。只读原文件。"""
from makebook import *
from stages import missing,groups
from collections import Counter
from verifyloc import original
def compare_batch():
    """首轮和独立轮数值比较。路径、定位版本号与目录总数单列。"""
    root=OUT/'计算'
    alts=[v for v in [root,OUT/'独立复跑'] if v!=CALC and v.exists()]
    result={}
    candidates=[f for f in CALC.glob('*.json') if f.name not in ('批次.json','integrity.json')]
    for folder in ['graphs','混合','interventions','power']:
        candidates.extend((CALC/folder).rglob('*.json'))
    for alt in alts:
        same_bytes=[];same_values=[];skipped=[];separate=[];different=[]
        for f in sorted(candidates):
            name=f.relative_to(CALC).as_posix()
            p=alt/name
            if not p.is_file():
                skipped.append(name)
                continue
            if sha(f)==sha(p):
                same_bytes.append(name)
                continue
            if name in ('locations.json','scope.json'):
                separate.append([name,'记录修订',read(f).get('sha256'),read(p).get('sha256')])
                continue
            d=list(cmp_tree(read(f),read(p),tol=1.e-12))
            if not d:same_values.append(name)
            for field,a,b in d:
                if (name=='extras.json' and field=='.groups') or (name=='errors.json' and field.startswith('.outputs_written')) or (name=='interventions/E18.json' and field.endswith('.path')):
                    separate.append([name,field,'定位快照数量或临时文件路径'])
                else:different.append([name,field,str(a)[:110],str(b)[:110]])
        result[alt.name]=dict(equal_bytes=same_bytes,equal_content=same_values,other=separate,not_in_batch=skipped,differences=different)
        print('对照批次',alt.name,len(same_bytes),len(same_values),len(separate),len(different),different[:2],flush=True)
        if CALC.name in ('计算','交付验证'):
            assert not different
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
def fileproof(c,name):
    data=(TARGET/name).read_text(encoding='utf8')
    m=markdown(data)
    m['sha256']=sha(TARGET/name)
    return data,m
def checklinks(pages):
    refs=Counter()
    for k,(text,info) in pages.items():
        for dst in re.findall(r'\[[^\n\[\]]*\]\(([^()\s]+)\)',text):
            page,_,anchor=dst.partition('#')
            if not page:page=k
            if page in pages:
                if anchor:assert anchor in pages[page][1]['anchors'],(page,anchor)
                refs['文档导航']+=1
            else:
                assert (DOC/page).exists() or page==LINK+'/完整性检查.json',(k,page)
                refs['项目文件']+=1
    return dict(refs)
def tsv_rows(name):
    with (TARGET/name).open('r',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f,delimiter='\t')
def after(c,items,p):
    pages={name:fileproof(c,name) for name in ['数字对账表.md','代码数据索引.md']}
    data=pages['数字对账表.md'][0]
    index=pages['代码数据索引.md'][0]
    links=checklinks(pages)
    ids=re.findall(r'^\| ((?:R\d{2}\.L\d+|B\d{2})\.\d+) \|',data.split('<a id="issues">')[0],re.M)
    other=[i for i in ids if i.startswith(('B30.','B31.','B32.'))]
    assert len(set(other))==len(other)==16
    ids=[i for i in ids if i not in other]
    expected=[q['uid'] for q in items]
    assert ids==expected,(len(ids),len(expected),list((set(ids)-set(expected)))[:8])
    assert data.rstrip().split('## ')[-1] and data.rsplit('\n## ',1)[1].startswith('不一致清单')
    assert len(set(re.findall(r'^### R[0-9]{2}',index,re.M)))==49
    assert len(set(re.findall(r'^### R[0-9]{2}',data,re.M)))==49
    listed=re.findall(r'^\| (F\d{4}) \| [^\n]*\| \u0060([a-f0-9]{64})\u0060 \|$',index,re.M)
    assert len(listed)==len(c.labels),(len(listed),len(c.labels))
    assert all(c.src[c.byid[k]][1]==v for k,v in listed)
    assert set(c.byid[k] for k,_ in listed)==set(c.labels)
    assert not missing(items),missing(items)[:4]
    tsvs={}
    for fname in ('数字对账.tsv','数字文件.tsv','实验文件.tsv','文件指纹.tsv'):
        n=0
        for obj in tsv_rows(fname):
            assert None not in obj and None not in obj.values()
            if fname=='数字对账.tsv':
                q=items[n]
                assert (obj['编号'],obj['复算原值'],obj['未换算原值'],obj['判定'],obj['稿面显示'])==(q['uid'],q['calc'],q['ref'],q['status'],q['shown'])
            elif fname=='数字文件.tsv':assert obj['数值编号']==expected[n]
            elif fname=='文件指纹.tsv':
                path=obj['相对路径或绝对外部路径']
                assert c.ids[path]==obj['编号'] and c.src[path][1]==obj['SHA256']
            else:
                assert c.byid[obj['文件编号']]==obj['路径'] and c.src[obj['路径']][1]==obj['SHA256']
            n+=1
        tsvs[fname]=n
    assert tsvs['数字对账.tsv']==tsvs['数字文件.tsv']==len(items)
    assert tsvs['文件指纹.tsv']==len(c.src)
    tallies=Counter()
    for item,q in zip(rows(TARGET/'逐项数字.jsonl'),items,strict=True):
        assert item['uid']==q['uid'] and item['calc']==q['calc'] and item['status']==q['status']
        assert all(item['paths'].values())
        assert item['section']=='旁证' or item['status'] in ('一致','不一致','未复算')
        if item['section']!='旁证':tallies[item['status']]+=1
    assert p['total']['matched']==tallies['一致'] and p['total']['different']==tallies['不一致'] and p['total']['unverified']==tallies['未复算']
    assert read(TARGET/'核对统计.json')==p
    assert SOURCE_HEAD==sha(REC) and sha(STORY)==STORY_HEAD
    return dict(pages={name:v[1] for name,v in pages.items()},links=links,export_rows=tsvs,ids=len(ids),non_quantitative_positions=len(other),
         direct_paths=len(c.labels),hash_records=len(c.src),stage_producers=len(items),status=tallies)
def compare_basis(c):
    original_files=read(CALC/'integrity.json')['files']
    old=OUT/'计算/integrity.json'
    if old.exists():
        older=read(old)['files']
        keys=set(original_files)&set(older)
        changes=[p for p in keys if older[p]!=original_files[p]]
        return dict(compared=len(keys),changes=sorted(changes))
    return {}

