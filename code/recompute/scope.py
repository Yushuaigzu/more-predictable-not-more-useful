"""同时验明初定集合、D16 调整、现行总表、独立标题和后置合表。"""
from auditlib import *
from parse import parse, ORIGINAL_BODY, BODY, tag, asdict

def inventory():
    src=REC.read_text(encoding='utf8')
    report=(DOC/'协调者裁定_2026-12-14.md').read_text()
    raw=report.split('## 三、正文')[1].split('**附录**')[0]
    planned={int(i) for i in re.findall(r'R(\d+)',raw)}
    later=report.split('**D16 正文与附录调整**')[1].split('**D17')[0]
    revised={int(i) for i in re.findall(r'R(\d+)',later)}
    assert planned==ORIGINAL_BODY and len(planned)==12
    assert revised-planned=={9,11,29,31,34,37}
    section={}
    for row in src.splitlines()[22:70]:
        m=re.match(r'^\| \[R(\d{2})\]\(#R\1\)',row)
        label=row.rstrip(' |').rsplit('|',1)[-1].strip()[:2]
        assert m and label in {'正文','附录'} and int(m[1]) not in section
        section[int(m[1])]=label
    headers={int(i):s.strip() for i,s in re.findall(r'^### R(\d+)\s+(.+)$',src,flags=re.M)}
    assert set(headers)==set(section)==set(range(1,49))
    assert {i for i,v in section.items() if v=='正文'}==BODY==planned|revised
    assert Counter(section.values())=={'正文':18,'附录':30}
    diag=ts(AUDIT/'核查/分层与绑定诊断.tsv')
    for r in diag:
        i=int(r['单元'][1:])
        assert r['按D16及现稿标签']==section[i] and r['题名']==headers[i]
    tokens,extra,left,titles=parse(src)
    assert headers==titles and len(tokens)==5360
    refs=ts(AUDIT/'数字索引/现稿数字定位.tsv')
    counts=Counter()
    for x,r in zip(tokens,refs,strict=True):
        assert (f'L{x.line}·{x.nth}',x.val,x.src,x.key)==(r['现稿位置'],r['现稿显示'],r['来源路径'],r['来源键']),(x.sid,x.val,r)
        strata={section[int(u[1:])] for u in r['R编号'].split(',')}
        assert set(r['现单元分层'].split(','))==strata
        counts[r['现单元分层']]+=1
    assert counts=={'正文':2568,'附录':2787,'正文,附录':5}
    print(len(headers),'单元，正文',len(BODY),'附录',len(headers)-len(BODY),'数字',len(tokens),counts,flush=True)
    return dict(sha256=sha(REC),story=sha(STORY),groups=len(headers),body=len(BODY),appendix=len(headers)-len(BODY),section=section,
                tokens=len(tokens),body_tokens=counts['正文'],per_stratum=counts,unattached=left,skipped=extra,titles=titles,rows=[asdict(x) for x in tokens])
def historic():
    """从交付版签名、原始初定裁定和旧定位恢复计数。明确旧原文的缺版状态。"""
    data=read(OLD/'locations.json')
    scope=read(OLD/'scope.json')
    old='final_prep_2026-12-14/实验结果记录.md'
    stamp=registry().history[old]
    assert stamp['方式']=='旧稿缺版'
    assert data['sha256']==scope['sha256']==stamp['SHA-256']!=sha(REC)
    assert scope['rows']==data['rows'] and scope['titles']==data['titles']
    report=(AUDIT/'original/F3320.md').read_text()
    assert (DOC/'协调者裁定_2026-12-14.md').read_text().startswith(report)
    chosen=report.split('## 三、正文')[1].split('**附录**')[0]
    body={int(i) for i in re.findall(r'R(\d+)',chosen)}
    titles={int(k) for k in data['titles']}
    assert len(body)==12 and body==ORIGINAL_BODY and titles==set(range(1,49))
    assert {str(i):'正文' if i in body else '附录' for i in titles}==scope['section']
    assert {x['rid'] for x in data['rows'] if 23<=x['line']<=70}==titles
    report_numbers=dict(groups=len(titles),body=len(body),appendix=len(titles-body),tokens=len(data['rows']),
                        body_tokens=sum(x['rid'] in body|{0} for x in data['rows']))
    assert all(v==scope[k] for k,v in report_numbers.items()) and report_numbers['tokens']==5249
    return dict(**report_numbers,sha256=data['sha256'],state=stamp['方式'],record='F3450',source='交付验证/locations.json',
                decision='F3320 原版，初定正文及交付时总表的其余单元',section=scope['section'],titles=data['titles'])

if __name__=='__main__':
    save('scope.json',inventory())
    save('历史分层.json',historic())
