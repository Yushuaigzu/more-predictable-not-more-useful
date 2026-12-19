"""当前文稿的条目清单与数值提取覆盖率。"""
from auditlib import *
from parse import parse,BODY,tag,asdict
def inventory():
    src=REC.read_text(encoding='utf8')
    report=(DOC/'协调者裁定_2026-12-14.md').read_text()
    raw=report.split('## 三、正文')[1].split('**附录**')[0]
    planned={int(i) for i in re.findall(r'R(\d+)',raw)}
    section={int(i):b for i,b in re.findall(r'^\| \[R(\d+)\].*\| (正文|附录) \|\s*$',src,flags=re.M)}
    headers={int(i):s for i,s in re.findall(r'^### R(\d+)\s+(.+)$',src,flags=re.M)}
    assert set(headers)==set(section) and {i for i,v in section.items() if v=='正文'}==BODY==planned
    tokens,extra,left,titles=parse(src)
    assert headers==titles
    print(len(headers),'单元，正文',len(planned),'，数字',len(tokens),flush=True)
    return dict(sha256=sha(REC),story=sha(STORY),groups=len(headers),body=len(planned),appendix=len(headers)-len(planned),section=section,
                tokens=len(tokens),body_tokens=sum(x.body for x in tokens),unattached=left,skipped=extra,titles=titles,rows=[asdict(x) for x in tokens])
if __name__=='__main__':save('scope.json',inventory())
