"""核实路径和 Python/R 入口，检查数据来源、筛选和 Markdown 导出。"""
from auditlib import *
import ast
from book import *
BASES={'m':LIB/'manuscript','s':LIB/'scripts','a':LIB/'analysis','v':LIB/'dialects_v2',
       'i':LIB/'idiolects','I':LIB,'R':RES,'V':V,'D':RES/'diagnostics','P':P,'A':ARC,'o':OUT}
def expand(path):
    path=path.strip()
    for a,base in BASES.items():
        if path.startswith(a+'/'):return str(base.relative_to(ROOT))+'/'+path[len(a)+1:]
    return path
def original(name):
    if name.startswith('S!'):name=str(SV.relative_to(ROOT))+'!'+name[2:]
    return '!'.join(map(expand,name.split('!')))
@lru_cache(None)
def syms(s):
    name=original(s.split('@')[0])
    if '!' in name:
        archive,zpath=name.split('!')
        with zipfile.ZipFile(ROOT/archive) as z:data=z.read(zpath).decode()
    else:data=(ROOT/name).read_text()
    if name.endswith('.R'):return data
    tree=ast.parse(data)
    return set([n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef))] + [n.id for n in ast.walk(tree) if isinstance(n,ast.Name)])
def scripts(allrows,verbose=False):
    unique={part for x in allrows for part in x['script'].split(' + ')}
    misses=[]
    for part in sorted(unique):
        p,_,fs=part.partition('::')
        try:sc=syms(p)
        except Exception as e:
            misses.append((part,str(e)));continue
        if isinstance(sc,str):
            if verbose:print('R',part)
            if fs not in ('分组拟合','逐任务 glmer') and not all(a in sc for a in re.split('[,/]',fs)):misses.append((part,fs))
        else:
            for f in re.split('[,./]',fs):
                if f not in sc:misses.append((part,f))
    if verbose:print('脚本',len(unique),'处，未通过',misses)
    return sorted(unique),misses
if __name__=='__main__':
    from matchrows import *
    from story import story
    current=parse(REC.read_text())[0]
    allrows=story()+[entry(x,j) for x,j in seqidx(current)]
    scripts(allrows,True)


import fnmatch
def splitpaths(expr):
    return [p.strip().split('::')[0] for p in re.split(r' (?:\+|←) ',expr)]
def variants(path):
    p=path.replace('{task}','{alfworld,musique,longmemeval}')
    g=re.search(r'\{([^{}]*)\}',p)
    if g:
        for name in g[1].split(','):
            yield from variants(p[:g.start()]+name+p[g.end():])
    else:yield original(p)
def filemap(db):
    keys=set(db)
    @lru_cache(None)
    def find(path):
        if path=='本地 ALF 游戏文件':
            return [k for k in keys if k.startswith('/home/') and k.endswith('.tw-pddl')]
        if path.endswith('/'):path+='*'
        if '*' not in path:return [path] if path in keys else []
        pat=re.compile('^'+re.escape(path).replace(r'\*','[^/]*')+'$')
        return sorted(p for p in keys if pat.fullmatch(p))
    return find
def tracefile(allrows,hashes):
    find=filemap(hashes)
    misses=defaultdict(list)
    links=defaultdict(dict)
    def attach(q,kind,files):
        uid=q['loc'] if 'raw_file' not in q else 'R%02d.L%s'%(q['rid'],q['loc'])
        distinct=set()
        for f in files:
            for key in variants(f):
                resolved=find(key)
                if not resolved:misses[key].append((kind,uid))
                distinct.update(resolved)
        links[uid][kind]=sorted(distinct)
    for q in allrows:
        attach(q,'up',splitpaths(q['up']))
        attach(q,'result',[q.get('raw_file') or q['source'].split('::')[0]] +
            [s.split('::')[0] for s in q.get('extra','').split() if '::' in s])
        attach(q,'script',splitpaths(q['script']))
    return dict(links),dict(misses)
def sourcefiles():
    integ=calc('integrity')
    base={**integ['files']}
    for g in get('games','episodes'):
        p=Path('/home/user/.local/share/machine-idiolects/alfworld')/g['path']
        assert sha(p)==g['sha256']
        base[str(p)]=[p.stat().st_size,g['sha256']]
    for p in [ROOT/'paper/ANALYSIS.md',DOC/'实验清单_独立盘点.md',*OUT.glob('*.py'),*OUT.glob('*.R'),OUT/'计算/locations.json',OUT/'记录修订_1/locations.json']:
        base[str(p.relative_to(ROOT))]=[p.stat().st_size,sha(p)]
    return base


def all_tags(current):
    from parse import tag
    docs=set()
    for x in current:
        docs.add((x.src,x.key))
        docs.update(tuple(entry.split('::',1)) for entry in x.extra.split() if '::' in entry)
    return sorted(docs)
def check_tag_sources(current,files):
    broken=defaultdict(list);counts=Counter()
    for src,k in all_tags(current):
        if src not in files:broken['path'].append(src);continue
        if not k:broken['empty'].append(src);continue
        if src.endswith('.json') and '!' not in src and not re.fullmatch(r'L\d+(?:[-–]L?\d+)?',k):
            try:peek(js(src),k)
            except Exception:
                broken['json'].append([short(src),k])
            else:counts['json']+=1
        elif (src.endswith(('.py','.R','.md','.yaml','.json','.jsonl','.csv')) and '!' not in src
                and re.fullmatch(r'L\d+(?:[-–]L?\d+)?',k)):
            n=max(map(int,re.findall(r'\d+',k)))
            if n>line_count(src):broken['line'].append([short(src),k,line_count(src)])
            else:counts['line']+=1
        else:counts['other']+=1
    return dict(counts),dict(broken)
@lru_cache(None)
def line_count(src):
    with (ROOT/src).open('rb') as f:
        return sum(b.count(b'\n') for b in iter(lambda:f.read(1024*1024),b''))+(1 if f.seek(0,2) and f.seek(-1,2)>=0 and f.read()!=b'\n' else 0)

