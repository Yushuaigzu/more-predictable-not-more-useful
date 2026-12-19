"""按封装清单解析每项实物、ZIP 成员、别名及旧指纹。没有原目录回退。"""
import csv, hashlib, io, json, os, re, stat, zipfile
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

if not __debug__:
    raise RuntimeError("不能关闭断言")
CODE = Path(__file__).resolve().parent
REPO = CODE.parent
# 数据目录可整棵迁移。解析时不搜索工作区、主目录或其他副本。
PACKAGE = Path(os.environ.get('IDIOLECTS_DATA_ROOT', REPO.parent / 'data')).absolute()
if PACKAGE.resolve() != PACKAGE or any(p.is_relative_to(q) for p,q in ((PACKAGE,REPO),(REPO,PACKAGE))):
    raise ValueError('数据根须为独立的真实目录')
PROJECT = PACKAGE / 'project'
BASELINE = PACKAGE / 'baseline'
DOCUMENTS = BASELINE / 'project'
FROZEN = DOCUMENTS / 'final_prep_2026-12-14' / 'recompute_output'
OLD = FROZEN / '交付验证'
AUDIT = PACKAGE / 'audit'
RUNS = PACKAGE / 'acceptance'
MANIFEST = BASELINE / '原包/MANIFEST.tsv'
MSEAL = BASELINE / '原包/MANIFEST.tsv.sha256'
LAYOUT = BASELINE / '实物路径.tsv'
LSEAL = BASELINE / '实物路径.tsv.sha256'
CONTROLS = (MANIFEST, MSEAL, LAYOUT, LSEAL)
PIN = 'ac844a89f36b0a8c76f7924d9e1e033e6de7ddf73c9627c62a8f22d53199df7e'
AREAS = {'03': PACKAGE, '04': REPO}
HISTORY = '仅历史登记'
OMIT = '仅登记指纹'
MISSING = '旧稿缺版'
MEMBER = '归档成员'
ALIAS = '别名引用'
TYPES = {'复制','新建',HISTORY,OMIT,MISSING,MEMBER,ALIAS}
POWER = 'vendor/git/6dba79a/idiolects/analysis/power.R'

# 补件只接受两个固定目录。每项须与独立签名的实物路径表一一对应。
REFIT_DIR = '原环境复算_2026-12-15'
RETEST_DIR = '重测_2026-12-15'
CURRENT = {
    'project/final_prep_2026-12-14/实验结果记录.md',
    'audit/数字索引/现稿数字定位.tsv', 'audit/数字索引/原F到拟发布.tsv',
    'audit/核查/审查原件核对.tsv', 'recompute/现稿绑定.tsv', 'results/总表.tsv',
    *(f'results/R{i:02}/文件.tsv' for i in range(1,49)),
    *(f'results/R{i:02}/现稿.tsv' for i in (1,22,39)),
    *(f'results/R{i:02}/README.md' for i in (1,4,5,10,13,16,22,39)),
}
NEW_CODE = {'recompute/phase4.py','recompute/retest_pairs.py','project/retest/one.py'}

def current_path(k):
    assert k in CURRENT
    return ('03/' if k.startswith('audit/') else '03/baseline/')+k

def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def ts(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))

def dump_table(path, fields, values):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(fields)
        for r in values:
            w.writerow([r.get(k,'') for k in fields] if isinstance(r,dict) else r)

def put(path, values):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(values,f,ensure_ascii=False,allow_nan=False,indent=1,sort_keys=True)
        f.write('\n')

def valid(name):
    p=PurePosixPath(name)
    if not p.parts or p.is_absolute() or str(p)!=name or any(c in name for c in '\\:\r\n\t\x00') or set(p.parts)&{'..','.git'}:
        raise ValueError('无效包内路径 '+name)
    return p

@lru_cache(None)
def directory(p):
    if p not in (PACKAGE, REPO):
        assert p.is_relative_to(PACKAGE) or p.is_relative_to(REPO)
        directory(p.parent)
    if not stat.S_ISDIR(p.lstat().st_mode):
        raise ValueError('不允许链接或非目录 '+str(p))
    return p

def regular(p):
    directory(p.parent)
    s=p.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1:
        raise ValueError('非独立常规文件 '+str(p))
    return s.st_size

def nh(row):
    return int(row['字节数']),row['SHA-256']

def area_name(path):
    """访问日志保留真实分区与相对路径，不能将两个根下的同名实物合并。"""
    for area,root in AREAS.items():
        if path.is_relative_to(root):
            return area+'/'+path.relative_to(root).as_posix()
    raise ValueError('分区外路径 '+str(path))

def area_path(name):
    area,sep,relative=name.partition('/')
    assert sep and area in AREAS
    p=AREAS[area]/valid(relative)
    if p.is_relative_to(RUNS):
        raise ValueError('运行记录不能充当静态输入')
    return p

def project_file(name):
    """史料按原样查找。即使同名的执行脚本已适配，也读取当时登记的字节。"""
    # 引言报表也会传入已解析的完整来源路径。只有原件登记位置完全相同才接受。
    path=Path(name)
    if path.is_absolute():
        key=valid(project_rel(path)).as_posix()
        source=registry().path('project/'+key)
        if str(name)!=str(source):
            raise ValueError('来源与登记位置不同 '+str(name))
        return source
    return registry().path('project/'+valid(str(name)).as_posix())

def project_rel(path):
    """把数据、冻结文档和代码还原为来源标签使用的项目内名称。"""
    for name in (REFIT_DIR, RETEST_DIR):
        if path.is_relative_to(PACKAGE/name):
            return path.relative_to(PACKAGE).as_posix()
    for root in (PROJECT, DOCUMENTS, REPO):
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    raise ValueError('非项目来源 '+str(path))

def run_rel(path):
    return 'runs/'+path.relative_to(RUNS).as_posix()

class Manifest:
    def __init__(self):
        for p in CONTROLS:
            regular(p)
        self.digest=sha256(MANIFEST)
        assert self.digest==PIN
        assert MSEAL.read_text(encoding='ascii')==self.digest+'  MANIFEST.tsv\n'
        self.layout=sha256(LAYOUT)
        assert LSEAL.read_text(encoding='utf8')==self.layout+'  实物路径.tsv\n'
        self.rows=ts(MANIFEST)
        self.files={}
        self.members=defaultdict(dict)
        self.alias={}
        self.history={}
        self.server={}
        self.source={}
        self.count=Counter()
        for r in self.rows:
            assert None not in r and None not in r.values()
            src,t,mode=r['原路径'],r['包内路径'],r['方式']
            assert mode in TYPES and nh(r)[0]>=0 and re.fullmatch('[0-9a-f]{64}',nh(r)[1])
            self.count[mode]+=1
            if mode in {OMIT,HISTORY,MISSING}:
                assert not t and src and src not in self.history
                self.history[src]=r
                if mode==HISTORY:
                    assert all(not v for k,v in r.items() if k not in {'原路径','字节数','SHA-256','方式'})
                continue
            outer,sep,inside=t.partition('!')
            assert valid(outer).parts[0] in {'project','server','vendor','results','audit','recompute','README.md'}
            if sep:
                valid(inside)
            if mode in ('复制','新建'):
                assert not sep and t not in self.files
                self.files[t]=r
            elif mode==MEMBER:
                assert sep and inside not in self.members[outer]
                self.members[outer][inside]=r
            else:
                assert r['是否别名']=='是' and src not in self.alias
                self.alias[src]=r
            if r['来源']=='服务器补件':
                key=src.partition('/server_pull/')[2]
                assert valid(key) and key not in self.server
                self.server[key]=t
            if src and mode!=MEMBER:
                assert src not in self.source
                self.source[src]=t
        assert self.count['复制']==3402 and self.count[HISTORY]==71 and self.count[MISSING]==1
        assert self.count[OMIT]==5 and self.count[ALIAS]==12 and self.count[MEMBER]==8229
        assert len(self.server)==107 and len(self.members)==28
        assert len({k.casefold() for k in self.files})==len(self.files)
        for src,r in self.alias.items():
            assert nh(r)==nh(self.record(r['包内路径'])),src
        for outer,parts in self.members.items():
            assert self.files[outer]['SHA-256'] and all(r['外层包SHA-256']==self.files[outer]['SHA-256'] for r in parts.values())
        for f in self.files:
            assert f=='README.md' or '/' in f
        for r in self.alias.values():
            if '!' in r['包内路径']:
                assert r['外层包SHA-256']==self.files[r['包内路径'].split('!')[0]]['SHA-256']
        self.bind_layout()

    def bind_layout(self):
        # 封装原表仍独立校验 3,533 件。适配前版本、现行索引和新增证据分别验签。
        assert len(self.files)==3533
        self.supplement=set()
        self.originals={}
        self.adapted={}
        self.paths={}
        self.registered={area_name(p):p for p in CONTROLS}
        for r in ts(LAYOUT):
            k=r['包内路径']
            label=r['分区路径']
            assert k not in self.originals and valid(k)
            if k not in self.files:
                assert not r['运行版'] and nh(r)[0]>=0 and re.fullmatch('[0-9a-f]{64}',nh(r)[1])
                rel=k.removeprefix('project/')
                if k in NEW_CODE:
                    assert label=='04/'+rel
                else:
                    assert k.startswith(('project/'+REFIT_DIR+'/','project/'+RETEST_DIR+'/'))
                    assert label=='03/'+rel and rel not in self.source and '!' not in k
                    self.source[rel]=k
                self.supplement.add(k)
                self.files[k]={**dict.fromkeys(self.rows[0],''),**r,'来源':'阶段四','方式':'新建','原路径':rel}
            assert nh(r)==nh(self.files[k]),k
            p=area_path(label)
            assert label not in self.registered
            self.registered[label]=p
            self.originals[k]=(p,nh(r))
            self.paths[k]=p
            active=r['运行版']
            if active:
                if k in CURRENT:
                    assert active==current_path(k)
                else:
                    assert k.endswith('.py') and k.startswith(('recompute/','project/idiolects/'))
                    assert active=='04/'+k.removeprefix('project/')
                assert active not in self.registered
                assert p==BASELINE/'适配前'/(k+'.txt')
                script=area_path(active)
                value=int(r['运行字节数']),r['运行SHA-256']
                assert value[0]>0 and re.fullmatch('[0-9a-f]{64}',value[1])
                self.registered[active]=script
                self.adapted[k]=(script,value)
                # 新报表给执行入口签名。实验史料的原 F 编号、代码行号始终指向原件。
                if k.startswith('recompute/') or k in CURRENT:
                    if k not in CURRENT:
                        assert self.files[k]['方式']=='新建' and not self.files[k]['原F编号']
                    self.paths[k]=script
                    self.files[k]={**self.files[k],'字节数':str(value[0]),'SHA-256':value[1]}
            else:
                assert not r['运行字节数'] and not r['运行SHA-256']
        assert self.originals.keys()==self.files.keys() and len(self.files)==3533+len(self.supplement)
        assert NEW_CODE<=self.supplement and CURRENT<=self.adapted.keys()
        assert all('project/'+d+'/接收记录.tsv' in self.supplement for d in (REFIT_DIR,RETEST_DIR))
        assert len({k.casefold() for k in self.files})==len(self.files)
        assert len({a.casefold() for a in self.registered})==len(self.registered)
        assert len(self.registered)==len(self.files)+len(CONTROLS)+len(self.adapted)
        assert self.paths['recompute/catalog.py']==CODE/'catalog.py'

    def controls(self):
        assert sha256(MANIFEST)==self.digest==PIN and sha256(LAYOUT)==self.layout
        assert MSEAL.read_text(encoding='ascii')==self.digest+'  MANIFEST.tsv\n'
        assert LSEAL.read_text(encoding='utf8')==self.layout+'  实物路径.tsv\n'

    def record(self,name):
        k,sep,m=name.partition('!')
        try:
            return self.members[k][m] if sep else self.files[k]
        except KeyError as e:
            raise KeyError('未登记或缺失的包内输入 '+name) from e

    def path(self,name):
        self.record(name)
        if '!' in name:
            raise ValueError('成员应通过 read_bytes 读取 '+name)
        return self.paths[name]

    def read_bytes(self,name):
        r=self.record(name)
        k,sep,m=name.partition('!')
        if sep:
            with zipfile.ZipFile(self.path(k)) as z:
                b=z.read(m)
        else:
            b=self.path(k).read_bytes()
        assert (len(b),hashlib.sha256(b).hexdigest())==nh(r),name
        return b

    def server_path(self,rel):
        try:
            return self.path(self.server[str(rel)])
        except KeyError as e:
            raise KeyError('未列入离线补件 '+str(rel)) from e

    def physical(self,name):
        p,expected=self.originals[name]
        assert (regular(p),sha256(p))==expected,name
        if name in self.adapted:
            script,value=self.adapted[name]
            assert (regular(script),sha256(script))==value,script
        assert (self.path(name),nh(self.files[name])) in (self.originals[name],self.adapted.get(name))
        return name

    def archive(self,outer):
        expected=self.members[outer]
        with zipfile.ZipFile(self.path(outer)) as z:
            entries=[i for i in z.infolist() if not i.is_dir()]
            assert len(entries)==len(expected) and {i.filename for i in entries}==set(expected),outer
            for info in entries:
                with z.open(info) as stream:
                    h=hashlib.file_digest(stream,'sha256').hexdigest()
                assert (info.file_size,h)==nh(expected[info.filename]),(outer,info.filename)
        return len(entries)

    def old_files(self):
        old=ts(OLD/'报表/文件指纹.tsv')
        mapping=ts(AUDIT/'数字索引/原F到拟发布.tsv')
        assert len({r['编号'] for r in old})==len(old)==3450
        outcome=[]
        for f,r in zip(old,mapping,strict=True):
            orig=f['相对路径或绝对外部路径']
            code=f['编号']
            assert orig==r['原路径'] and code==r['编号']
            expected=int(f['字节']),f['SHA256']
            assert expected==(int(r['记录字节']),r['旧SHA-256'])
            name=r['旧版可读位置'].removeprefix('release/')
            if name:
                row=self.record(name)
                assert nh(row)==expected and row['原F编号']==code,(code,name)
                status='已实校'
            else:
                row=self.history[orig]
                status=row['方式']
                assert status==(MISSING if code=='F3450' else HISTORY) and nh(row)==expected
            cur=r['当前实物或成员拟位置'].removeprefix('release/')
            if cur:
                assert self.record(cur)['SHA-256']==r['现SHA-256']
            if code in {'F3320','F3450'}:
                assert cur and cur!=name and r['现SHA-256']!=r['旧SHA-256']
                if code=='F3320':
                    assert self.read_bytes(cur)[:expected[0]]==self.read_bytes(name)
            outcome.append([code,orig,*expected,status,name,cur])
        assert Counter(r[4] for r in outcome)=={'已实校':3378,HISTORY:71,MISSING:1}
        return outcome

    def verify(self,output=None):
        print('校验 MANIFEST 及逐文件 SHA-256',self.digest,flush=True)
        self.controls()
        with ThreadPoolExecutor(max_workers=4) as pool:
            checked=list(pool.map(self.physical,sorted(self.files)))
            print('独立实物',len(checked),'复读通过，开始逐个解压核验',len(self.members),'个 ZIP',flush=True)
            members=sum(pool.map(self.archive,sorted(self.members)))
        # 校验过的实体或成员须和别名有相同的长度和指纹，再核服务器接收凭据。
        server=ts(AUDIT/'server_pull/MANIFEST.tsv')
        assert len(server)==len(self.server)==len({r['服务器相对路径'] for r in server})
        for r in server:
            assert nh(self.record(self.server[r['服务器相对路径']]))==nh(r),r
        old=self.old_files()
        from unitcheck import check
        units=check(self)
        notes=dict(manifest=self.digest,physical=len(checked),bytes=sum(self.originals[f][1][0] for f in checked),
                   layout=self.layout,adapted=len(self.adapted),registered=len(self.registered),supplement=len(self.supplement),
                   zip_files=len(self.members),members=members,aliases=len(self.alias),server=len(server),
                   status=dict(self.count),original=dict(Counter(r[4] for r in old)))
        self.controls()
        if output is not None:
            dump_table(output/'原F逐件核验.tsv',['编号','原路径','字节数','SHA-256','核验状态','旧版包内位置','当前映射'],old)
            put(output/'单元索引核验.json',units)
            put(output/'清单核验.json',notes)
        print(json.dumps(notes,ensure_ascii=False),flush=True)
        return notes

@lru_cache(None)
def registry():
    return Manifest()
