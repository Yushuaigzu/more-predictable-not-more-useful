# 从单包到代码与数据分区的路径调整

对照对象为 2026 年 12 月 15 日核验包，原 MANIFEST.tsv 的 SHA-256 为 `ac844a89f36b0a8c76f7924d9e1e033e6de7ddf73c9627c62a8f22d53199df7e`。原有代码和配套材料共 429 件，其中 395 件字节不变。其余 **34 个文件共 116 处**，包括复算入口和依赖 30 个文件 109 处，实验包中的路径解析 4 个文件 7 处。

“处”按逐文件行序列比较中的连续差异段计数。使用 Python 的 `difflib.SequenceMatcher`，关闭 `autojunk`，每个插入、删除或替换操作计一处。以下按原包键排序，每处均列出两版行号和完整改动行。适配前文件位于数据根下的 `baseline/适配前/<原始包内键>.txt`，具体摘要见 `baseline/实物路径.tsv`。

## 适用范围

- 复算只给 03、04 中登记的实物授予读取权限。文稿、书目和单元对应表只读 03 中的冻结副本。每个批次必须新建。
- V1 配对预测按 audit.py 原指纹逐字节核验。包初始化层只选择归档根。统计函数、输入哈希校验、命中阈值、容差、抽样种子、提示、实验配置和原测试均保留。
- 新增 `pytest.ini` 只设包搜索路径，根 `conftest.py` 选择本地 R 和离线依赖，并在测试临时目录提供旧式项目根。仅对仍用旧根的测试模块设置目录常量和输入路径。脚本来自 04，结果来自 03，缺少的 MuSiQue 开发集和测试集从 V1 冻结 ZIP 按原大小及 SHA-256 取出。不更改用例、选择条件、断言或重叠检查。新增的 `check_data.py` 检查交付清单。另有仓库忽略规则、说明和本记录。新增文件不计入原文件改动处数。

## 按文件查找

| 编号 | 仓库相对路径 | 处数 | 改动用途 |
| --- | --- | ---: | --- |
| 1 | `idiolects/dialects_v2/__init__.py` | 1 | 包载入后从配置解析 V1 归档目录。配对预测把 audit.py 本身列为输入，因此保留 audit.py 的原字节。 |
| 2 | `idiolects/dialects_v2/figures.py` | 1 | 图表读写位置沿用统一的结果根。 |
| 3–5 | `idiolects/idiolects/config.py` | 3 | 分离配置、数据、结果和归档的根目录。按显式部署、本地同版本分词文件、原标识的顺序解析位置，并检查模型标识、版本和列出的本地文件。 |
| 6–7 | `idiolects/manuscript/sources.py` | 2 | 论文分析的输出目录取自统一的结果根。 |
| 8–10 | `recompute/attest.py` | 3 | 从代码根启动验收工具，退出前复核原清单和新路径表。 |
| 11–16 | `recompute/auditlib.py` | 6 | 分别指定冻结稿、输入、输出、分词文件和归档，子进程使用对应目录。 |
| 17 | `recompute/bindings.py` | 1 | 现稿绑定表从baseline读取。 |
| 18–19 | `recompute/book.py` | 2 | 按项目逻辑键解析 JSON 和表格原件。 |
| 20–33 | `recompute/catalog.py` | 14 | 集中解析两个根、原件与执行版。绝对来源须还原为原包键且逐字符匹配已登记位置。逐件校验两套指纹，区分包内键、真实位置及本批输出，拒绝链接或越界。 |
| 34 | `recompute/certify.py` | 1 | 把单元的实物位置还原为原包项目键。 |
| 35–36 | `recompute/cross.py` | 2 | 分开查找冻结书目和代码仓库里的预注册文件。 |
| 37–43 | `recompute/evidence.py` | 7 | 从acceptance定位批次和输出。核对当前脚本、路径登记摘要和读取全集。 |
| 44–56 | `recompute/guard.py` | 13 | 将目录访问、逐文件授权、只写批次及日志中的名称对应到 03 和 04。可指定本地 R 解释器，环境清理后只传入已解析的位置。 |
| 57–59 | `recompute/index_text.py` | 3 | 在新报表中标明启动目录、包内键和实物路径表。 |
| 60–62 | `recompute/integrity.py` | 3 | 将旧相对名称连同真实文件一起保留，按输入根查数据。 |
| 63–67 | `recompute/makebook.py` | 5 | 按新目录生成批次逻辑键和记录位置。按原包键读取 03 的冻结现稿绑定表。更新新报表中的命令提示。 |
| 68 | `recompute/materials_index.py` | 1 | 按原项目相对名称标出故事和实验记录。 |
| 69–71 | `recompute/more_history.py` | 3 | 用输入根查原始任务和实例，用代码根查计划。 |
| 72 | `recompute/nine.py` | 1 | 从冻结包内键解析缓存目录摘录。 |
| 73 | `recompute/reconcile_text.py` | 1 | 说明路径表达式的起点及新批次的实际位置。 |
| 74–76 | `recompute/review/chronology.py` | 3 | 按清单读取时间顺序核查所用的代码原件，保留原项目标签。 |
| 77 | `recompute/review/direct_check.py` | 1 | 按原始引文路径解析项目实物。 |
| 78 | `recompute/review/integrity.py` | 1 | 在登记的项目实物中查候选路径，保留摘要判断。 |
| 79–80 | `recompute/review/records.py` | 2 | 将项目、归档和报告的引用定位到各自原件。 |
| 81 | `recompute/review/sources.py` | 1 | 按项目逻辑键读取并核验原始来源。 |
| 82–84 | `recompute/review/targeted.py` | 3 | 区分模型配置、实际代码根与归档对照用原件，逐字节检查同名材料。 |
| 85 | `recompute/review/v1check.py` | 1 | 用登记的项目原件与 V1 成员核对指纹。 |
| 86 | `recompute/review/recheck.py` | 1 | 从冻结的定稿目录生成审查产物的原包键前缀。 |
| 87–88 | `recompute/sample.py` | 2 | 从输入目录读取原始抽样材料。 |
| 89–90 | `recompute/unitcheck.py` | 2 | 核对 03 内的 48 个冻结单元，不访问 05 工作副本。 |
| 91–97 | `recompute/verifyloc.py` | 7 | 在两个分区间解析来源标签、单元稿件及本批结果。按逻辑名称还原原项目相对路径。 |
| 98–104 | `recompute/recompute.py` | 7 | 从代码根启动，输出至数据根下的单独批次。校验双份代码、登记全集和两个摘要。 |
| 105–106 | `recompute/checklist.py` | 2 | 更新启动位置与批次路径帮助。 |
| 107–116 | `recompute/compare.py` | 10 | 按真实路径验证两个新批次的文件、访问事件、登记集合、写入位置和布局摘要。 |

## 逐处差异

### idiolects/dialects_v2/__init__.py

原始包内键为 `project/idiolects/dialects_v2/__init__.py`。

- 原版 SHA-256 为 `8a42e0d5ae6961297c12939693cc892712d06920896acc3fef32c54ff7a0e74e`。
- 运行版 SHA-256 为 `35c53e9d412f48c414654aef595de06c1166451b16bf2173fe82633f08c44cd2`。

**1**　原版 第1行后 → 运行版 L2–7

```diff
+
+# The frozen predictor verifies audit.py itself. Resolve its archive after import.
+from idiolects import config as _config
+from . import audit as _audit
+
+_audit.BASE = _config.ARCHIVES / _audit.NAME
```


### idiolects/dialects_v2/figures.py

原始包内键为 `project/idiolects/dialects_v2/figures.py`。

- 原版 SHA-256 为 `86d5f3342beafceacbdfee6e580ef8d9cc5148de32f5cc235c2de4178968897b`。
- 运行版 SHA-256 为 `bb00502bc43d5e6f14429ac1baccf54fc0af0796446ec1e75e7ad8ad3857c03a`。

**2**　原版 L15 → 运行版 L15–17

```diff
-OUT=Path(__file__).resolve().parents[1]/"results/dialects_v2"
+from idiolects import config
+
+OUT=config.RESULTS/"dialects_v2"
```


### idiolects/idiolects/config.py

原始包内键为 `project/idiolects/idiolects/config.py`。

- 原版 SHA-256 为 `d968d9be787b60b6694a0c0ebf093fff681983c6c2abe7f424207c537774f68c`。
- 运行版 SHA-256 为 `ee0385893874224418b7a3bf7eb2e0b29f142c66be982399fd3eda691de3fe5c`。

**3**　原版 L1 → 运行版 L1

```diff
-"""Config loading and canonical paths. Everything resolves relative to the repo root."""
+"""Config loading and canonical paths. Code, data and frozen archives have separate roots."""
```

**4**　原版 L15–16 → 运行版 L15–18

```diff
-DATA = Path(os.environ.get("IDIOLECTS_DATA", ROOT / "data"))
-RESULTS = Path(os.environ.get("IDIOLECTS_RESULTS", ROOT / "results"))
+DATA_ROOT = Path(os.environ.get("IDIOLECTS_DATA_ROOT", ROOT.parents[1] / "data")).absolute()
+DATA = Path(os.environ.get("IDIOLECTS_DATA", DATA_ROOT))
+RESULTS = Path(os.environ.get("IDIOLECTS_RESULTS", DATA_ROOT / "results"))
+ARCHIVES = Path(os.environ.get("IDIOLECTS_ARCHIVES", DATA_ROOT / "archives"))
```

**5**　原版 L50 → 运行版 L53–65

```diff
-    return (m["local_path"], None) if m.get("local_path") else (m["hf_id"], m.get("revision"))
+    # Prefer an explicit deployment, then the matching offline tokenizer snapshot.
+    if m.get("local_path"):
+        return m["local_path"], None
+    local = DATA / "tokenizers" / mid
+    marker = local / "VERIFIED.json"
+    if marker.is_file():
+        pinned = json.loads(marker.read_bytes())
+        if pinned["hf_id"] != m["hf_id"] or pinned["revision"] != m.get("revision"):
+            raise ValueError("Tokenizer revision mismatch: " + mid)
+        if not all((local / name).is_file() for name in pinned["files"]):
+            raise FileNotFoundError("Incomplete tokenizer snapshot: " + mid)
+        return str(local), None
+    return m["hf_id"], m.get("revision")
```


### idiolects/manuscript/sources.py

原始包内键为 `project/idiolects/manuscript/sources.py`。

- 原版 SHA-256 为 `e93ea0051459abb3d98eb86bcec510cc9c0fb990706c95b9ad1326fe06ff93b3`。
- 运行版 SHA-256 为 `f50f32d101c83b02a9b9135a0819ae004d9c491f63864af5decab4f8f6f995e7`。

**6**　原版 第7行后 → 运行版 L8

```diff
+from idiolects import config
```

**7**　原版 L12 → 运行版 L13

```diff
-OUTPUT = ROOT / "idiolects/results/paper"
+OUTPUT = config.RESULTS / "paper"
```


### recompute/attest.py

原始包内键为 `recompute/attest.py`。

- 原版 SHA-256 为 `b2edb9d6c46440ea49c87852b00fbfcecd8450f03770aa7ebd25ecec7eb8fe63`。
- 运行版 SHA-256 为 `c617f0784205e3ad0a31a54b1a73e2b560a307c587e1e2d8df706e472187fd5c`。

**8**　原版 L5 → 运行版 L5

```diff
-from catalog import PACKAGE,CODE,RUNS,registry,put,directory,sha256,MANIFEST,regular
+from catalog import REPO,CODE,RUNS,registry,put,directory,sha256,MANIFEST,regular
```

**9**　原版 L12 → 运行版 L12

```diff
-    assert Path.cwd().resolve()==PACKAGE,'请先进入 release 根目录'
+    assert Path.cwd().resolve()==REPO,'请先进入 code 根目录'
```

**10**　原版 第43行后 → 运行版 L44

```diff
+    reg.controls()
```


### recompute/auditlib.py

原始包内键为 `recompute/auditlib.py`。

- 原版 SHA-256 为 `8ae3ebae6b3b9718a56e1be583da19f1dd474c6f6c8e042e856f4eb595255b97`。
- 运行版 SHA-256 为 `43634676893c52793fc6f09892493ea50a470b0af1889895473f1f1d57c5bd04`。

**11**　原版 第6行后 → 运行版 L7

```diff
+from catalog import BASELINE, DOCUMENTS, REPO, project_file, project_rel, run_rel
```

**12**　原版 L11 → 运行版 L12

```diff
-DOC=ROOT/'final_prep_2026-12-14'
+DOC=DOCUMENTS/'final_prep_2026-12-14'
```

**13**　原版 L17–18 → 运行版 L18–20

```diff
-LIB=ROOT/'idiolects'
-RES=LIB/'results'
+LIB=REPO/'idiolects'
+INPUTS=PROJECT/'idiolects/data'
+RES=PROJECT/'idiolects/results'
```

**14**　原版 L25 → 运行版 L27

```diff
-STORY=ROOT/'02ACL_新故事_摘要与引言_2026-12-14.md'
+STORY=DOCUMENTS/'02ACL_新故事_摘要与引言_2026-12-14.md'
```

**15**　原版 第40行后 → 运行版 L43

```diff
+os.environ.update(IDIOLECTS_DATA=str(INPUTS),IDIOLECTS_RESULTS=str(RES),IDIOLECTS_ARCHIVES=str(ARC))
```

**16**　原版 L91 → 运行版 L94

```diff
-        src=LIB/'data/tokenizers'/m
+        src=INPUTS/'tokenizers'/m
```


### recompute/bindings.py

原始包内键为 `recompute/bindings.py`。

- 原版 SHA-256 为 `58acb65116c791a659906a08e19017b82a2de0e822a39773ecf765fd8500ddb9`。
- 运行版 SHA-256 为 `295e71cb0a4d49a41e787520b42365a343619f8912e1d3c1afc84f7cc3001d7c`。

**17**　原版 L234 → 运行版 L234

```diff
-    static=ts(CODE/'现稿绑定.tsv')
+    static=ts(registry().path('recompute/现稿绑定.tsv'))
```


### recompute/book.py

原始包内键为 `recompute/book.py`。

- 原版 SHA-256 为 `ea2110f4e7b0cc585c3bbe7c7ad93fb91edf24ba3ce5c5ff5646bb276efafdef`。
- 运行版 SHA-256 为 `93db90d5dc9d6ae6fa6f94b5c70504369a921aed876f497511102b7e84a6c403`。

**18**　原版 L19 → 运行版 L19

```diff
-def js(f):return read(ROOT/f)
+def js(f):return read(project_file(f))
```

**19**　原版 L26 → 运行版 L26

```diff
-    return table(ROOT/f)
+    return table(project_file(f))
```


### recompute/catalog.py

原始包内键为 `recompute/catalog.py`。

- 原版 SHA-256 为 `7c154e4fdd197041d258d82834bf2fc68baadc84202a77a0460d7499be1391e4`。
- 运行版 SHA-256 为 `88ab343a86b290b925897a8950e06294230faf3b100025d1b1553750c3bd06ba`。

**20**　原版 L11 → 运行版 L11–15

```diff
-PACKAGE = CODE.parent
+REPO = CODE.parent
+# 数据目录可整棵迁移。解析时不搜索工作区、主目录或其他副本。
+PACKAGE = Path(os.environ.get('IDIOLECTS_DATA_ROOT', REPO.parent / 'data')).absolute()
+if PACKAGE.resolve() != PACKAGE or any(p.is_relative_to(q) for p,q in ((PACKAGE,REPO),(REPO,PACKAGE))):
+    raise ValueError('数据根须为独立的真实目录')
```

**21**　原版 L13 → 运行版 L17–19

```diff
-FROZEN = PROJECT / 'final_prep_2026-12-14' / 'recompute_output'
+BASELINE = PACKAGE / 'baseline'
+DOCUMENTS = BASELINE / 'project'
+FROZEN = DOCUMENTS / 'final_prep_2026-12-14' / 'recompute_output'
```

**22**　原版 L16–18 → 运行版 L22–29

```diff
-RUNS = PACKAGE / 'runs'
-MANIFEST = PACKAGE / 'MANIFEST.tsv'
-MSEAL = PACKAGE / 'MANIFEST.tsv.sha256'
+RUNS = PACKAGE / 'acceptance'
+MANIFEST = BASELINE / '原包/MANIFEST.tsv'
+MSEAL = BASELINE / '原包/MANIFEST.tsv.sha256'
+LAYOUT = BASELINE / '实物路径.tsv'
+LSEAL = BASELINE / '实物路径.tsv.sha256'
+CONTROLS = (MANIFEST, MSEAL, LAYOUT, LSEAL)
+PIN = 'ac844a89f36b0a8c76f7924d9e1e033e6de7ddf73c9627c62a8f22d53199df7e'
+AREAS = {'03': PACKAGE, '04': REPO}
```

**23**　原版 L55–56 → 运行版 L66–67

```diff
-    if p!=PACKAGE:
-        assert p.is_relative_to(PACKAGE)
+    if p not in (PACKAGE, REPO):
+        assert p.is_relative_to(PACKAGE) or p.is_relative_to(REPO)
```

**24**　原版 第71行后 → 运行版 L83–119

```diff
+def area_name(path):
+    """访问日志保留真实分区与相对路径，不能将两个根下的同名实物合并。"""
+    for area,root in AREAS.items():
+        if path.is_relative_to(root):
+            return area+'/'+path.relative_to(root).as_posix()
+    raise ValueError('分区外路径 '+str(path))
+
+def area_path(name):
+    area,sep,relative=name.partition('/')
+    assert sep and area in AREAS
+    p=AREAS[area]/valid(relative)
+    if p.is_relative_to(RUNS):
+        raise ValueError('运行记录不能充当静态输入')
+    return p
+
+def project_file(name):
+    """史料按原样查找。即使同名的执行脚本已适配，也读取当时登记的字节。"""
+    # 引言报表也会传入已解析的完整来源路径。只有原件登记位置完全相同才接受。
+    path=Path(name)
+    if path.is_absolute():
+        key=valid(project_rel(path)).as_posix()
+        source=registry().path('project/'+key)
+        if str(name)!=str(source):
+            raise ValueError('来源与登记位置不同 '+str(name))
+        return source
+    return registry().path('project/'+valid(str(name)).as_posix())
+
+def project_rel(path):
+    """把数据、冻结文档和代码还原为来源标签使用的项目内名称。"""
+    for root in (PROJECT, DOCUMENTS, REPO):
+        if path.is_relative_to(root):
+            return path.relative_to(root).as_posix()
+    raise ValueError('非项目来源 '+str(path))
+
+def run_rel(path):
+    return 'runs/'+path.relative_to(RUNS).as_posix()
+
```

**25**　原版 L74 → 运行版 L122

```diff
-        for p in (MANIFEST,MSEAL):
+        for p in CONTROLS:
```

**26**　原版 第76行后 → 运行版 L125

```diff
+        assert self.digest==PIN
```

**27**　原版 第77行后 → 运行版 L127–128

```diff
+        self.layout=sha256(LAYOUT)
+        assert LSEAL.read_text(encoding='utf8')==self.layout+'  实物路径.tsv\n'
```

**28**　原版 第129行后 → 运行版 L181–223

```diff
+        self.bind_layout()
+
+    def bind_layout(self):
+        # 原表的 3,533 件全部保留。新增运行版只允许对应同名 Python 入口或路径模块。
+        self.originals={}
+        self.adapted={}
+        self.paths={}
+        self.registered={area_name(p):p for p in CONTROLS}
+        for r in ts(LAYOUT):
+            k=r['包内路径']
+            assert k not in self.originals and nh(r)==nh(self.files[k]),k
+            label=r['分区路径']
+            p=area_path(label)
+            assert label not in self.registered
+            self.registered[label]=p
+            self.originals[k]=(p,nh(r))
+            self.paths[k]=p
+            active=r['运行版']
+            if active:
+                assert k.endswith('.py') and k.startswith(('recompute/','project/idiolects/'))
+                assert active=='04/'+k.removeprefix('project/') and active not in self.registered
+                assert p==BASELINE/'适配前'/(k+'.txt')
+                script=area_path(active)
+                value=int(r['运行字节数']),r['运行SHA-256']
+                assert value[0]>0 and re.fullmatch('[0-9a-f]{64}',value[1])
+                self.registered[active]=script
+                self.adapted[k]=(script,value)
+                # 新报表给执行入口签名。实验史料的原 F 编号、代码行号始终指向原件。
+                if k.startswith('recompute/'):
+                    assert self.files[k]['方式']=='新建' and not self.files[k]['原F编号']
+                    self.paths[k]=script
+                    self.files[k]={**self.files[k],'字节数':str(value[0]),'SHA-256':value[1]}
+            else:
+                assert not r['运行字节数'] and not r['运行SHA-256']
+        assert self.originals.keys()==self.files.keys() and len(self.files)==3533
+        assert len({a.casefold() for a in self.registered})==len(self.registered)
+        assert len(self.registered)==len(self.files)+len(CONTROLS)+len(self.adapted)
+        assert self.paths['recompute/catalog.py']==CODE/'catalog.py'
+
+    def controls(self):
+        assert sha256(MANIFEST)==self.digest==PIN and sha256(LAYOUT)==self.layout
+        assert MSEAL.read_text(encoding='ascii')==self.digest+'  MANIFEST.tsv\n'
+        assert LSEAL.read_text(encoding='utf8')==self.layout+'  实物路径.tsv\n'
```

**29**　原版 L142 → 运行版 L236

```diff
-        return PACKAGE/name
+        return self.paths[name]
```

**30**　原版 L162–163 → 运行版 L256–261

```diff
-        p=self.path(name)
-        assert (regular(p),sha256(p))==nh(self.files[name]),name
+        p,expected=self.originals[name]
+        assert (regular(p),sha256(p))==expected,name
+        if name in self.adapted:
+            script,value=self.adapted[name]
+            assert (regular(script),sha256(script))==value,script
+        assert (self.path(name),nh(self.files[name])) in (self.originals[name],self.adapted.get(name))
```

**31**　原版 第209行后 → 运行版 L308

```diff
+        self.controls()
```

**32**　原版 L222 → 运行版 L321–322

```diff
-        notes=dict(manifest=self.digest,physical=len(checked),bytes=sum(nh(self.files[f])[0] for f in checked),
+        notes=dict(manifest=self.digest,physical=len(checked),bytes=sum(self.originals[f][1][0] for f in checked),
+                   layout=self.layout,adapted=len(self.adapted),registered=len(self.registered),
```

**33**　原版 L225 → 运行版 L325

```diff
-        assert self.digest==sha256(MANIFEST)
+        self.controls()
```


### recompute/certify.py

原始包内键为 `recompute/certify.py`。

- 原版 SHA-256 为 `1cd0915f6c248a0534fc37d4bc41f18feb8c3e7e907e67639561fd5dbdb42c8a`。
- 运行版 SHA-256 为 `f091924f5e5de7af6dc413d3c38c16207b22c250da5b9881b4210c13ae59c3c0`。

**34**　原版 L7 → 运行版 L7

```diff
-    pref=str(alt.relative_to(PACKAGE))+'/'
+    pref='project/'+project_rel(alt)+'/'
```


### recompute/cross.py

原始包内键为 `recompute/cross.py`。

- 原版 SHA-256 为 `8789c71ebc1a9b67d9eac34305acf9889395fef95d34a3b8bcbd6f18d61641ca`。
- 运行版 SHA-256 为 `7a333e8866121c2645f89ed3894437730731580b299e6a9d160de754c48a05cc`。

**35**　原版 L40 → 运行版 L40

```diff
-    bib=(ROOT/'02ACL_引用核对_2026-12-14.bib').read_text()
+    bib=(DOCUMENTS/'02ACL_引用核对_2026-12-14.bib').read_text()
```

**36**　原版 L43 → 运行版 L43

```diff
-    prereg=(ROOT/'docs/prereg_v1.md').read_text()
+    prereg=(REPO/'docs/prereg_v1.md').read_text()
```


### recompute/evidence.py

原始包内键为 `recompute/evidence.py`。

- 原版 SHA-256 为 `339dc60d05cf7de0f61c47484369bc00a65231b10e5f2aa71234da8dab412d2d`。
- 运行版 SHA-256 为 `b9bd6163e0da0cbd091cf6c35b341902478c935463fe594856b28bfcf16452a7`。

**37**　原版 L5 → 运行版 L5

```diff
-from catalog import PACKAGE,RUNS,valid,regular,nh,sha256,ts,registry
+from catalog import REPO,RUNS,area_name,valid,regular,nh,sha256,ts,registry
```

**38**　原版 L53 → 运行版 L53

```diff
-            path=PACKAGE/valid(name)
+            path=RUNS/valid(name).relative_to('runs')
```

**39**　原版 第99行后 → 运行版 L100

```diff
+    assert data['layout']==registry().layout
```

**40**　原版 L116–117 → 运行版 L117–118

```diff
-    assert data['entry']==sha256(PACKAGE/'recompute/recompute.py')
-    assert data['common']==sha256(PACKAGE/'recompute/auditlib.py')
+    assert data['entry']==sha256(REPO/'recompute/recompute.py')
+    assert data['common']==sha256(REPO/'recompute/auditlib.py')
```

**41**　原版 L121 → 运行版 L122

```diff
-        assert r['script']==sha256(PACKAGE/'recompute'/(name+'.py'))
+        assert r['script']==sha256(REPO/'recompute'/(name+'.py'))
```

**42**　原版 L124 → 运行版 L125

```diff
-    assert audit['distinct_frozen_inputs']>=len(registry().files)
+    assert audit['distinct_frozen_inputs']==len(registry().registered)
```

**43**　原版 L127 → 运行版 L128–129

```diff
-    assert isolation['landlock_abi']>=3 and isolation['writable']=='runs/'+batch.name
+    assert isolation['landlock_abi']>=3 and isolation['writable']==area_name(batch)
+    assert isolation['layout_sha256']==registry().layout and isolation['readable_files']==len(registry().registered)
```


### recompute/guard.py

原始包内键为 `recompute/guard.py`。

- 原版 SHA-256 为 `1bc9eae4adda800de734adfacc5d5b7f850613004f02940eec90150c6751db0a`。
- 运行版 SHA-256 为 `e778a1c378b89a7731c24b277e8e1b719a1da03944a544df91fa36d35317d24a`。

**44**　原版 L10 → 运行版 L10

```diff
-from catalog import CODE, PACKAGE, PROJECT, MANIFEST, MSEAL, RUNS, directory, regular, registry, put
+from catalog import CODE, REPO, PACKAGE, PROJECT, RUNS, directory, regular, registry, put, area_name, area_path
```

**45**　原版 L12 → 运行版 L12

```diff
-DEFAULT_R='/home/user/.local/share/machine-idiolects/r-env/bin/Rscript'
+DEFAULT_R=os.environ.get('IDIOLECTS_RSCRIPT','/home/user/.local/share/machine-idiolects/r-env/bin/Rscript')
```

**46**　原版 L44 → 运行版 L44–46

```diff
-        assert path not in (Path('/'),Path('/home'),Path.home()) and not PACKAGE.is_relative_to(path)
+        assert path not in (Path('/'),Path('/home'),Path.home())
+        assert all(not root.is_relative_to(path) and not path.is_relative_to(root)
+                   for root in (PACKAGE,REPO))
```

**47**　原版 L55 → 运行版 L57

```diff
-             GIT_OPTIONAL_LOCKS='0',RECONCILE_CORES='8')
+             GIT_OPTIONAL_LOCKS='0',RECONCILE_CORES='8',IDIOLECTS_DATA_ROOT=str(PACKAGE))
```

**48**　原版 L115–116 → 运行版 L117–120

```diff
-    allow(PACKAGE,listing)
-    for p in [MANIFEST,MSEAL,*(PACKAGE/k for k in data.files)]:
+    # 两个根只授权列目录。文件内容须按旧指纹和执行版登记逐件放行。
+    for root in (PACKAGE,REPO):
+        allow(root,listing)
+    for p in data.registered.values():
```

**49**　原版 L135–136 → 运行版 L139–141

```diff
-              readable_files=len(data.files)+2,read_runtime=sorted(libs),inherited_by='全部子进程，含 R、SQLite 和补充包',
-              writable='runs/'+batch.name,restricted=True,comparison_only=[v.name for v in receipts])
+              readable_files=len(data.registered),read_runtime=sorted(libs),inherited_by='全部子进程，含 R、SQLite 和补充包',
+              roots={'03':str(PACKAGE),'04':str(REPO)},layout_sha256=data.layout,
+              writable=area_name(batch),restricted=True,comparison_only=[v.name for v in receipts])
```

**50**　原版 L145 → 运行版 L150

```diff
-    package=str(PACKAGE)+'/'
+    roots=(str(PACKAGE)+'/',str(REPO)+'/')
```

**51**　原版 L164 → 运行版 L169

```diff
-            p=p[len(package):]
+            p=area_name(Path(p))
```

**52**　原版 L167 → 运行版 L172

```diff
-            p=p[len(package):]
+            p=area_name(Path(p))
```

**53**　原版 L170 → 运行版 L175

```diff
-        elif not write and (p.startswith(package) or p==str(PACKAGE)):
+        elif not write and (p.startswith(roots) or p+'/' in roots):
```

**54**　原版 L172–173 → 运行版 L177–178

```diff
-            p=p[len(package):]
-            if p.startswith('runs/') or '.git' in p.split('/'):
+            p=area_name(Path(p))
+            if p=='03/acceptance' or p.startswith('03/acceptance/') or '.git' in p.split('/'):
```

**55**　原版 L214 → 运行版 L219

```diff
-    registered=set(registry().files)|{'MANIFEST.tsv','MANIFEST.tsv.sha256'}
+    registered=set(registry().registered)
```

**56**　原版 L231 → 运行版 L236

```diff
-                        elif (PACKAGE/path).is_file():
+                        elif area_path(path).is_file():
```


### recompute/index_text.py

原始包内键为 `recompute/index_text.py`。

- 原版 SHA-256 为 `f984c3b9d369892b4f8ed2ec2d2d0927a8b2ec73e9d21504dad5daf7640c13b4`。
- 运行版 SHA-256 为 `1a2190b59151fdb43480c108285e49962bd52f485d7a164b73262b98e2ea2e7b`。

**57**　原版 L49 → 运行版 L49

```diff
-        '在 release 根目录运行。软件版本为 Python '+running+'。R 的本轮运行记录见[重拟合原始输出](../../混合/refit.json)。详细版本列在完整性检查 JSON。解释器与系统库由本机提供，模型权重不在包内。',
+        '在 code 根目录运行。软件版本为 Python '+running+'。R 的本轮运行记录见[重拟合原始输出](../../混合/refit.json)。详细版本列在完整性检查 JSON。解释器与系统库由本机提供，模型权重不在包内。',
```

**58**　原版 L51 → 运行版 L51

```diff
-        '以 project/ 为相对根，'+mono('@/')+' 从 release 根定位。编号、绝对外部路径的旧记录和包内实物分别核对。',alias_md(),
+        '以 project/ 为相对根，'+mono('@/')+' 指原核验包逻辑根。静态文件查[实物路径](../../../../baseline/实物路径.tsv)，runs/ 对应数据根下的acceptance/。编号、绝对外部路径的旧记录和包内实物分别核对。',alias_md(),
```

**59**　原版 L102 → 运行版 L102

```diff
-           '按实验复查可用[分组摘要](文件组校验.json)。从包根运行 '+mono('/home/user/.venvs/machine-idiolects/bin/python -I -B recompute/checklist.py '+CALC.name)+'。',
+           '按实验复查可用[分组摘要](文件组校验.json)。从 code 运行 '+mono('/home/user/.venvs/machine-idiolects/bin/python -I -B recompute/checklist.py '+CALC.name)+'。',
```


### recompute/integrity.py

原始包内键为 `recompute/integrity.py`。

- 原版 SHA-256 为 `c169ce6a66fba2612a36e9e3d67832e3182048cb9d1b87629bb56a2e1668c9af`。
- 运行版 SHA-256 为 `faf3bc64bf7b7ca8ed2b2248e6f48ef57e13b573fa66ff879b2ae166b6e901ff`。

**60**　原版 L16 → 运行版 L16

```diff
-        keep.add(data.path(key))
+        keep.add((Path(name),data.path(key)))
```

**61**　原版 L36–37 → 运行版 L36–37

```diff
-    for i,p in enumerate(paths):
-        k=str(p.relative_to(ROOT))
+    for i,(relative,p) in enumerate(paths):
+        k=str(relative)
```

**62**　原版 L67 → 运行版 L67

```diff
-    for p in [P/'Supplement.zip',LIB/'data/raw/musique/official_data.zip']:
+    for p in [P/'Supplement.zip',INPUTS/'raw/musique/official_data.zip']:
```


### recompute/makebook.py

原始包内键为 `recompute/makebook.py`。

- 原版 SHA-256 为 `7919466a822816ff1ef5d04b732a8532ad0ab1700a3afd1b90eca3e727731ab5`。
- 运行版 SHA-256 为 `762930ea43f95e905a8a996aa0b04b01e525e16ab61a535772d61d56a23ae063`。

**63**　原版 L7 → 运行版 L7

```diff
-from catalog import AUDIT as AUDIT_ROOT,CODE as ENGINE
+from catalog import AUDIT as AUDIT_ROOT
```

**64**　原版 L11 → 运行版 L11

```diff
-BATCH=str(CALC.relative_to(PACKAGE))
+BATCH=run_rel(CALC)
```

**65**　原版 L18 → 运行版 L18

```diff
-# 在 release 根目录运行，默认生成唯一新批次
+# 在 code 根目录运行，默认生成唯一新批次
```

**66**　原版 L205 → 运行版 L205

```diff
-        if q.get('raw_file')==str(REC.relative_to(ROOT)):
+        if q.get('raw_file')==project_rel(REC):
```

**67**　原版 L261 → 运行版 L261

```diff
-    add={v['现稿位置']:v for v in ts(ENGINE/'现稿绑定.tsv')}
+    add={v['现稿位置']:v for v in ts(registry().path('recompute/现稿绑定.tsv'))}
```


### recompute/materials_index.py

原始包内键为 `recompute/materials_index.py`。

- 原版 SHA-256 为 `40878646623ce8300c665a3440690320ceaf41cee16b5d33006b8cc88d0674ad`。
- 运行版 SHA-256 为 `f108992da713f8417a4559b30355592b3ed56de8d4e334739e0e3dbdff6cfdca`。

**68**　原版 L250 → 运行版 L250

```diff
-                put('结果及依据',str((STORY if group=='B' else REC).relative_to(ROOT)))
+                put('结果及依据',project_rel(STORY if group=='B' else REC))
```


### recompute/more_history.py

原始包内键为 `recompute/more_history.py`。

- 原版 SHA-256 为 `92bfb975e05c19b7f66b112c428b966636dd2893a4d4caef2693b7f2a1b61cbf`。
- 运行版 SHA-256 为 `9e6ff1da2c9f2398cd82d7b6f7156a4bf44cc152c2a7445e1a26023cf20ce404`。

**69**　原版 L19 → 运行版 L19

```diff
-        src=LIB/f'data/instances/longmemeval/{split}.jsonl'
+        src=INPUTS/f'instances/longmemeval/{split}.jsonl'
```

**70**　原版 L62 → 运行版 L62

```diff
-    abc=LIB/'data/raw/musique/musique_ans_v1.0_dev.jsonl'
+    abc=INPUTS/'raw/musique/musique_ans_v1.0_dev.jsonl'
```

**71**　原版 L161 → 运行版 L161

```diff
-    plan=(ROOT/'docs/experimental_plan.md').read_text()
+    plan=(REPO/'docs/experimental_plan.md').read_text()
```


### recompute/nine.py

原始包内键为 `recompute/nine.py`。

- 原版 SHA-256 为 `195944b516d6bc9129fe2a55e7f8b624c9c9a4309a51eedc9247539da36bddac`。
- 运行版 SHA-256 为 `ae5aa3c29efb9303a004931dd8b562ace3a6a3fbaa01238100511dd3abb4560d`。

**72**　原版 L11 → 运行版 L11

```diff
-    rows=readtsv(CODE/'缓存目录摘录.tsv')
+    rows=readtsv(registry().path('recompute/缓存目录摘录.tsv'))
```


### recompute/reconcile_text.py

原始包内键为 `recompute/reconcile_text.py`。

- 原版 SHA-256 为 `a98bdc2e2a3c2a79028351868ba1e5a7bce238e4a9e6ef2b95cb73a1b0c76afb`。
- 运行版 SHA-256 为 `7303a5a0c4a5a71a88978e0d36c4d82bbbd22b07090e6c526f4877f0f0c48db9`。

**73**　原版 L69–70 → 运行版 L69–70

```diff
-        '命令从 release 根目录执行。定义下列函数后可单独运行明细中的分组命令，默认使用新的批次目录。',
-        COMMAND,'路径从 project/ 起算。'+mono('@/')+' 表示包根目录。压缩包成员以 ! 分隔。实际包内路径见[文件指纹](文件指纹.tsv)。',alias_md()])
+        '命令从 code 根目录执行。定义下列函数后可单独运行明细中的分组命令，默认使用新的批次目录。',
+        COMMAND,'路径从 project/ 起算。'+mono('@/')+' 表示原核验包逻辑根。压缩包成员以 ! 分隔。查[文件指纹](文件指纹.tsv)和[实物路径](../../../../baseline/实物路径.tsv)，runs/ 对应数据根下的acceptance/。',alias_md()])
```


### recompute/review/chronology.py

原始包内键为 `recompute/review/chronology.py`。

- 原版 SHA-256 为 `96360b7cf29d5fdea9c33249b60250ba883ed2a42774b921562d8f2b9fe481f7`。
- 运行版 SHA-256 为 `e1deeeeca56b9bcec5dd2c44d00b1ea30d6ef7b9af2cf3fcc2297dab0e5cc043`。

**74**　原版 L8 → 运行版 L8

```diff
-files=[base/'idiolects/scripts/run_msq_reserve_intervention.py',f/'summaries.jsonl',f/'controlled_pairs.jsonl']
+files=[project_file('idiolects/scripts/run_msq_reserve_intervention.py'),f/'summaries.jsonl',f/'controlled_pairs.jsonl']
```

**75**　原版 L10 → 运行版 L10

```diff
-    assert all(archive.read(str(i.relative_to(base)))==i.read_bytes() for i in files)
+    assert all(archive.read(project_rel(i))==i.read_bytes() for i in files)
```

**76**　原版 L30 → 运行版 L30

```diff
-       verified_against_archive=[str(i.relative_to(base)) for i in files])
+       verified_against_archive=[project_rel(i) for i in files])
```


### recompute/review/direct_check.py

原始包内键为 `recompute/review/direct_check.py`。

- 原版 SHA-256 为 `43c770af6126474cb13783889820705fa53d5422a27c41c6d2125b17468423aa`。
- 运行版 SHA-256 为 `8b256c8f65cb2674f2be6f3b67c6b7973fdacd59214ec7db9ff643cfa7410740`。

**77**　原版 L88 → 运行版 L88

```diff
-    else:lines=(base/path).read_text(encoding='utf-8-sig').splitlines()
+    else:lines=project_file(path).read_text(encoding='utf-8-sig').splitlines()
```


### recompute/review/integrity.py

原始包内键为 `recompute/review/integrity.py`。

- 原版 SHA-256 为 `d678b6110ae6a2cfaea2fddc0761e45cf85620b195e058fd41d454463161d73c`。
- 运行版 SHA-256 为 `c834a3f58a0b048b4ae7e0e6404e11c9f1eeb669e27cd8d3f2d291ff47bff71b`。

**78**　原版 L102 → 运行版 L102

```diff
-                if not any((base/p).exists() and sha_file(base/p)==s for p in opts):current.append(name)
+                if not any('project/'+p in reg.files and project_file(p).exists() and sha_file(project_file(p))==s for p in opts):current.append(name)
```


### recompute/review/records.py

原始包内键为 `recompute/review/records.py`。

- 原版 SHA-256 为 `cb8e06296969d978687478b0f591613e4173435f9b9f182693fd1fc14678897d`。
- 运行版 SHA-256 为 `2481af73fbc93f6732dd061f3e039047c3e4efae83a981dce719c2c586acf598`。

**79**　原版 第9行后 → 运行版 L10

```diff
+from catalog import REPO, project_file, project_rel
```

**80**　原版 L66–67 → 运行版 L67–68

```diff
-            return take(js(base/path),addr)
-        data=(base/path).read_bytes()
+            return take(js(project_file(path)),addr)
+        data=project_file(path).read_bytes()
```


### recompute/review/sources.py

原始包内键为 `recompute/review/sources.py`。

- 原版 SHA-256 为 `701dd87aec1b983e8b508e91fa47731023dcdf75faa1d8893e6acd91f9085065`。
- 运行版 SHA-256 为 `bec1036177ba00731eae57dae06800832ff107834da1e532fee218f8c31cb353`。

**81**　原版 L22 → 运行版 L22

```diff
-        with read_verified(base/path) as f:yield f
+        with read_verified(project_file(path)) as f:yield f
```


### recompute/review/targeted.py

原始包内键为 `recompute/review/targeted.py`。

- 原版 SHA-256 为 `fbb3bae336eedf7d1fbf69693900c7d09a579bf5cd97d013a64c68645d287409`。
- 运行版 SHA-256 为 `d621a124014f2aa0e3883d9c0a6c2390a6e6dc71d5f6b975a2142efb313f3b0b`。

**82**　原版 L13 → 运行版 L13

```diff
-    model=yaml.safe_load((base/'idiolects/configs/models.yaml').read_bytes())['models']
+    model=yaml.safe_load(project_file('idiolects/configs/models.yaml').read_bytes())['models']
```

**83**　原版 L15 → 运行版 L15

```diff
-    codebase=base/'idiolects/idiolects'
+    codebase=REPO/'idiolects/idiolects'
```

**84**　原版 L29 → 运行版 L29–30

```diff
-                if not (base/x).is_file() or z.read(x)!=(base/x).read_bytes():paths.append(x)
+                if ('project/'+x not in registry().files or not project_file(x).is_file()
+                        or z.read(x)!=project_file(x).read_bytes()):paths.append(x)
```


### recompute/review/v1check.py

原始包内键为 `recompute/review/v1check.py`。

- 原版 SHA-256 为 `2687a29222da4cea3317bb657272c947e2f22e71b668b7853e29d641a247cab3`。
- 运行版 SHA-256 为 `ee29e456aae770259a7eb67c2799e6f6ff4097f86baa841226c511687f025350`。

**85**　原版 L37 → 运行版 L37

```diff
-    changed=[p for p in visible if sha_file(base/p)!=man['files'][p][1]]
+    changed=[p for p in visible if sha_file(project_file(p))!=man['files'][p][1]]
```


### recompute/review/recheck.py

原始包内键为 `recompute/review/recheck.py`。

- 原版 SHA-256 为 `614972058b7e1cf06bfad8f9e56d2d1ab02b11f3cb079815f42bf7fe84e7c2d3`。
- 运行版 SHA-256 为 `be4ee35bbdb99b91e31e29c19dfeeab2a0e1fba5c630a2c4f868de7022551aa7`。

**86**　原版 L57 → 运行版 L57

```diff
-    prefix=ROOT.relative_to(CODE.parent).as_posix()+'/'
+    prefix='project/'+ROOT.relative_to(WORKSPACE).as_posix()+'/'
```


### recompute/sample.py

原始包内键为 `recompute/sample.py`。

- 原版 SHA-256 为 `294f9a1afb6ef766ded2d3751cac2660bb47bd946376894cf5ca049e5223b2d1`。
- 运行版 SHA-256 为 `648f40d722861d77df05d6a674c242798856b558aae8402f2dea5b0aa8f8efbc`。

**87**　原版 L22 → 运行版 L22

```diff
-            raw=read(LIB/'data/raw/longmemeval/longmemeval_s.json')
+            raw=read(INPUTS/'raw/longmemeval/longmemeval_s.json')
```

**88**　原版 L41 → 运行版 L41

```diff
-    p=LIB/'data/raw/musique'
+    p=INPUTS/'raw/musique'
```


### recompute/unitcheck.py

原始包内键为 `recompute/unitcheck.py`。

- 原版 SHA-256 为 `8875ab9f95c3bddf243e87fcea4283115ff0d56a907526b9b9dbc7a161a89462`。
- 运行版 SHA-256 为 `85683c536778afc8cf8a25e3c1a44d40b7a35e7dba4c234827acd56e1c0bf163`。

**89**　原版 L3 → 运行版 L3

```diff
-from catalog import AUDIT,PACKAGE,ts,nh
+from catalog import AUDIT,BASELINE,ts,nh
```

**90**　原版 L6 → 运行版 L6

```diff
-    results=PACKAGE/'results'
+    results=BASELINE/'results'
```


### recompute/verifyloc.py

原始包内键为 `recompute/verifyloc.py`。

- 原版 SHA-256 为 `6310c2b7e5bfb3663a60619169b52853434ed265dafe9783c0b17933a059818d`。
- 运行版 SHA-256 为 `eb8c490338e0401ae8f9c1f0116037522837535c6766906799dabf47d47cebdc`。

**91**　原版 L12 → 运行版 L12

```diff
-        if path.startswith(a+'/'):return str(base.relative_to(ROOT))+'/'+path[len(a)+1:]
+        if path.startswith(a+'/'):return project_rel(base)+'/'+path[len(a)+1:]
```

**92**　原版 L25 → 运行版 L25

```diff
-    return '@/'+p.relative_to(PACKAGE).as_posix()
+    return '@/'+run_rel(p)
```

**93**　原版 L83 → 运行版 L83

```diff
-            decision=str((DOC/'协调者裁定_2026-12-14.md').relative_to(ROOT))
+            decision=project_rel(DOC/'协调者裁定_2026-12-14.md')
```

**94**　原版 L92–93 → 运行版 L92–93

```diff
-            if record==str(REC.relative_to(ROOT)):record='o/交付验证/locations.json'
-            if record==str((DOC/'协调者裁定_2026-12-14.md').relative_to(ROOT)):record='@/audit/original/F3320.md'
+            if record==project_rel(REC):record='o/交付验证/locations.json'
+            if record==project_rel(DOC/'协调者裁定_2026-12-14.md'):record='@/audit/original/F3320.md'
```

**95**　原版 L128 → 运行版 L128

```diff
-        if version=='旧口径' and src==str(REC.relative_to(ROOT)):
+        if version=='旧口径' and src==project_rel(REC):
```

**96**　原版 L132 → 运行版 L132

```diff
-        if version=='旧口径' and src==str((DOC/'协调者裁定_2026-12-14.md').relative_to(ROOT)):
+        if version=='旧口径' and src==project_rel(DOC/'协调者裁定_2026-12-14.md'):
```

**97**　原版 L152 → 运行版 L152

```diff
-    with (ROOT/src).open('rb') as f:
+    with project_file(src).open('rb') as f:
```


### recompute/recompute.py

原始包内键为 `recompute/recompute.py`。

- 原版 SHA-256 为 `c4ed83bec78584c0d92b3c5eebb5eb122caa55b76b4282821d1cc83c067c6548`。
- 运行版 SHA-256 为 `9c249cd25ed29469179c72301ab310ef63143d5c472680894f0ec536cd4465fc`。

**98**　原版 L1 → 运行版 L1

```diff
-"""从 release/ 启动。all、report 均在新批次计算、回读并导出两套口径。"""
+"""从 code/ 启动。all、report 均在新批次计算、回读并导出两套口径。"""
```

**99**　原版 L8 → 运行版 L8

```diff
-from catalog import CODE, PACKAGE, RUNS, registry, sha256, put, regular, dump_table
+from catalog import CODE, REPO, MANIFEST, RUNS, registry, sha256, put, regular, dump_table
```

**100**　原版 L32 → 运行版 L32

```diff
-    ap.add_argument('--name',help='runs/ 下尚不存在的单个目录名。默认按运行时间生成。')
+    ap.add_argument('--name',help='03 数据根的acceptance/ 下尚不存在的单个目录名。默认按运行时间生成。')
```

**101**　原版 L36–37 → 运行版 L36–37

```diff
-    if Path.cwd().resolve()!=PACKAGE:
-        ap.error('请先进入包含 MANIFEST.tsv 的 release 根目录')
+    if Path.cwd().resolve()!=REPO:
+        ap.error('请先进入 code 根目录')
```

**102**　原版 L85 → 运行版 L85

```diff
-                if k.startswith('recompute/'):
+                if k.startswith('recompute/') or k in registry().adapted:
```

**103**　原版 L114 → 运行版 L114

```diff
-        assert evidence['distinct_frozen_inputs']>=len(registry().files)
+        assert evidence['distinct_frozen_inputs']==len(registry().registered)
```

**104**　原版 L117–118 → 运行版 L117–119

```diff
-    assert registry().digest==sha256(PACKAGE/'MANIFEST.tsv')
-    put(batch/'批次.json',dict(python=sys.version,command=opts.which,manifest=registry().digest,
+    registry().controls()
+    assert registry().digest==sha256(MANIFEST)
+    put(batch/'批次.json',dict(python=sys.version,command=opts.which,manifest=registry().digest,layout=registry().layout,
```


### recompute/checklist.py

原始包内键为 `recompute/checklist.py`。

- 原版 SHA-256 为 `923ab85af4ecaaa841b595eb15f2dd604211398491b8b79c4ca85ce1c6a030cf`。
- 运行版 SHA-256 为 `14cfd298d7f570acdf8e3901344c30ec59f09a1978653051d398be1db837bd14`。

**105**　原版 L1 → 运行版 L1

```diff
-"""从 release 根目录复查一个完整批次。重新遍读所有实物和归档成员，旧 F 与新 N 编号独立核对。"""
+"""从 code 根目录复查一个完整批次。重新遍读所有实物和归档成员，旧 F 与新 N 编号独立核对。"""
```

**106**　原版 L10 → 运行版 L10

```diff
-    ap.add_argument('name',help='runs 下已经完成 all 或 report 的批次名')
+    ap.add_argument('name',help='03 数据根的acceptance/ 下已经完成 all 或 report 的批次名')
```


### recompute/compare.py

原始包内键为 `recompute/compare.py`。

- 原版 SHA-256 为 `50dac085d2abdbc13cfac91b173ed44598975a2fe38d5cac4022cdb1d1cf389a`。
- 运行版 SHA-256 为 `8df2cbe41258d45eb7f168367d7c44a5aeb85a1c3bbd861395ca9558f0207d8f`。

**107**　原版 L8 → 运行版 L8

```diff
-from catalog import sha256,registry,PACKAGE,ts,put,dump_table,regular
+from catalog import sha256,registry,PACKAGE,REPO,area_name,area_path,valid,ts,put,dump_table,regular
```

**108**　原版 L39 → 运行版 L39

```diff
-        assert (PACKAGE/p).is_file()
+        assert (batch/valid(p[len(prefix):])).is_file()
```

**109**　原版 L67 → 运行版 L67

```diff
-                assert not path.startswith('runs/') and '.git' not in path.split('/') and '..' not in path.split('/')
+                assert not path.startswith('03/acceptance/') and '.git' not in path.split('/') and '..' not in path.split('/')
```

**110**　原版 L70–71 → 运行版 L70–71

```diff
-                    if path in registry().files or path in {'MANIFEST.tsv','MANIFEST.tsv.sha256'}:files.add(path)
-                    else:assert not (PACKAGE/path).is_file(),path
+                    if path in registry().registered:files.add(path)
+                    else:assert not area_path(path).is_file(),path
```

**111**　原版 L74 → 运行版 L74

```diff
-                assert value.startswith('runs/'+batch.name+'/') or value=='runs/'+batch.name
+                assert value.startswith(area_name(batch)+'/') or value==area_name(batch)
```

**112**　原版 L79 → 运行版 L79–80

```diff
-                assert not path.startswith(str(PACKAGE.parent)+'/')
+                assert not path.startswith((str(PACKAGE)+'/',str(REPO)+'/'))
+                assert not path.startswith(str(REPO.parent)+'/')
```

**113**　原版 L91 → 运行版 L92

```diff
-    assert set(registry().files)<=files and record['distinct_frozen_inputs']==len(files)
+    assert set(registry().registered)==files and record['distinct_frozen_inputs']==len(files)
```

**114**　原版 L223 → 运行版 L224

```diff
-            for item in ('manifest','entry','common','python','complete'):assert x[item]==y[item]
+            for item in ('manifest','layout','entry','common','python','complete'):assert x[item]==y[item]
```

**115**　原版 L236 → 运行版 L237

```diff
-            assert x.pop('writable')=='runs/'+a.name and y.pop('writable')=='runs/'+b.name and x==y
+            assert x.pop('writable')==area_name(a) and y.pop('writable')==area_name(b) and x==y
```

**116**　原版 L270 → 运行版 L271

```diff
-    result=dict(left=a.name,right=b.name,manifest=registry().digest,positions=versions,files=len(rows),
+    result=dict(left=a.name,right=b.name,manifest=registry().digest,layout=registry().layout,positions=versions,files=len(rows),
```
