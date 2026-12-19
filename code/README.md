# 论文实验代码与离线复算

从发布包根目录运行 `bash code/analysis/reproduce.sh` 可复算 A1–A3，详见[分析说明](analysis/README.md)。A4 见[人工核验结果](../results/human_check/summary.json)。

下文记录完整项目的内部核验流程。命令从 `code/` 目录运行，依赖完整的归档、清单和核验材料。发布包仅包含复算 A1–A3 所需的数据及部分历史结果。

**复算读取冻结材料。** 引言、书目、结果记录、定位快照和 R01–R48 的对应表取自数据根下的 `baseline/`。编辑 01、02、05 的工作副本不会改变复算依据。整个流程无需原项目 Git 历史、服务器、原用户的 ALFWorld 游戏目录或网络。

## 使用现有环境

本机验收使用 Linux、Python 3.12.3 虚拟环境及 R 4.5.3。以下命令均从 `code/` 目录运行。全量数据检查包含历史批次和说明，建议在新建批次前先做一次。

```bash
PY=/home/user/.venvs/machine-idiolects/bin/python
"$PY" -I -B check_data.py
"$PY" -m pytest -q
```

单独运行 `check_data.py` 只需 Python 3.11 以上标准库。默认拒绝清单外文件。新建过复算批次后，可用 `--允许新批次` 只豁免新增批次目录，并列出未覆盖的件数。清单内的原有文件和原有批次仍会逐件核验。可用 `--sha256` 指定另存的清单摘要。

全量测试需要并排的实验数据和本代码仓库的 Git 历史。原测试中有相对于旧项目根查找样本和启动脚本的用法。[根目录测试配置](conftest.py)在 pytest 临时目录中把 `scripts/` 指向本仓库，把 `results/` 指向数据根下的实验结果。MuSiQue 的 106 条保留样本从实际结果读取。开发集和测试集来自本地 V1 `server.zip`，按原包登记的字节数和 SHA-256 校验后仅在临时目录展开，供原有重叠检查使用。测试不在仓库内放数据，不修改冻结副本。若已单独设置 `IDIOLECTS_DATA`，请确保该输入目录也包含分割文件和分词文件。

## 在另一台机器准备环境

需要支持 Landlock ABI 3 或更高版本的 x86-64 或 AArch64 Linux、libseccomp.so.2、Git、Python 虚拟环境和等价的 R 环境。所附 R 显式锁针对 linux-64。本项目提供依赖说明和环境记录，安装包及系统库需自行准备。若已有匹配环境可直接用其 Python 和 Rscript。

以下是新环境的离线安装示例。只在新路径中安装，预先设置 `WHEELHOUSE` 为已备齐所需发行包的本地目录，并准备好 conda 软件包缓存。

```bash
python3.12 -m venv "$HOME/.venvs/acl02-repro"
PY="$HOME/.venvs/acl02-repro/bin/python"
"$PY" -m pip install --no-index --find-links "$WHEELHOUSE" -r idiolects/requirements.txt
conda create --offline --prefix "$HOME/.local/share/acl02-repro/r-env" --file environments/r-explicit.txt
export IDIOLECTS_RSCRIPT="$HOME/.local/share/acl02-repro/r-env/bin/Rscript"
export PATH="$(dirname "$IDIOLECTS_RSCRIPT"):$PATH"
```

[requirements.txt](idiolects/requirements.txt) 给出项目依赖范围。核对实际版本请用 [110 项 Python 对照](environments/python_env_versions.tsv)、[172 项 R 环境对照](environments/r_env_versions.tsv)和 [R 显式锁](environments/r-explicit.txt)。使用 R 包时采用 `--vanilla`。本机默认入口位于 `/home/user/.local/share/machine-idiolects/r-env/bin/Rscript`。可用环境变量 `IDIOLECTS_RSCRIPT` 统一指定，复算主入口也接受 `--rscript` 加绝对路径。

## 从记录复现论文数字

`all` 和 `report` 各自从头复算全部分组、复审来源、生成双口径报表。两批之间不传递计算结果。一次完整运行耗时较长，需给临时文件和解包预留磁盘空间。批次名只能用新的单个目录名。省略 `--name` 可按时间自动命名。

```bash
tag=$(date +%Y%m%d_%H%M%S)
"$PY" -I -B recompute/recompute.py all --jobs 3 --name "全量_$tag"
"$PY" -I -B recompute/recompute.py report --jobs 3 --name "报告_$tag"
"$PY" -I -B recompute/compare.py "全量_$tag" "报告_$tag" --output "比较_$tag"
"$PY" -I -B recompute/checklist.py "全量_$tag" R01 R06 --output "复查_$tag"
```

- **只核输入**可运行 `"$PY" -I -B recompute/recompute.py verify`。会重新读原包清单、原件、适配版和 ZIP 成员，核对别名、补件、原 F 号和单元索引。
- **核查两处示例**可运行 `"$PY" -I -B recompute/recompute.py history nine`。在本批查 `E2.json` 的 `pooled.self_nll_z.estimate` 及 `九项/` 的串行复核、重测原文逐对核验。分组会自动补足依赖。仅完整运行生成全套报表。
- **降低并发量**可设置 `--jobs 1`。该参数只控制同时运行的分组数。不要使用 `-O` 或关闭断言。
- **查结果**请从 `acceptance/<批次>/报表/现稿/数字对账.tsv` 的“现稿位置”定位，再用 `数字文件.tsv` 中的 N 编号查 `文件指纹.tsv`。旧口径在同级 `旧口径/`。旧表单列的 24 条旁证不计入 5,287 个主位置。
- **查访问范围**可看每批的 `隔离.json`、`访问结论.json` 和 `访问/`。复算只写自己的新批次，Python 审计记录访问，Landlock 与 seccomp 覆盖原生库及后代进程。比较与复查工具额外只读命令中明确指定的新结构完整批次。移前旧批次的入口与目录签名不同，不能作为新入口的完成回执。

原包逻辑名仍用于定位和签名。用 `baseline/实物路径.tsv` 查实际文件，分区前缀 `03/` 指数据根，`04/` 指本仓库。旧引用中的 `!` 后接 ZIP 成员，`::` 后接字段或行号。`runs/` 对应数据根下的 `acceptance/`。同一脚本有两个版本时，旧编号和旧行号按适配前原件定位，运行版按独立 SHA-256 校验。详见 [路径改动记录](CHANGES_path_adaptation.md)。

## 第四阶段复查

- R01 的五项新回执、原始回答、指令和模型锁在 [03 的重测批次](../data/重测_2026-12-15/README.md)。`nine` 按提示键逐对重建 1,000 对，再核对五份回执和门槛。
- 复拟合见[原环境与本机对照](../data/原环境复算_2026-12-15/根因说明.md)。`bindings` 分组将结果写入 `原环境逐项.tsv`。本机另对 E1 固定两个 BLAS 线程，对 E7 固定 C 排序。原件实际保存的精度和两端重新计算的值均保留。
- `boundaries` 复原 R22、R39 的分位插值和正确数差。精确分数半入只用于两个已裁定的现稿位置。详见[重测及复算改动](CHANGES_retest.md)。

## 目录与路径设置

| 位置 | 用途 |
| --- | --- |
| [idiolects/idiolects](idiolects/idiolects/) 和 [configs](idiolects/configs/) | 任务、提示、模型与实验配置。原包的模块搜索根是本仓库内的 `idiolects/`。 |
| [dialects_v2](idiolects/dialects_v2/)、[analysis](idiolects/analysis/)、[scripts](idiolects/scripts/)、[manuscript](idiolects/manuscript/) | 后续实验、统计分析、历史执行脚本和论文分析。 |
| [tests](idiolects/tests/)、[docs](docs/) | 原测试和研究协议。归档测试直接读取本仓库 HEAD 并运行 git archive，需要带 .git 的工作树。 |
| [recompute](recompute/) | 当前离线入口、分组、审查、报表和验收工具。 |
| [retest](retest/)、[核验测试](tests/test_phase4.py) | 服务器重测启动器，以及离线的请求键、阈值、归档精度和有理数核验测试。 |
| [定稿准备](final_prep_2026-12-14/)、[audit](audit/)、[vendor](vendor/) | 原交付及审查脚本、盘点工具和锁定历史版本的功效脚本。为旧行号和版本核验保留。 |

如数据根另存，运行前设置 `export IDIOLECTS_DATA_ROOT=/绝对路径/data`，保持内部层级完整。数据根与代码根必须互相独立，不能通过符号链接拼接。普通实验模块另支持 `IDIOLECTS_DATA`、`IDIOLECTS_RESULTS` 和 `IDIOLECTS_ARCHIVES`，分别定位输入、结果和归档。独立复算入口只接受完整数据根，并按登记表派生子路径。

## 使用边界

复算基于已有回答、矩阵、回执、游戏和分词文件，不启动模型推理。现稿采用五个辅助模型的新批回答和回执，历史报告保留早期回执和缺文状态。旧稿 F3450 全文与 M3 权重未收齐。新实验应另设输出路径，避免向冻结材料写入。旧脚本及其说明中仍有部署、同步、机器路径和历史批次命令，核验时只使用上面的离线入口。对外发布前请单独复查许可、署名和部署信息。
