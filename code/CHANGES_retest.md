# 第四阶段的原文保全与复算变更

本轮以提交 `91bbd0b1d01acce2a6694316b187b67a1b6c1dae` 为起点。实验源程序的变更限于输出和锁文件的存放与打开方式。复算侧新增核验、运行环境控制和显示规则。没有更换模型、修订、提示、题序、种子、采样、阈值、打分或拟合公式。

## 原始回答与部署记录

| 文件 | 改动范围 |
|---|---|
| [tier2_common.py](idiolects/scripts/tier2_common.py)、[run_e15_prep.py](idiolects/scripts/run_e15_prep.py) | 原来的两轮缓存目录可用 `IDIOLECTS_DET_ARCHIVE` 指向一个已建的持久目录。提供时在其中新建带随机后缀的独立子目录，并让 Python 3.12 的 TemporaryDirectory 保留该目录。未设置时沿用原行为。 |
| [launch_server.py](idiolects/scripts/launch_server.py) | 可用 `--record-dir` 将服务描述与日志写到新目录。仍在项目 operations 下对真实设备 UUID 取互斥锁，打开锁文件时保留原内容。指定新记录目录时要求旧设备锁已存在。 |
| [retest/one.py](retest/one.py) | 按旧作业记录调用原部署和推理程序。单模型有独立的目录锁。确认旧部署、运行时、实际命令参数、软件版本、权重锁和可用设备，服务就绪才调用原程序。已进入正式推理的任务拒绝第二次执行。 |

服务器在 `~/project/rerun_2026-12-15/` 建立新批次。旧作业、部署、模型锁和回执仍在原位。每次尝试单独留存参数、时间、节点和日志。运行时、服务端口及有效显存比例沿用原作业，使用同型号同显存的空闲设备。原程序在不同缓存中依次生成两轮，比较逻辑仍是对同一提示的两个最终文本逐字比较。正式完成后另存一份带 `_rerun` 后缀的同字节回执。门槛未过时保留原回执和原退出状态。服务清理限定于本次部署、同机同进程组且命令行可逐参数核实的进程。

本机只需已拉回的[重测档案](../data/重测_2026-12-15/README.md)。[retest_pairs.py](recompute/retest_pairs.py)按修订、执行标识和原提示还原请求键，核对每轮的 200 条原始响应、时间、响应标识和原程序剥离思考部分后存下的文本，写出 `九项/重测逐对.tsv` 与 `九项/重测证据.json`。另将每次调度的控制台记录与部署状态逐一配对，核对服务访问日志中的对话请求。设备复查未取得空闲卡时没有部署记录，部署失败时没有生成请求。旧批汇总的证据边界仍由 [nine.py](recompute/nine.py) 单独记录。离线入口不调模型，也不访问服务器。

## 22 处原环境复拟合

服务器在 `~/project/refit_2026-12-15/` 用原项目 Python 与 R 执行上传的同一分组程序和 03 中的冻结输入。逐项核对 [235 件执行输入](../data/原环境复算_2026-12-15/INPUT_C.sha256)。首次以 C.UTF-8 排序的计算另存，恢复原作业通道的 C 排序后统一用第二批及独立原生输出检验。原生 refit.json 和 E9 敏感性表与归档文件字节相同。[根因说明](../data/原环境复算_2026-12-15/根因说明.md)给出 CPU 分派、线程数、排序、受控干预和未舍入 p 值。

[phase4.py](recompute/phase4.py) 与 [bindings.py](recompute/bindings.py) 在每个新批次内重新做以下工作。

1. 将服务器启动清单、接收记录、脚本和数据摘要与独立登记的实物交叉核对。查 R04 的命中数和 R05 的原始混淆矩阵，并核验 R 模型输入、原生输出和重建值。
2. 保留历史口径的单线程计算。在本机单独对完整 E1 设 `OMP_NUM_THREADS=1`，`OPENBLAS_NUM_THREADS=2`，以锁定的 threadpoolctl 3.8.0 同时限制已载入的 BLAS 池。受限子进程不能打开 `/proc/self/maps`，因此只在单 Python 线程时调用该版本提供的 Unix 方法 `_find_libraries_with_dl_iterate_phdr` 一次，核实 NumPy 和 SciPy 两个池。保存启用前、拟合时和恢复后的线程数，确认两池均由 1 调到 2，再恢复为 1。未放宽隔离权限。E7 另起原 Rscript 子进程，解除 LC_ALL 的覆盖并设 `LC_COLLATE=C`。各项均重新拟合。
3. 以原件实际保留的精度为准。L538 的 R 导出表有 15 位有效数字，T13 只保留三位小数。其他项按原始数值直接比对。原环境也不相等时判为不一致。原环境相等、本机不相等时写“一致（原环境精确复现）”。两端复核都相等时写“一致”。核验前后的数值、保存精度、取数键和机器条件保存在 `原环境核验.json`、`原环境逐项.tsv` 和 `本机环境复核.json`。

## 两个中点与历史口径

[boundaries.py](recompute/boundaries.py) 按原抽样重建相邻的整数和正确数差。[phase4.py](recompute/phase4.py)、[makebook.py](recompute/makebook.py) 和[审查入口](recompute/review/direct_check.py) 仅在指定的两个现稿位置用有理数还原后按十进制半入。L1019·5 为 −109/40 pp，显示 −2.73。L1642·10 为 150/960，换算成 +15.625 pp，显示 +15.63。表注保留早期的直舍读数，旧口径不追改。另有[全稿中点核查表](../results/舍入中点核查.tsv)。

[清单解析](recompute/catalog.py) 区分原包旧件、现行版、补件和执行脚本。原包 MANIFEST 与旧 F 指纹不变。受控补件只接受两个具名数据目录和新增的核验代码。当前文本和绑定的版本定位在 [03 的实物路径表](../data/baseline/实物路径.tsv)。表中原版指向适配前材料，运行版登记当前使用的脚本或冻结材料。复算入口分别核验两份指纹，分组与原件的访问仍受 Landlock 和 seccomp 限制。

只验重测可运行 `python -I -B recompute/recompute.py nine`。只验两个中点可运行 `python -I -B recompute/recompute.py boundaries`。单独复核各项拟合可运行 `python -I -B recompute/recompute.py bindings`，自动执行前置分组。独立整批与比较命令见 [README](README.md)。
