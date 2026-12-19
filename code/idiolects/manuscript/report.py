"""Write the Chinese reading guide from the exact full-precision package values."""
from .analyze import TASKS, TARGETS

LABELS = {"alfworld": "ALFWorld", "musique": "MuSiQue", "longmemeval": "LongMemEval-Oracle",
          "musique_disjoint": "MuSiQue 去关联", "explicit": "受控菜单",
          **{f"b{n}": f"自由 {n} 词" for n in (50, 30, 20, 10, 5)}}


def pct(y):
    return f"{100*y:.2f}%"


def pp(y):
    return f"{100*y:+.2f}".replace("-", "−")


def span(row):
    return "[" + ", ".join(pp(x) for x in row) + "]"


def effect(row):
    return pp(row["estimate"]) + " " + span(row["ci95"])


def table(target, columns, rows):
    def add(row):
        assert len(row) == len(columns)
        target.append("| " + " | ".join(str(v).replace("|", "∣") for v in row) + " |")
    target.append("")
    add(columns)
    add(["---"] * len(columns))
    for row in rows:
        add(row)
    target.append("")


def write_report(path, results, mixed, checks, replay):
    graph, old, extra = results["graph"], results["legacy"], results["posthoc"]
    main, pick, pairs = graph["primary"], extra["policy"], extra["swaps"]
    free = pick["b50"]
    text = ["# 笔记交接研究 · 结果与取舍", "",
            "[评审稿](Machine_Idiolects.pdf) · [LaTeX 源码](Machine_Idiolects_source.zip) · "
            "[复算包](Supplement.zip) · [完整数字](analysis.json) · [两轮判断](SCORECARD.md) · "
            "[审阅工作簿](Experiment_Tracker_review.xlsx) · [数据核对](verification.json) · "
            "[文稿核对](paper_check.json)", "",
            "研究范围为固定六个模型和本项目指定的任务、提示及解码。下文的正确率用 %，差值用百分点。"
            "区间均为 95%，另注者除外。", "",
            "## 论文主线", "",
            f"1. **笔记有可识别的作者线索。** 合并 {old['pooled']['n']} 个实例，按读者标准化负对数似然后，"
            "真实六对六配对在全部 720 种一一配对中排第一。以实际任务成功率排名则并列第 "
            f"{old['pooled']['success_rank'][0]}–{old['pooled']['success_rank'][1]}。"
            "这两个排名都只描述固定面板。", "",
            f"2. **受控写法的平均自读差在预设等效范围内。** 固定事实、顺序和词数后，"
            f"240 张新图的主检验为 {effect(main)}，双侧 p={main['p']:.5f}。90% 区间 "
            f"{span(main['ci90'])}，±2 的 TOST p={main['tost']:.6f}。仍容许小幅收益。", "",
            f"3. **选择作者和测量自读差要分开。** 自由 50 词档的调整自读差为 "
            f"{effect(graph['arms']['b50']['effect'])}。回顾性地按试验图选出 {free['writer']} 给所有读者写笔记，"
            f"正式图平均正确率为 {pct(free['scores']['common'])}，各读各的为 {pct(free['scores']['self'])}。"
            "自由写作同时改变内容、格式和顺序。三项真实任务重抽开发样本再选作者时，"
            "相对自读的收益范围均跨零。", "",
            "文中 M1 至 M6 依次为 Qwen3-8B、Qwen3-14B、Ministral-8B-Instruct-2410、"
            "Mistral-Nemo-Instruct-2407、Llama-3.1-8B-Instruct 和 Gemma-3-12B-IT。"
            "想核对单个读者的表现，可直接看论文末页的六张矩阵。行是作者，列是读者。", "",
            "## 原始判据与独立复算", "",
            "第一轮用逐实例随机截距的逻辑混合模型检验正向自读优势，三项按 Holm 校正，"
            "原规则要求至少两项通过。另列概率尺度的调整差和按整局、末跳、问题重抽的区间。"
            "等效 p 沿用原逐实例定义，适用 ±2 个百分点。"]
    table(text, ["任务", "实例 / 簇", "调整差与聚类区间", "正向比值比", "单侧 p", "Holm p", "等效 p"],
          [(LABELS[t], f"{old[t]['n']} / {old[t]['clusters']}", effect(old[t]["clustered"]["success"]),
            f"{mixed[t]['odds_ratio']:.2f}", f"{mixed[t]['p']:.3f}", f"{mixed[t]['holm']:.3f}",
            f"{old[t]['effect']['tost']:.4f}") for t in TASKS])
    text += ["第二轮每张图先平均四个起点，主检验以图为单位。四项次要交互单独校正。"
             "下表前一列描述所有读者的平均表现变化，第二列才是自读差变化。"]
    names = ("隐藏中间边减完整", "5 词减 50 词", "第 5 轮减终局重写", "声称自己写减他人写")
    table(text, ["对比", "平均表现变化", "自读差变化", "双侧 p", "Holm p"],
          [(f"{k} {name}", effect(x["accuracy"]), effect(x), f"{x['p']:.5f}", f"{x['holm']:.5f}")
           for k, name in zip(("E5", "E6", "E7", "E8"), names) for x in [graph["secondary"][k]]])
    order = results["order"]["differences"]["adjacent_shuffled"]
    native = results["notation"]["scenarios"]["native"]["delta"]
    text += [f"另将 24 张旧图中能提取的 130 份记法用于 160 张新图。保留提取到的分组方式时，"
             f"固定记法频率的自读差为 {effect(native)}。同时重抽校准和评价图后区间为 "
             f"{span(results['notation']['both_samples']['native'])}，不足以确认稳定的自读损失。", "",
             f"同一组边按路径相邻排列，相比层内随机顺序提高 {effect(order)}。"
             "这是另 160 张图的直接三跳结果，与正式的外部拆步计分条件不同。", "",
             "## 事后分析一 · 开发样本选作者", "",
             "本节及后两节都在看过汇总结果后设计。历史任务用 E19_dev 的 default 中档矩阵选人，"
             "再在 E4 矩阵评价。开发数据采集晚于评价数据。两组的模型修订、提示、预算和划分锁均已核对。"
             "M4 开发组同时处理的序列上限为 4，测试组未显式配置。M5 为 1 与 2，M6 为 2 与 4。"
             "图任务用 24 张试验图选人，另在 240 张正式图评价。受控组只选择菜单供体。"
             "六列等权，统一作者按行均值选，定制逐列选，完全相同取较小编号。"]
    keys = [*TASKS, "musique_disjoint", *TARGETS]
    table(text, ["条件", "开发 / 评价", "统一作者", "自读", "均匀分配", "统一", "定制", "定制选择（M1 至 M6）"],
          [(LABELS[t], f"{p['n_dev']} / {p['n_test']}", p["writer"],
            *[pct(p["scores"][k]) for k in ("self", "uniform", "common", "individual")],
            " ".join(p["per_reader"])) for t in keys for p in [pick[t]]])
    text += ["**区间的含义**　固定策略只重抽评价样本。“重选”同时重抽开发与评价样本，每次重新选人。"
             "重复 2,000 次，种子 13。两者都取百分位。重选范围只表征选择波动，没有选择后覆盖保证。"
             "“复选率”是原公共作者在重抽中再次入选的比例。其余五位读者的增益恰为总增益的 6/5。"]
    table(text, ["条件", "统一减自读（固定）", "重选范围", "复选率", "定制减统一（固定）", "重选范围"],
          [(LABELS[t], effect(g["common_self"]), span(g["common_self"]["reselected"]),
            pct(p["selection_frequency"][int(p["writer"][1:])-1]), effect(g["individual_common"]),
            span(g["individual_common"]["reselected"]))
           for t in keys for p in [pick[t]] for g in [p["gaps"]]])
    text += ["每次重抽保留整张作者 × 读者矩阵。图按题材分层。MuSiQue 重选把两组共享的末跳一起抽。"
             "另外列出定制选择并列时，所有并列组合在评价集上的最低和最高均值。这是见到并列后补的描述，不据此重选。"]
    table(text, ["条件", "读者及并列作者", "并列组合对应的评价均值范围"],
          [(LABELS[t], "，".join(f"M{i} 读 {','.join(names)}" for i, names in enumerate(p["reader_ties"], 1)
                               if len(names) > 1), " 至 ".join(map(pct, p["individual_tie_range"])))
           for t in keys if t != "musique_disjoint" for p in [pick[t]] if any(len(x)>1 for x in p["reader_ties"])])
    overlap = extra["overlap"]
    text += [f"**MuSiQue**　两组完整问题编号无交集。400 道评价题中，{overlap['last']} 道与开发题共享末跳，"
             f"{overlap['any']} 道直接共享任意一步，{overlap['connected']} 道直接或间接相连。"
             f"排除这些连通分量后剩 {overlap['remaining']} 题、{overlap['test_clusters']} 簇。"
             f"按连通分量重抽，自读调整差为 {effect(pick['musique_disjoint']['self_effect'])}。"
             "这项诊断只检查已记录的子题编号，不能排除题材或段落相关。", "",
             "## 事后分析二 · 对调两份笔记", "",
             "取不同家族的 i、j，分别比较读者 i、j 读自己相对读对方的变化。两者均值是这对模型的互换差。"
             "按回归导出的权重加总，在本面板上逐个实例还原原调整差。"
             "下表为各对在评价集上的均值方向。模型和实例复用，13 对不能当作独立样本。"]
    table(text, ["条件", "调整差", "两人均自读较好", "两人均异读较好", "同一作者对两人都较好", "至少一人持平"],
          [(LABELS[t], pp(x["estimate"]), x["both_self"], x["both_other"], x["same_winner"], x["ties"])
           for t in keys if t in pairs for x in [pairs[t]]])
    text += ["**自由 50 词逐对分解**　列顺序与模型编号顺序一致。每列带未作多重比较校正的分层整图重抽区间。"]
    table(text, ["模型对", "权重", "第一位自读差", "第二位自读差", "互换差"],
          [(k, pct(v["weight"]), effect(v["first"]), effect(v["second"]), effect(v["swap"]))
           for k, v in pairs["b50"]["pairs"].items()])
    text += ["**两份笔记的关系都能严格核实**　原先要求一张图全部六份笔记通过解析，只有 4 张。"
             "这里改为每对独立核实，仍要求两位作者都列全正确的 12 条边。"
             "沿用原权重，在合格的图与配对上统一归一化，以相同图和相同模型对的菜单受控版作对照。"
             "表中“占比”是原总回归权重的保留份额。“包裹”是入选后的包裹题材权重。"]
    table(text, ["样本", "图", "图×对", "对数", "占比", "包裹", "自由", "受控", "差值与区间"],
          [(name, x["worlds"], x["observations"], x["distinct_pairs"], pct(x["coverage"]),
            pct(x["shipping_mass"]), pp(x["free"]["estimate"]), pp(x["controlled"]["estimate"]), effect(x["gap"]))
           for name, code in zip(("全部", "均可核实", "均为整链", "均为逐边", "布局不同"),
                                 ("all", "exact", "chains", "edges", "mixed")) for x in [extra["exact"][code]]])
    text += ["每对可核实的图数悬殊，题材组成也改变。不能将分组差解释为布局的因果作用。"
             "解析未通过也不等于事实错误。", "", "## 事后分析三 · 解开隐藏边的影响", "",
             "每个起点恰好被隐藏一次，另三次仍保留完整路径。对照为同图、同作者、同读者和相同起点的完整版本。"
             "末跳一列使用真实中间节点核对该段能力，终点一列用读者自己预测的中间节点。"
             "完整路径在缺边笔记中共 103,680 个，未增加主检验的样本量。"]
    table(text, ["读数", "原完整笔记", "被隐藏路径", "同笔记中仍完整的路径", "仍完整减原版"],
          [(name, *[pct(row[k]["estimate"]) for k in ("explicit", "hidden", "visible")], effect(row["visible_change"]))
           for name, key in zip(("前两跳", "末跳", "终点"), ("two_hop", "last_hop", "endpoint"))
           for row in [extra["missing"][key]]])
    text += ["受影响的主要是缺边所处路径。其它路径表现提高也可能与材料变短有关，无法判断读者采用了何种推理。", "",
             "## 核对范围", "",
             f"程序核对 {checks['compared']:,} 项，最大绝对数值误差为 {checks['max_absolute_error']:.2g}。"
             "其中第一轮混合模型按原表显示精度比对。复算包可由原始选项重新构建 "
             f"{replay['test']['answers']:,} 个正式回答格、{replay['notation_answers']:,} 个记法移植回答和"
             f" {replay['order_answers']:,} 个顺序实验回答。"
             "真实任务仅含数值和汇总混淆矩阵，不含题目与对话，不能由此重训作者分类器。"
             "这是内部审阅材料，未对外提交或发布。", ""]
    path.write_text("\n".join(text), encoding="utf8")
