"""Keep evidential conclusions separate from completion status and exploratory estimates."""
from . import worker as w
from .audit import require, TASKS
from .tables import testval

CLAIMS = [
    "历史主样本可复用", "跨任务仍可识别作者", "真实配对的标准化 NLL 最低",
    "真实任务普遍有自读优势", "等事实写法有自读优势", "隐藏关系改变自读效应",
    "更紧预算改变自读效应", "连续交接改变自读效应", "身份声明改变自读效应",
    "交接内容影响保留题表现", "人工标签与可读性已验证",
]
LIMITS = [
    "冻结版本和六个划分。设备检查另表列示。",
    "中间 12 个英文片段。内容与篇幅仍可留下线索。",
    "固定六模型的一一配对。单个读者未必最熟悉自己。",
    "按原三任务 Holm 判据。仅 LongMemEval-Oracle 通过 ±2 pp 等效检验。",
    "只测等事实受控表达，按读者预测拆步组合。",
    "隐式减显式。低正确率可能使交互难以测出。",
    "5 词减 50 词。篇幅、截短与信息损失会共同变化。",
    "连续第 5 轮减终态重写。同一作者可能复制前文。",
    "声称自己减声称他人。只能观察答案变化。",
    "仅限 106 道 MuSiQue 保留题。猜测、待办均改变内容。",
    "D1 暂缓。X1 复测未过，旧标签提示有变动。",
]


def judgments(score):
    main = score["arms"]["explicit"]["effect"]
    status = {"positive":"支持", "negative":"反向，存在损失", "equivalent":"±2 pp 内等效",
              "inconclusive":"不确定", "degenerate":"不确定，方差退化"}
    verdicts = [(status[main["decision"]], f"双侧 p={testval(main['p'])}，TOST p={testval(main['tost'])}")]
    for i in range(5, 9):
        x = score["secondary"][f"E{i}"]
        if x["p"] is None:
            result = "不确定，方差退化"
        elif x["holm"] >= .05:
            result = "未支持"
        else:
            result = "支持，正向" if x["estimate"] > 0 else "支持，负向"
        verdicts.append((result, f"自读效应差 {x['estimate']*100:+.2f} pp，Holm p={testval(x['holm'])}"))
    if not all(score["gates"].values()):
        verdicts = [("质量受限", label+"。"+value) for label, value in verdicts]
    return verdicts


def scorecard(v, folder, pilot, score):
    mid = v["E1"]["variants"]["middle12"]
    nll = v["E2"]["pooled"]["xsur_rank"]
    passes = sum(v["E3"][t]["v1_holm"] < .05 for t in TASKS)
    trials = v["E9"]["E18"]
    effects = [trials[k]["vs_stem"]["em"] for k in ("ctrl_conjecture", "ctrl_open")]
    decisions = [
        ("已核验" if v["audit"]["status"] == "verified" else "需排查",
         f'{v["audit"]["primary"]:,} 条作者读者主记录'),
        ("支持" if all(mid[t]["ci95"][0] > 1/6 for t in TASKS) else "不确定",
         "、".join(f"{mid[t]['estimate']:.2%}" for t in TASKS)),
        ("支持" if nll["first"] == nll["last"] == 1 else "不确定",
         f'最优名次 {nll["first"]}/{nll["total"]}，并列 {nll["tied"]} 种'),
        ("支持" if passes >= 2 else "未支持", f"单侧 Holm 通过 {passes}/3 项"),
    ]
    if folder.name == "test-d" and score and (folder/"evidence.json").is_file():
        proof = w.load(folder/"evidence.json")
        require(proof["verified"] and proof["cohort"] == folder.name
                and proof["sha256"]["score"] == w.file_hash(folder/"score.json")
                and score["cohort"] == folder.name, "Unverified formal judgment")
        decisions.extend(judgments(score))
    elif pilot and not pilot["proceed"]:
        decisions.extend([("暂缓", "试验批未达标，正式检验未执行")]*5)
    else:
        decisions.extend([("待核验", "只在独立正式批核验后判定")]*5)
    decisions.extend([
        ("支持" if all(x["ci95"][0]*x["ci95"][1] > 0 for x in effects) else "不确定",
         "猜测与待办相对底稿 "+"、".join(f"{x['estimate']*100:+.2f} pp" for x in effects)),
        ("暂缓", "人工数据未进入本轮推断"),
    ])
    rows = [["编号", "待检验说法", "判断", "证据或标准", "解释范围"]]
    for i, (label, detail) in enumerate(decisions):
        rows.append([f"E{i}", CLAIMS[i], label, detail, LIMITS[i]])
    return ("证据判断", rows, [9, 35, 21, 48, 54])
