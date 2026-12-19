"""Render the new tracker from observed results. No edits to any V1 file."""
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from .audit import TASKS, NAME
from .design import MODELS, COND
from .worker import OUT, load
from .phase_b import PILOT as PILOT_B, TEST as TEST_B
from .phase_c import PILOT, TEST
from .phase_d import PILOT as PILOT_D, TEST as TEST_D
from . import tables, verdicts

NAMES = dict(zip(TASKS, ["ALFWorld","MuSiQue","LongMemEval-Oracle"]), pooled="合并")
LABELS = dict(none="无笔记",table="标准表格",explicit="等事实写法",implicit="隐去一条可推导关系",
              own_label="声称自己写",other_label="声称他人写",turn3="连续第 3 轮",turn5="连续第 5 轮",
              fresh5="终态一次重写",**{f"b{b}":f"{b} 词预算" for b in [50,30,20,10,5]})
GATES = dict(no_note="无笔记 ≤40%", table_range="标准表格 40%–95%", explicit_range="等事实组 40%–95%",
             diversity="至少四种写法的世界占比 ≥70%", identified="按世界留出识别 ≥30%",
             parsed="每位读者等事实组解析率 ≥98%",power="功效 ≥90% 且 n≤800")
TITLE = ["输入与版本核验","作者识别","语言熟悉度","原任务效用复核","等事实风格移植","隐含信息恢复",
         "极限压缩","多轮记忆交接","身份暗示","真实任务干预复核","局限与旧表审计"]
STATES = dict(not_submitted="尚未提交",waiting="等待可用设备", queued="已排队", running="运行中",
              gate_failed="未通过", needs_review="需排查")


def pct(x):
    return f"{x:.1%}"


def ci(a, mult=100, precision=2):
    def f(v):
        return format(v*mult, f"+.{precision}f")
    if a.get("ci95") is None:
        return f(a["estimate"]) + " [退化]"
    return f(a["estimate"])+" ["+", ".join(map(f,a["ci95"]))+"]"


def leaderboard(r):
    return str(r["first"]) if r["first"]==r["last"] else f'{r["first"]}–{r["last"]}'


def quality_rows(score):
    """Display the observed panel quality even when power is not retested."""
    check=score["writer_check"]
    values=dict(no_note=score["controls"]["none"],table_range=score["controls"]["table"],
                explicit_range=score["arms"]["explicit"]["acc"],diversity=check["four_fraction"],
                identified=check["accuracy"],parsed=min(x["explicit"] for x in score["parse"].values()))
    values={k:f"{v:.2%}" for k,v in values.items()}
    power=score.get("power")
    if power is not None:
        last=power["trials"][-1] if power.get("trials") else None
        values["power"]=(f"n={last['n']}，功效 {last['power']:.2%}" if last else
                         f"所需 n={power['n']}" if power.get("n") else "无法估计")
    return [[GATES[k],values[k],"通过" if passed else "未通过"] for k,passed in score["gates"].items()]


def counting_rows(score):
    """Logical lookups, distinct prompts and composed paths have different denominators."""
    rows=[["读者","场景数","回答格","不同输入","复用回答","计分路径","E4 受控路径"]]
    n=score["n"]
    for mid in MODELS:
        counts=score["requests"][mid]
        rows.append([mid,n,counts["total"],counts["unique"],counts["total"]-counts["unique"],
                     score["endpoint_count"]//len(MODELS),n*len(MODELS)*4])
    rows.append(["六位合计",n,*[sum(r[j] for r in rows[1:]) for j in range(2,7)]])
    if rows[-1][2]!=score["read_count"] or rows[-1][5]!=score["endpoint_count"]:
        raise ValueError("Unexpected denominators")
    return rows


def pilot_state(folder):
    meta = load(folder/"protocol.json") if (folder/"protocol.json").exists() else None
    if not meta:
        return [], None, "未启动"
    n=meta["design"]["n"]
    q=load(folder/"queue_status.json") if (folder/"queue_status.json").exists() else {}
    if (folder/"deployments.json").exists():
        meta_status=load(folder/"deployments.json")
        if meta_status.get("checked_at",0)>q.get("checked_at",0):
            q=meta_status
    pending={name.rsplit("_",1)[-1]:state for name,state in q.get("pending",[])}
    details=[]
    for stage in ("write","read"):
        for m in MODELS:
            prefix=folder/(stage+"_"+m)
            done=Path(str(prefix)+".done.json")
            progress=Path(str(prefix)+".progress.json")
            cap=n if stage=="write" else n*meta.get("lookups_per_reader_world",len(COND)*6+2)
            count=load(progress)["n"] if progress.exists() else 0
            state=pending.get(m, "待验证") if q.get("stage")==stage else "待上游"
            if done.exists():
                state="分片完成"
                count=load(done)["n"]
            attempt=q.get("attempts",{}).get(stage+"_"+m,{})
            agreement=attempt.get("agreement")
            native=pct(agreement) if isinstance(agreement,(float,int)) else "—"
            check=folder/("check_"+stage+"_"+m+".json")
            if not check.exists() and stage=="write":
                check=folder/("check_"+m+".json")
            det=f"{load(check)['matches']}/50" if check.exists() else ("—" if stage=="read" and folder.name not in (PILOT,TEST,PILOT_D,TEST_D) else "待测")
            details.append([m, "生成场景" if stage=="write" else "问答记录", STATES.get(state,state),
                            count, cap, attempt.get("attempt") or "—",native,det])
    score=load(folder/"score.json") if (folder/"score.json").exists() else None
    phase=("已评分" if score else "需排查" if any(s in ("gate_failed","needs_review") for s in pending.values())
           else "校验中" if (folder/"verified.json").exists() else "阅读中" if q.get("stage")=="read" else "生成中")
    return details,score,phase


def content():
    v={k:load(OUT/(k+".json")) for k in ["audit","E1","E2","E3","E9","E10"]}
    use_c=(OUT/PILOT/"protocol.json").exists()
    use_d=(OUT/PILOT_D/"protocol.json").exists()
    current=next((k for k in (TEST_D,PILOT_D,TEST,PILOT,TEST_B,PILOT_B) if (OUT/k/"protocol.json").exists()),PILOT_B)
    pilot_name=PILOT_D if use_d else PILOT if use_c else PILOT_B
    tasks,score,state=pilot_state(OUT/current)
    pilot=load(OUT/pilot_name/"score.json") if (OUT/pilot_name/"score.json").exists() else None
    version="D" if use_d else "C" if use_c else "B"
    scope=version+(" 正式批" if current in (TEST_D,TEST,TEST_B) else " 试验批")
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    evidence=["六份冻结划分与 36,000 对记录一致。新模型复测见分片页。",
              "同一批 5,820 篇短文，按任务留出。另有 12 个实例不够 12 个英文片段。",
              "读者内标准化 NLL 的最优配对为真实身份。原尺度与标准化分开报告。",
              "原主检验 0/3。±2 pp 等效仅 LongMemEval-Oracle 通过。",
              "控制作者、读者、家族后的自读效应。只检验受限表达偏好。",
              "隐式版自读效应减显式版。双射约束可唯一补全。",
              "5 词减 50 词。必须同时报告截断率和节点保留率。",
              "连续第 5 轮减终态重写。另查表达稳定性。",
              "声称自己写减声称他人写，均与无标签组共用相同笔记。",
              "106 题保留集与 E4 零重叠，E19 三个协议的锁值一致。",
              "人类工作按 D1 暂缓。X1、标签稳定性、T27 子集均已标注。"]
    if score:
        evidence[4]="自读效应及 95% CI 为 "+ci(score["arms"]["explicit"]["effect"])+" pp"
        for i in range(5,9):
            e=score["secondary"][f"E{i}"]
            evidence[i]=evidence[i].split("。")[0]+"，"+ci(e)+f" pp，Holm p={e['holm']:.3g}"
    front = [["编号","实验","证据类型","状态","关键数字或判定标准","文件"]]
    for i,name in enumerate(TITLE):
        fresh = 4<=i<=8
        source = "audit.json" if i==0 else current+"/score.json" if fresh and score else current+"/" if fresh else f"E{i}.json"
        front.append([f"E{i}",name,scope if fresh else "归档复核" if i in (0,10) else "历史探索",
                      state if fresh else "已核验" if i==0 else "审计完成" if i==10 else "已复算",evidence[i],source])
    sheets=[("总览",front,[9,22,15,14,67,24])]
    if use_d:
        sheets.append(verdicts.scorecard(v,OUT/current,pilot,score))
        sheets.append(tables.roster(load(OUT/current/"protocol.json")))
    if tasks:
        sheets.append(("GPU 进度",[["模型","计数单位","状态","已保存","应保存","部署次数","平台一致率","首份短答复测"]]+tasks,
                       [11,17,21,12,12,14,17,15]))
    if (OUT/current/"deployments.json").exists():
        app=load(OUT/current/"deployments.json")
        data=[["阶段及模型","尝试","GPU","版本前缀","并发","精度","平台一致率","缓存回放","执行标识"]]
        for k,item in app["attempts"].items():
            for details in item["attempts"]:
                test=details.get("platform",{})
                data.append([k,details["number"],details.get("hardware","启动中断或加载中"),
                             details.get("revision","—")[:12],details.get("max_num_seqs","—"),
                             details.get("dtype","—"),pct(test["determinism"]) if test.get("determinism")!=None else "—",
                             test.get("cache_replayed","—"),test.get("execution_id","—")])
        if len(data)>1:
            sheets.append(("部署记录",data,[16,10,26,18,10,13,17,13,47]))
    if use_c and (OUT/PILOT_B/"score.json").exists():
        failed=load(OUT/PILOT_B/"score.json")
        diag=[["B 批读者","等事实解析失败数","等事实分母","标准表格解析失败数","标准表格分母","无笔记解析率"]]
        for m in MODELS:
            rates=failed["parse"][m]
            diag.append([m,round(144*(1-rates["explicit"])),144,round(24*(1-rates["table"])),24,pct(rates["none"])])
        sheets.append(("B 批失败诊断",diag,[15,23,15,24,18,18]))
    initial=OUT/"pilot/attempts/check_M3_initial.json"
    if initial.exists():
        log=[["A 试验批","阶段","首次情况","处置和读取规则"],
             ["M3","写作前复测",str(load(initial)["matches"])+"/50，两对答案的格式有差异",
              "保留初测。改用单序列与新缓存，复测仍需达到 49/50。"],
             ["M6","加载模型","共享显存不足或设备被占用","调度器换设备重试。"],
             ["M2","加载模型","设备锁被占用","保留原参数，调度器已重新分配。"]]
        if (OUT/"pilot/blocked.json").exists():
            log.append(["M5","材料检查","24/24 题重述后仍无法判读","A 批停止。B 批另取新样本，改用四道独立单选。"])
        sheets.append(("运行记录",log,[12,17,38,57]))
    ballots=[["模型","已保存单选","应保存","并列比例","A","B","C","D","E","F"]]
    for m in MODELS:
        path=OUT/current/("choices_"+m+".json")
        if path.exists() and (not use_d or score):
            choices=load(path)["rows"]
            all_votes=[x for c in choices for x in c["raw"]]
            frac=sum(sum(c["tie"]) for c in choices)/(4*len(choices))
            ballots.append([m,len(all_votes),24*len(choices),pct(frac),*[all_votes.count(x) for x in "ABCDEF"]])
    if len(ballots)>1:
        sheets.append(("单选核验",ballots,[12,17,13,15,10,10,10,10,10,10]))
    acc=[["外部测试任务","取材方式","测试篇数","识别率","聚类 95% CI","Macro-F1","训练篇数"]]
    for t in TASKS:
        for variant,label in (("full","原文"),("format","长度与格式特征"),("first12","前 12 个英文片段"),("middle12","中间 12 个英文片段")):
            a=v["E1"]["variants"][variant][t]
            acc.append([NAMES[t],label,a["n"],pct(a["estimate"])," – ".join(pct(x) for x in a["ci95"]),round(a["macro_f1"],3),a["train_n"]])
    sheets.append(("跨任务识别",acc,[24,24,13,13,24,14,14]))
    fam=[["任务","实例","标准化熟悉度名次","原尺度名次","成功率名次","Δ NLL（z）及聚类 95% CI","自身文本各列名次"]]
    utility=[["任务","实例","簇数","Δ_self 及聚类 95% CI（pp）","原 Holm p","原 TOST p","探针 Δ（pp）","紧预算 Δ（pp）","宽预算 Δ（pp）"]]
    for t in NAMES:
        a=v["E2"][t]
        fam.append([NAMES[t],a["n"],leaderboard(a["xsur_rank"]),leaderboard(a["raw_rank"]),
                    leaderboard(a["success_rank"]),ci(a["self_nll_z"],1,3),str(a["own_rank"])])
        b=v["E3"][t]
        utility.append([NAMES[t],b["primary"]["n"],b["primary"]["clusters"],ci(b["primary"]),
                        round(b["v1_holm"],4) if t!="pooled" else "—",
                        round(b["per_instance"]["tost"],4) if t!="pooled" else "—",
                        ci(b["probe"]) if "probe" in b else "—",ci(b["tight"]),ci(b["loose"])])
    sheets.extend([("720 种配对",fam,[23,10,21,15,14,34,24]),("原任务复核",utility,[23,9,9,31,13,13,26,26,26])])
    if (OUT/"transfer.json").exists():
        tr=load(OUT/"transfer.json")
        data=[["留出任务","熟悉度预测熟悉度（z）","熟悉度预测成功率（pp）","成功率预测成功率（pp）"]]
        for task,k in tr["transfer"].items():
            data.append([NAMES.get(task,"任务等权"),ci(k["familiarity_to_familiarity_z"],1,3),
                         ci(k["familiarity_to_success_pp"],1),ci(k["success_to_success_pp"],1)])
        sheets.append(("跨家族迁移",data,[24,32,32,32]))
    table=[["数据","对比","题数","平均差与聚类 95% CI（pp）","说明"]]
    for k,label in [("ctrl_conjecture","猜测减事实底稿"),("ctrl_open","待解决事项减事实底稿")]:
        a=v["E9"]["E18"][k]["vs_stem"]
        table.append(["V1-E18",label,106,ci(a["em"]),"另见 E9.json 中跳过搜索与复制率"])
    for t in TASKS:
        a=v["E9"]["E19"][t]["clustered"]
        table.append([NAMES[t],"focused_prose 减默认",a["n"],ci(a),"V1-E19，仅非对角"])
    sheets.append(("干预复核",table,[24,28,11,34,40]))
    ref=[["任务","T09 全量 n","T09 Δ（pp）","T27 子集 n","T27 基线 Δ（pp）","V1-R2 Δ（pp）"]]
    for t,a in v["E10"]["reference"].items():
        ref.append([NAMES[t],a["T09_full"]["n"],round(a["T09_full"]["self_pp"],3),a["T27_R1_subset"]["n"],
                    round(a["T27_R1_subset"]["self_pp"],3),round(a["R2"]["self_pp"],3)])
    sheets.append(("旧表口径",ref,[24,14,16,14,21,19]))
    sheets.extend(tables.replication(OUT))
    if pilot:
        gates=[["试验批判据","实测","判定"]]+quality_rows(pilot)
        sheets.append(("放量检查",gates,[43,29,20]))
    if score:
        if "requests" in score:
            sheets.append((scope+"计数",counting_rows(score),[18,13,16,16,16,16,18]))
        if current==TEST_D:
            rows=[["正式批判据","实测","判定"]]+quality_rows(score)
            sheets.append(("正式批质量",rows,[43,29,20]))
        if current in (TEST,TEST_D) and pilot:
            summary=[["批次","样本","自读 Δ 与 95% CI（pp）","自读检验 p","等效检验 p","判断"]]
            for stage,tr in ((version+" 试验批",pilot),(version+" 正式批",score)):
                main=tr["arms"]["explicit"]["effect"]
                verdict={"positive":"自读优势","negative":"自读损失","equivalent":"等效","inconclusive":"不确定",
                         "degenerate":"方差退化"}[main["decision"]]
                summary.append([stage,tr["n"],ci(main),main["p"],main["tost"],
                                verdict if tr is score else "仅作校准"])
            sheets.append(("E4 主检验",summary,[19,12,32,20,20,20]))
        matrix=score["arms"]["explicit"]["matrix"]
        primary=[["作者 / 读者",*MODELS,"作者平均"]]
        for m,row in zip(MODELS,matrix):
            primary.append([m,*map(pct,row),pct(sum(row)/6)])
        primary.append(["读者平均",*[pct(sum(row)/6) for row in zip(*matrix)],pct(score["arms"]["explicit"]["acc"])])
        sheets.append(("E4 等事实正确率",primary,[20,12,12,12,12,12,12,16]))
        change=[["读者","显式正确率","隐式正确率","隐式减显式（pp）","自称正确率","他称正确率","自称减他称（pp）"]]
        for j,m in enumerate(MODELS):
            def acc(k):
                return sum(row[j] for row in score["arms"][k]["matrix"])/6
            change.append([m,pct(acc("explicit")),pct(acc("implicit")),round(100*(acc("implicit")-acc("explicit")),2),
                           pct(acc("own_label")),pct(acc("other_label")),round(100*(acc("own_label")-acc("other_label")),2)])
        sheets.append(("E5 与 E8 逐读者",change,[13,17,17,24,17,17,24]))
        similarity=[["轮次","同一写作者相似度","不同写作者相似度","同一减不同"]]
        for k,item in score["similarity"].items():
            similarity.append([k,round(item["same"],4),round(item["other"],4),round(item["same"]-item["other"],4)])
        sheets.append(("E7 跨轮格式",similarity,[29,23,23,17]))
        data=[["实验条件","平均正确率","Δ_self 及 95% CI（pp）","原始对角差（pp）","最低解析率"]]
        for k,x in score["arms"].items():
            data.append([LABELS[k],pct(x["acc"]),ci(x["effect"]),round(100*x["raw_diagonal_minus_others"],2),
                         pct(min(v[k] for v in score["parse"].values()))])
        sheets.append((scope+"结果",data,[30,19,34,24,20]))
        cuts=[["笔记类型","平均词数","平均字符","首轮达标","截断率","节点保留率"]]
        for k,x in score["budgets"].items():
            cuts.append([k,round(x["mean_words"],2),round(x["mean_chars"],2),pct(x["first_ok"]),pct(x["cut"]),pct(x["node_recall"])])
        sheets.append(("篇幅与信息",cuts,[20,17,17,17,17,17]))
        sheets.extend(tables.controls(OUT/current,score,LABELS))
    sheets.extend(tables.progression(OUT))
    sheets.extend(tables.notation(OUT))
    sheets.extend(tables.order_controls(OUT))
    paired=tables.pairing_transfer(OUT)
    sheets.extend(paired)
    supplemental=tables.posthoc(OUT)
    sheets.extend(supplemental)
    notes=["按上海时间更新于 "+stamp+"。这是 V2 独立记录。历史复核与新数据分开解释。",
           "E1 机会水平为 16.7%。E2 名次范围为 1–720，名次按全局一一配对计算，单个读者的自身排名另列。E3 原假设检验按冻结定义，聚类 CI 属于补充分析。",
           "V1 的 X1 一致性 194/200，低于门槛。MuSiQue 两版错误归因仅 45.51% 一致，且提示发生变化。风格距离共线性 VIF 为 118.4。P2 因内容门槛失败停在改写阶段。人类实验未执行。",
           "A 批因 M5 四字母选择无法解析停止，未收集阅读答案。B 批另用新场景和轮换位置的单选。正式批有独立种子。数值缺失表示尚无合格记录。",
           "跨家族迁移为补充探索。26 个跨家族配对，控制作者和读者。表中为训练任务配对分数每增高一标准差对应的留出任务差异，附聚类 95% 区间。"]
    if use_c:
        notes[3]="A 批四字母选择无法解析。B 批因表格和等事实组正确率不足、最差解析率为零而停止。C 批统一四选一，另用独立样本。试验批只作校准，不进入正式统计。"
        notes.insert(1,f"当前为 {scope}，{state}。材料、回答、复测、部署和判据分表呈现。空白或待测不计为零。")
    if (OUT/"bridge/lock.json").is_file():
        notes.append("C 批表格与受控组低于 40% 门槛，停止正式放量。拆步诊断重复使用 C 批的 24 张图，只检查可解性。")
    if use_d:
        method=load(OUT/current/"protocol.json")["method"]
        desc={"two_one":"两跳加一跳","one_one_one":"逐跳读取"}[method]
        notes.append(f"D 批采用{desc}。按读者自己的预测组合映射，四条路径先在同一图内取平均。主要统计单位为世界。")
        if any((OUT/current/"attempts").glob("read_M*_recovery_*.json")):
            notes.append("有阅读节点中断。保留已完成块与缓存，续跑部署须重新复测。GPU 进度页列出原检查文件的短答值，历次短答复测页按各次检查列出数据块数。")
    if (OUT/"notation/lock.json").is_file():
        notes.append("记法移植是独立探索。只用旧 B 批提取记法，不进入 E4 主检验。区间以世界为单位，双重重抽还包括 B 批校准场景。")
    if (OUT/"order/lock.json").is_file():
        notes.append("等长对照按相同字符串重排有向边。第四种紧凑表达同时改变端点重复次数、语法与长度，单独解释。")
    if paired:
        notes.append("跨家族配对预测仅作探索。斜率为历史熟悉度每增加一个标准差，新图终点正确率改变的百分点。双重重抽同时考虑历史任务聚类与新图。两个目标共享新图。")
    if supplemental:
        notes.append("事后分析在看到正式结果后补充。自读差按图配对，斜率差双重重抽。逐个删除同一模型担任的作者和读者。逐边核验仅覆盖两类可直接解析的记法，未能核验也可能保留事实。")
    if pilot:
        notes.append("试验批判定为"+("具备正式批资格，正式状态以分片表为准。" if pilot["proceed"] else
                     "停止放量。未通过项目为 "+"、".join(GATES[k] for k,b in pilot["gates"].items() if not b)+"。"))
    return stamp,notes,sheets


def render():
    stamp,notes,sheets=content()
    wb=Workbook()
    wb.remove(wb.active)
    md=["# ACL02 · Machine Idiolects 第二轮实验",*notes,"[实验计划](../../../docs/dialects_v2/PLAN.md) · [B 批修订](../../../docs/dialects_v2/PLAN_B.md) · [C 批修订](../../../docs/dialects_v2/PLAN_C.md) · [迁移分析](../../../docs/dialects_v2/TRANSFER.md) · [工作簿](Tracker.xlsx) · [归档说明](../../../archives/"+NAME+"/README.md)"]
    md.append("[记法移植](../../../docs/dialects_v2/NOTATION.md) · [可解性诊断](../../../docs/dialects_v2/BRIDGE.md) · [D 批修订](../../../docs/dialects_v2/PLAN_D.md) · [独立复核](../../../docs/dialects_v2/CHECKS.md)")
    md.append("[等长对照](../../../docs/dialects_v2/ORDER.md) · [配对预测](../../../docs/dialects_v2/PAIRING.md) · [执行记录](../../../docs/dialects_v2/DECISIONS.md)")
    if (OUT/"sensitivity.json").is_file():
        md.append("[正式计分后的敏感性分析](../../../docs/dialects_v2/SENSITIVITY.md)")
    for name, data, widths in sheets:
        ws=wb.create_sheet(name)
        ws.sheet_view.showGridLines=False
        ws.freeze_panes="B4"
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.page_setup.orientation="landscape"
        ws.page_setup.fitToWidth=1
        ws.page_setup.fitToHeight=1
        md.append("## "+name)
        lines=[]
        for i,row in enumerate(data):
            lines.append("| "+" | ".join(map(str,row))+" |")
            if not i:
                lines.append("|"+"---|"*len(widths))
        md.append("\n".join(lines))
        for rowid,label in [(1,"ACL02    /    V2    ·    "+name),(2,"更新于 "+stamp+"    上海时间     ·     仅按已保存的实验记录统计")]:
            ws.merge_cells(start_row=rowid,start_column=1,end_row=rowid,end_column=len(widths))
            c=ws.cell(rowid,1,label)
            c.font=Font(name="Microsoft YaHei",size=15 if rowid==1 else 10,bold=rowid==1,color="FFFFFF")
            c.fill=PatternFill("solid",fgColor="142F49" if rowid==1 else "22616F")
            c.alignment=Alignment(vertical="center",indent=1)
            ws.row_dimensions[rowid].height=34 if rowid==1 else 23
        for j,size in enumerate(widths,1):
            ws.column_dimensions[get_column_letter(j)].width=size
        for i,row in enumerate(data,3):
            for j,val in enumerate(row,1):
                cell=ws.cell(i,j,val)
                status=val in ("未通过","需排查","needs_review","gate_failed")
                cell.font=Font(name="Microsoft YaHei",size=10,bold=(i==3 or j==1),color="FFFFFF" if i==3 else "A12F16" if status else "142F49")
                cell.fill=PatternFill("solid",fgColor="197774" if i==3 else "FFE4DA" if status else "EAF3F5" if i%2==0 else "FFFFFF")
                cell.alignment=Alignment(vertical="center",horizontal="left" if j==1 or len(str(val))>18 else "center",wrap_text=True)
            ws.row_dimensions[i].height=46 if name in ("总览","证据判断") else 29
        ws.auto_filter.ref=f"A3:{get_column_letter(len(widths))}{2+len(data)}"
    ws=wb["总览"]
    for i,note in enumerate(notes,16):
        ws.merge_cells(start_row=i,start_column=1,end_row=i,end_column=6)
        cell=ws.cell(i,1,note)
        cell.alignment=Alignment(wrap_text=True,vertical="center")
        cell.font=Font(name="Microsoft YaHei",color="29455A",size=10)
        ws.row_dimensions[i].height=42
    for name in ["Tracker.xlsx","STATUS.md"]:
        path=OUT/name
        tmp=path.with_suffix(f".{os.getpid()}.tmp")
        if name.endswith("xlsx"):
            wb.save(tmp)
        else:
            tmp.write_text("\n\n".join(md)+"\n")
        os.replace(tmp,path)
    print(stamp,"tracker refreshed", flush=True)


if __name__=="__main__":
    render()
