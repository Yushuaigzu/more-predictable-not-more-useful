"""Supplementary result tables. Never load response text or infer from unfinished batches."""
from idiolects import config
from .worker import load,file_hash
from .design import MODELS
from .audit import require


def pc(x):
    return "—" if x is None else f"{x:.1%}"


def span(values,scale=100):
    return "—" if not values else "["+", ".join(f"{v*scale:+.2f}" for v in values)+"]"


def interval(x):
    if x.get("estimate") is None:return "—"
    return f"{100*x['estimate']:+.2f} "+span(x.get("ci95"))


def testval(p):
    return "—" if p is None else f"{p:.4g}"


def roster(protocol):
    require(protocol["inputs"]["models.yaml"]==file_hash(config.CONFIGS/"models.yaml")
            and tuple(protocol["models"])==MODELS, "Wrong model roster")
    models=config.load("models")["models"]
    rows=[["编号","写作者及读者","模型家族","权重标识","权重提交号"]]
    for m in MODELS:
        entry=models[m]
        rows.append([m,entry["name"],entry["family"],entry["hf_id"],entry["revision"]])
    return "模型与版本",rows,[11,27,16,50,54]


def pairing_transfer(root):
    """The forward prediction is supplementary and requires certified D outcomes."""
    path=root/"pairing"/"transfer.json"
    if not path.is_file():
        return []
    folder=root/"test-d"
    pred=path.with_name("predictor.json")
    result=load(path)
    proof=load(folder/"evidence.json")
    lock=load(folder/"lock.json")
    score=load(folder/"score.json")
    require(proof["verified"] and proof["cohort"]=="test-d" and result["exploratory"]
            and result["score_sha256"]==proof["sha256"]["score"]==file_hash(folder/"score.json")
            and result["protocol"]==proof["protocol"]==lock["protocol"]
            and result["worlds"]==proof["worlds"]==lock["n"]==score["n"]
            and result["quality"]==score["gates"], "Wrong formal transfer sample")
    frozen=load(pred)
    require(result["prediction_sha256"]==file_hash(pred) and frozen["locked_at"]<lock["locked_at"]
            and result["pairs"]==len(frozen["cells"])==26, "Wrong frozen transfer prediction")
    rows=[["预测目标","新图数","跨家族配对","斜率（pp）","双重重抽 95% CI（pp）",
           "仅重抽新图 95% CI（pp）","包裹（pp）","会议（pp）","正式批质量"]]
    for key, name in (("explicit","E4 等事实写法"),("b50","E6 50 词自由笔记")):
        item=result["results"][key]
        rows.append([name,result["worlds"],result["pairs"],round(item["estimate_pp"],3),
                     span(item["ci95_pp"],1),span(item["fixed_ci95_pp"],1),
                     round(item["domains"]["shipping"],3),round(item["domains"]["meeting"],3),
                     "通过" if all(result["quality"].values()) else "受限"])
    return [("跨家族配对预测",rows,[25,11,15,14,28,30,15,15,17])]


def posthoc(root):
    path=root/"sensitivity.json"
    if not path.is_file():
        return []
    x=load(path)
    require(x["posthoc"] and x["cohort"]=="test-d"
            and x["score_sha256"]==file_hash(root/"test-d/score.json")
            and x["transfer_sha256"]==file_hash(root/"pairing/transfer.json"),
            "Detached post-hoc analysis")
    deleted=[["删去模型","保留配对","受控自读差（pp）","50 词自读差（pp）","受控配对斜率（pp）","50 词配对斜率（pp）"]]
    for m in MODELS:
        sub=x["leave_out"][m]
        deleted.append([m,sub["slopes_pp"]["pairs"],
                        *[round(sub[field][key],3) for field in ("own_pp","slopes_pp")
                          for key in ("explicit","b50")]])
    facts=[["预算","笔记数","16 个编号齐全","正确的逐边记法","正确的整链记法","核实 12 条边",
            "六位编号齐全的图","六位均核实全部边的图"]]
    for k,row in x["coverage"].items():
        n=row["all_notes"]
        facts.append([k[1:]+" 词",n["n"],n["all_ids"],n["pairs"],n["chains"],n["exact_edges"],
                      row["all_ids_worlds"],row["exact_worlds"]])
    diffs=[["估计量","图的选择","包裹","会议","受控写法（pp）","50 词自由笔记（pp）",
            "自由减受控（pp）","差的 95% 区间（pp）"]]
    for k,name in (("all","全部"),("shipping","包裹"),("meeting","会议"),
                   ("all_ids","六位编号齐全"),("exact_edges","六位均核实全部边")):
        sub=x["subsets"][k]
        diffs.append(["自读差",name,sub["domains"]["shipping"],sub["domains"]["meeting"],
                      *[round(sub[key]["estimate_pp"],3) if sub["n"] else "—"
                        for key in ("explicit","b50","difference")],span(sub["difference"]["ci95_pp"],1)])
    tr=load(root/"pairing/transfer.json")["results"]
    z=x["slope_difference"]
    diffs.append(["跨家族配对斜率","全部",diffs[1][2],diffs[1][3],
                  *[round(tr[k]["estimate_pp"],3) for k in ("explicit","b50")],
                  round(z["estimate_pp"],3),span(z["ci95_pp"],1)])
    return [("事后配对比较",diffs,[21,23,10,10,19,24,22,26]),
            ("事后逐个删模型",deleted,[15,14,22,23,25,25]),
            ("事后笔记覆盖",facts,[13,12,19,21,21,17,24,27])]


def controls(folder,score,labels):
    path=folder/"independent.json"
    if not path.is_file():return []
    rec=load(path)
    sha=file_hash(folder/"score.json")
    require(rec["verified"] and rec["score_sha256"]==sha and rec["records"]==score["read_count"],
            "Independent audit must match score")
    conditions=[["条件","题目正确率",*MODELS]]
    for k in [*score["controls"],*score["arms"]]:
        mean=score["controls"][k] if k in score["controls"] else score["arms"][k]["acc"]
        conditions.append([labels[k],pc(mean),*[pc(rec["reader_accuracy"][m][k]) for m in MODELS]])
    sheets=[("分条件读者正确率",conditions,[32,17,*([13]*6)])]
    rows=[["编号","配对差","世界数","自读交互差及 95% CI（pp）","原始 p","Holm p","平均正确率差及 95% CI（pp）"]]
    for code,values in score["secondary"].items():
        a,b=values["arms"]
        rows.append([code,labels[a]+" 减 "+labels[b],values["n"],interval(values),
                     testval(values["p"]),testval(values["holm"]),interval(rec["mean_contrasts"][code])])
    sheets.append(("E5 到 E8 配对对比",rows,[10,43,11,32,15,15,35]))
    rows=[["E4 等事实自读交互","世界数","估计及 95% CI（pp）","双侧 p","±2 pp TOST p"]]
    estimates={"原六模型":rec["primary"],"删除同家族非对角":score["no_family"],
               **{"删除 "+m:x for m,x in rec["leave_out"].items()},
               **{k:v for k,v in score["arms"]["explicit"]["domain"].items()}}
    for title,r in estimates.items():
        rows.append([title,r["n"],interval(r),testval(r["p"]),testval(r["tost"])])
    sheets.append(("E4 稳健性",rows,[28,12,32,16,18]))
    if "positions" in score:
        rows=[["读者","条件","A 次数","B 次数","C 次数","D 次数","正确率"]]
        for m,x in score["positions"].items():
            for k in ("none","table","explicit","implicit"):
                rows.append([m,labels[k],*[x[k].get(v,0) for v in "ABCD"],pc(rec["reader_accuracy"][m][k])])
        sheets.append(("四选一位置",rows,[12,29,12,12,12,12,15]))
    if "paths" in score:
        links=[k for k in score["paths"]["table"] if k.startswith("lookup_")]
        rows=[["材料","计分路径数","终点正确","全路径正确","中途错终点对",*[k[-2:]+" 段单独正确" for k in links]]]
        for k,x in score["paths"].items():
            rows.append([labels[k],x["n"],pc(x["endpoint"]),pc(x["path"]),pc(x["recovered"]),
                         *[pc(x[v]) for v in links]])
        sheets.append(("拆步与终点",rows,[28,15,16,16,19,*([19]*len(links))]))
    if (folder/"diagnostics.json").is_file():
        diag=load(folder/"diagnostics.json")
        require(diag["score_sha256"]==sha,"Wrong diagnostic version")
        rows=[["预算","篇数","原文识别","去代号识别","去代号 F1","出现菜单短语","包含自身所选","六篇均未截短的世界数","未截短自读效应（pp）"]]
        for k,item in diag["writing"].items():
            if not k.startswith("b"):continue
            clean=item["full_unclipped"]
            rows.append([labels[k],item["n"],pc(item["raw"]["accuracy"]),pc(item["masked"]["accuracy"]),
                         round(item["masked"]["macro_f1"],4),item["menu_hits"],item["selected_hits"],
                         clean["n"],interval(clean)])
        sheets.append(("自由笔记识别",rows,[17,11,14,16,15,17,17,25,30]))
        rows=[["配对标签","总对数","无效对","改变字母数","有效对中的改变率"]]
        for key,item in diag["labels"].items():
            a,b=key.split("__")
            rows.append([labels[a]+" 与 "+labels[b],item["n"],item["invalid"],item["changed"],pc(item["changed_given_valid"])])
        sheets.append(("身份提示下答案变化",rows,[46,12,12,16,22]))
        rows=[["读者","唯一输入数","重复输入组数","原文分歧组数","选项分歧组数","涉及等事实的选项分歧组数"]]
        for m,x in diag["duplicate_check"]["by_reader"].items():
            rows.append([m,*[x[k] for k in ("unique_prompts","duplicated_groups","text_disagreement",
                                             "answer_disagreement","explicit_answer_disagreement")]])
        sheets.append(("重复输入检查",rows,[11,17,18,18,17,32]))
    return sheets


def notation(root):
    folder=root/"notation"
    if not (folder/"lock.json").is_file():return []
    profile=load(folder/"profile.json")
    manifest=load(folder/"manifest.json")
    stages=load(folder/"deployments.json")["attempts"] if (folder/"deployments.json").is_file() else {}
    rows=[["模型","B 来源可提取篇数","B 来源篇数","新图已保存回答","应保存回答","状态","复测"]]
    for j,m in enumerate(MODELS):
        path=folder/f"read_{m}.progress.json"
        rec=stages.get("read_"+m,{})
        state=rec.get("state","queued")
        names={"done":"完成","running":"运行中","queued":"排队中","not_submitted":"未提交","gate_failed":"未通过",
               "needs_review":"需排查","retry":"等待重试"}
        rows.append([m,profile["counts"][j],len(profile["rows"]),load(path)["n"] if path.is_file() else 0,
                     manifest["unique"],names.get(state,state),
                     str(rec["short_pairs"])+"/50" if "short_pairs" in rec else "待核验"])
    sheets=[("记法补充进度",rows,[11,23,14,21,16,16,12])]
    if not (folder/"receipt.json").is_file():return sheets
    require(load(folder/"receipt.json")["score"]==file_hash(folder/"score.json"),"Notation score mismatch")
    result=load(folder/"score.json")
    rows=[["三元组取样","材料","世界数","平均正确率","自读交互及 95% CI（pp）","双重重抽区间（pp）","去同家族（pp）"]]
    labels={"native":"保留原分组","layers":"统一分层顺序","fixed":"再固定 24 词"}
    for code,scope in [("valid","全部可提取"),("shared","六位同时有记录"),("fallback","缺失回填表格"),("noncopy","去同款表格")]:
        out=result["profiles"][code]
        if not out:continue
        for k,name in labels.items():
            v=out[k]
            nested=result["resampled"]["intervals"][k] if code=="valid" else None
            rows.append([scope,name,result["n"],pc(v["accuracy"]["estimate"]),interval(v["delta"]),
                         span(nested),interval(v["cross_only"])])
    sheets.append(("记法移植探索",rows,[21,21,11,15,31,27,31]))
    effects=[["配对对比","总体正确率差及 95% CI（pp）","自读交互差及 95% CI（pp）"]]
    for k,label in [("native_minus_layers","原分组减分层"),("layers_minus_fixed","分层减固定词数")]:
        r=result["profiles"]["valid"][k]
        effects.append([label,interval(r["accuracy"]),interval(r["delta"])])
    effects.append(["仅链式记法，整链减逐边",interval(result["chain_minus_pairs"]),"—"])
    sheets.append(("记法配对比较",effects,[31,37,34]))
    return sheets


def progression(root):
    result=[]
    attempts=[["批次","阶段","读者或作者","逐字一致","首字符不同","使用的数据块","判定","原始复测文件"]]
    for split in ("pilot-c","notation","bridge","pilot-d","test-d","order"):
        entry=root/split/"preflights.json"
        if not entry.exists():continue
        for r in load(entry)["attempts"]:
            attempts.append([split,"写作" if r["stage"]=="write" else "阅读",r["model"],
                             str(r["matches"])+"/50",r["different_leading"],
                             r["blocks"] if r["blocks"] is not None else "待核验",
                             "通过" if r["accepted"] else "未通过",r["source"]])
    if len(attempts)>1:result.append(("历次短答复测",attempts,[18,11,15,14,17,17,13,49]))
    result.extend(recovery_checks(root/"test-d"))
    rows=[["批次","场景","阅读格","计分终点","无笔记","标准表格","受控写法","识别率","最低解析","未通过判据"]]
    hold=[["批次","笔记数","可提取","未见三元组","可提取时作者识别","按作者等权"]]
    names=dict(table_range="标准表格",explicit_range="受控写法",parsed="解析",
               power="功效",diversity="多样性",identified="识别",no_note="无笔记")
    for split in ("pilot_b","pilot-c","pilot-d","test-d"):
        path=root/split
        if not (path/"score.json").is_file():continue
        s=load(path/"score.json")
        failed="、".join(names[k] for k,b in s["gates"].items() if not b)
        rows.append([split,s["n"],s["read_count"],s.get("endpoint_count",s["read_count"]),
                     pc(s["controls"]["none"]),pc(s["controls"]["table"]),pc(s["arms"]["explicit"]["acc"]),
                     pc(s["writer_check"]["accuracy"]),pc(min(x["explicit"] for x in s["parse"].values())),failed or "无"])
        if (path/"notation_holdout.json").is_file():
            summary=load(path/"notation_holdout.json")
            require(summary["score_sha256"]==file_hash(path/"score.json"),"Changed attribution source")
            t=summary["total"]
            hold.append([split,t["n"],t["valid"],t["unseen"],pc(t["accuracy"]),pc(t["accuracy_author_balanced"])])
    if len(rows)>1:
        result.append(("各版本关键读数",rows,[16,11,15,15,15,15,15,14,15,36]))
    if len(hold)>1:
        result.append(("B 记法留出验证",hold,[16,15,15,18,23,19]))
    folder=root/"bridge"
    if (folder/"lock.json").is_file():
        app=load(folder/"deployments.json")["attempts"] if (folder/"deployments.json").is_file() else {}
        header=[["诊断读者","已保存回答格","应有全部回答格","短答复测","平台复测"]]
        for m in MODELS:
            log=folder/f"read_{m}.progress.json"
            q=app.get("read_"+m,{})
            header.append([m,load(log)["n"] if log.exists() else 0,5376,
                           str(q["short_pairs"])+"/50" if "short_pairs" in q else "待核验",pc(q.get("agreement"))])
        result.append(("拆步诊断进度",header,[18,18,19,17,17]))
    if (folder/"receipt.json").is_file():
        require(load(folder/"receipt.json")["score"]==file_hash(folder/"score.json"),"Changed vector")
        s=load(folder/"score.json")
        rows=[["方法","材料","原 C 正确率","拆步同起点","同起点差（pp）","新计分路径数","拆步正确率","全路径正确","中途错终点对"]]
        for mode,label in [("two_one","两跳加一跳"),("one_one_one","逐跳")]:
            item=s["pooled"][mode]
            for k,name in [("none","无笔记"),("table","标准表格"),("explicit","等事实"),("implicit","仅检查隐含路径")]:
                rec=item["original"][k]
                all_paths=item["all"][k]
                rows.append([label,name,pc(rec["previous"]),pc(rec["endpoint"]),round(100*rec["change"],2),
                             all_paths["n"],pc(all_paths["endpoint"]),pc(all_paths["path"]),pc(all_paths["recovered"])])
        result.append(("拆步诊断",rows,[18,22,15,15,18,17,15,16,18]))
    return result


def recovery_checks(folder):
    path=folder/"recovery.json"
    if not path.is_file():
        return []
    record=load(path)
    require(record["verified"] and record["cohort"]==folder.name
            and record["score_sha256"]==file_hash(folder/"score.json")
            and record["evidence_sha256"]==file_hash(folder/"evidence.json"),
            "Wrong recovery report")
    rows=[["读者","中断部署","最终部署","已保存块","续跑块","原缓存输入数",
           "其中未成块输入","与最终答案冲突","原平台一致率","新平台一致率","通过的短答复测"]]
    for t in record["attempts"]:
        require(file_hash(folder/"attempts"/t["snapshot"])==t["snapshot_sha256"],
                "Changed recovery snapshot")
        rows.append([t["model"],t["old_attempt"],t["final_attempt"],t["saved_blocks"],
                     t["remaining_blocks"],t["preserved_prompts"],t["partial_prompts"],
                     t["disagreements"],pc(t["original_platform"]),pc(t["final_platform"]),
                     "、".join(f"{val}/50" for val in t["short_checks"])])
    return [("断点续跑复核",rows,[10,13,13,14,12,17,19,21,18,18,25])]


def order_controls(root):
    folder=root/"order"
    if not (folder/"lock.json").exists():return []
    app=load(folder/"deployments.json")["attempts"] if (folder/"deployments.json").is_file() else {}
    res=[]
    n=load(folder/"lock.json")["n"]
    display=[["读者","已保存回答格","预期回答格","短答复测","平台复测"]]
    for m in MODELS:
        q=app.get("read_"+m,{})
        log=folder/f"read_{m}.progress.json"
        display.append([m,load(log)["n"] if log.exists() else 0,26*n,
                        str(q["short_pairs"])+"/50" if "short_pairs" in q else "待核验",pc(q.get("agreement"))])
    res.append(("等长对照进度",display,[15,18,18,17,17]))
    if not (folder/"independent.json").is_file():return res
    check=load(folder/"independent.json")
    require(check["verified"] and check["score_sha256"]==file_hash(folder/"score.json"),"Changed order score")
    s=load(folder/"score.json")
    rows=[["表示方式","平均终点正确率",*MODELS]]
    labels=dict(shuffled="随机分层",aligned="对齐分层",adjacent="相邻逐边",compact="紧凑整链")
    for k,v in s["arms"].items():
        rows.append([labels[k],pc(v["worlds"]["estimate"]),*[pc(x["estimate"]) for x in v["by_reader"]]])
    res.append(("顺序与紧凑表达",rows,[23,20,*([13]*6)]))
    rows=[["按世界配对","正确率差与 95% CI（pp）","限定词元等长（pp）","等长组合数","全部组合数"]]
    for k,v in s["comparisons"].items():
        a,b=k.split("_minus_")
        matched=check["token_sensitivity"].get(k)
        rows.append([labels[a]+" 减 "+labels[b],interval(v["worlds"]),interval(matched) if matched else "—",
                     check["token_matched"] if matched else "—",check["comparisons"] if matched else "—"])
    rows.append(["适配读者 减 通用记法",interval(s["adaptation"]["paired"]),"—","—","—"])
    res.append(("等长顺序差",rows,[31,33,31,15,15]))
    return res


def replication(root):
    """Report input and cell provenance alongside any complete, independent refit."""
    rows=[]
    if (root/"table_inventory.json").is_file():
        base=load(root/"table_inventory.json")
        require(base["source"]==load(root/"audit.json")["source_sha256"],"Wrong V1 table source")
        inventory=[["旧表文件","归档行","不同单元格","完全重复","同键冲突"]]
        for name,t in base["tables"].items():
            inventory.append([name,t["rows"],t["distinct"],len(t["identical_repeats"]),0])
        inventory.append(["合计",base["rows"],base["unique_keys"],base["rows"]-base["unique_keys"],0])
        for name in base["absent"]:
            inventory.append([name,"缺文件","—","—","—"])
        rows.append(("首轮归档表核对",inventory,[24,16,18,18,18]))
    if (root/"refit.json").is_file():
        refit=load(root/"refit.json")
        require(refit["source"]==load(root/"audit.json")["source_sha256"],"Wrong V1 refit source")
        legacy=load(root/"E3.json")
        fit=[["任务","原实例数","重拟合 Δ（pp）","原 Holm p","重拟合 Holm p","重算 TOST p","±2 pp 等效"]]
        for task, row in refit["checks"]["equivalence"]["refit"].items():
            fit.append([task,int(row["n"]),round(float(row["estimate_pp"]),4),
                        round(legacy[task]["v1_holm"],7),round(float(row["primary_holm_p"]),7),
                        round(float(row["p_tost"]),7),"通过" if row["equivalent"]=="TRUE" else "未通过"])
        rows.append(("原混合模型复算",fit,[21,14,20,17,19,19,17]))
        cells=[["旧表","重算单元格","显示值不同","原表同值重复"]]
        for table,x in refit["cells"].items():
            cells.append([table,x["generated"],len(x["different"]),len(x["archived_repeats"])])
        rows.append(("重算与原表",cells,[16,21,21,21]))
    return rows
