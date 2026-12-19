"""Reconcile V1 table cells with the archived workbook. Never update either tracker."""
import io
from collections import Counter

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from dialects_v2 import audit, refit
from dialects_v2.audit import require
from idiolects.tables import SPECS, TASKS3


def original_tables(archive, summary):
    inventory = refit.inventory(archive)
    require(inventory == summary["table_inventory"], "V1 table manifest changed")
    tables = {}
    for tid, spec in SPECS.items():
        keys = {(spec.row_key(row), col) for row in spec.rows for col in spec.cols[spec.n_label_cols:]}
        fixed = set(spec.fixed)
        require(fixed <= keys, "Invalid fixed layout " + tid)
        data = {}
        if tid in inventory["tables"]:
            data, _ = refit.cells(archive.read(audit.RESULT + f"cells/{tid}.csv"), archived=True)
        require(set(data) <= keys - fixed and all(value.strip() for value in data.values()),
                "Invalid archived cell " + tid)
        tables[tid] = data
    return tables


def reason(tid, row, value=None):
    """V1 design omissions and stopped arms have different meanings."""
    if tid in ("T00", "T16", "T17", "T24"):
        return "D1 暂缓人工评测"
    if tid == "T01":
        return "LongMemEval 不用源轨迹或探针"
    if tid == "T14":
        return "原表没有汇总行的跨任务均值"
    if tid == "T18":
        return "全作者事实完整的实例少于原程序要求的 20 例"
    if tid == "T19" and row.endswith("by P2"):
        return "P2 在 ALFWorld 未通过事实保留门槛，整组效用比较停止"
    if tid == "T27":
        variant = row.split()[0]
        if variant == "R3":
            return "C10 暂缓采样变体"
        if variant == "R6":
            return "X1 复测未达 98% 门槛"
        if variant == "R8":
            return "按原决定暂缓闭源 API"
        if variant in ("R4", "R5", "R7"):
            return "机会性变体无原生结果"
    if tid == "T28":
        return "未执行 V1-E17，V2-E8 样本与读法不同"
    raise ValueError(f"Unclassified omission {tid} {row} {value}")


def decisions(tables, summary):
    """The verdict texts apply to this hash-locked release, numbers come from keyed cells."""
    def col(tid, label, rows=TASKS3):
        return " / ".join(tables[tid][row, label] for row in rows)

    def by_task(tid, arm, label):
        return col(tid, label, [t + " | " + arm for t in TASKS3])

    e3 = summary["E3"]
    e10 = summary["E10"]
    h1 = [e3[t]["v1_holm"] < .05 for t in audit.TASKS]
    equivalent = [e3[t]["per_instance"]["tost"] < .05 for t in audit.TASKS]
    require(not any(h1) and equivalent == [False, False, True], "Review primary decisions")
    require(not e10["x1"]["gate"] and e10["human"] == "deferred D1" and not tables["T28"],
            "Review missing arms")
    require(not tables["T24"] and not tables["T29"], "Unexpected original verdicts")
    accuracy = col("T20", "Accuracy (%)", [c + " | All tasks original" for c in ("Char n-gram LR", "ModernBERT")])
    contrast = col("T12", "β_self − β_fam, logit [95% CI]")
    reader = " / ".join(tables["T14"][SPECS["T14"].rows[-1], k] for k in SPECS["T14"].cols[3:6])
    drift = [SPECS["T26"].row_key(r) for r in SPECS["T26"].rows if r[-1] == "—"]
    require(len(drift) == 2, "Missing upgrade contrasts")
    upgrades = "。".join(k.split(" | ")[0] + " " + " / ".join(tables["T26"][k, t] for t in TASKS3)
                         for k in drift)
    ranking = e10["reference"]["alfworld"]
    require(ranking["T27_R1_subset"]["self_pp"] > 0 > ranking["R2"]["self_pp"], "Check R2 direction")
    schema = by_task("T25", "Schema", "Off-diagonal gain vs Default (pp) [95% CI]")
    p2 = next(x for x in summary["E9"]["E10_paraphrase_gate"]
              if x["task"] == "alfworld" and x["paraphraser"] == "P2")
    require(p2["kfr_gate_pass_pm3pp"] == "False", "P2 gate changed")
    x1 = e10["x1"]
    return {
        "RQ1": ("未支持", f"单侧 Holm p 为 {col('T09', 'Holm-adjusted p')}，通过 {sum(h1)}/3。"
                "仅 LongMemEval-Oracle 在 ±2 pp 内通过等效检验。"),
        "RQ2": ("未支持", f"身份减家族的 logit 差为 {contrast}。区间均含零。"
                "原假设有正方向，表中保留原程序的双侧 Wald 检验。"),
        "RQ3a": ("未支持", f"预算交互 p 为 {col('T13', 'p (interaction)')}。"),
        "RQ3b": ("未支持", f"大模型相对小模型的交互为 {reader}。MuSiQue 的方向与假设相反。"),
        "RQ4a": ("支持识别", f"跨实例的原文字符模型和 ModernBERT 识别率分别为 {accuracy} %。"
                  "同任务与混合任务分类仍可利用格式和内容。"),
        "RQ4b": ("未支持", f"控制 KFR 和 HALL 后 p 为 {col('T18', 'p')}。P1 结果随任务而异。"
                  f"P2 在 ALFWorld 的 KFR 变化为 {float(p2['kfr_delta_pp']):+.2f} pp，未过门槛。"),
        "RQ4c": ("无法识别", f"自读与风格距离相关 {e10['collinearity']['r']:.3f}，"
                  f"VIF {e10['collinearity']['vif']:.1f}。总效应接近零，比例不能解释为因果中介。"),
        "RQ5": ("结果不一", f"结构提示使异读变化 {schema} pp。仅 MuSiQue 显示明确的提高，"
                "原分析未建立普遍的交接损失。"),
        "Implication: upgrades": ("结果不一", f"旧笔记减新笔记，固定新读者，单位 pp。{upgrades}。"),
        "Implication: audit": ("暂缓", "D1 暂缓人工读者及人工核验，无法比较人和模型。"),
        "Alternative: belief": ("未测", "T28 无原生结果。没有用 V2 的图任务替代。"),
        "Robustness": ("部分未支持", f"ALFWorld 匹配子集 R1 为 {ranking['T27_R1_subset']['self_pp']:+.2f} pp，"
                       f"R2 为 {ranking['R2']['self_pp']:+.2f} pp，符号改变。X1 为 "
                       f"{x1['identical']}/{x1['n']}，其余变体未齐。"),
    }


def tracker_positions(book):
    """Find every original table by its ID. An old copy omitted the last T17 row."""
    positions, layout = {}, []
    for page in book:
        if not (page.title.startswith("E") or page.title == "Scorecard"):
            continue
        rows = list(page.values)
        for pos, line in enumerate(rows):
            heading = str(line[0])
            tid = heading[:3]
            if tid not in SPECS or not heading.startswith(tid + ". "):
                continue
            spec = SPECS[tid]
            require(tid not in positions and list(rows[pos + 1][:len(spec.cols)]) == spec.cols,
                    "Duplicate or incompatible tracker layout " + tid)
            if heading[5:] != spec.title:
                layout.append([tid, page.title, heading[5:], spec.title])
            coords = {}
            for idx, row in enumerate(spec.rows):
                num = pos + 3 + idx
                existing = rows[num - 1]
                if tid == "T17" and row == spec.rows[-1] and str(existing[0]).startswith("Source:"):
                    layout.append([tid, page.title, "缺少验证行", row])
                    continue
                key = spec.row_key(row)
                require(key == " | ".join(existing[:spec.n_label_cols]), "Row changed " + key)
                for col in range(spec.n_label_cols, len(spec.cols)):
                    address = f"{page.title}!{get_column_letter(col + 1)}{num}"
                    coords[key, spec.cols[col]] = address, existing[col]
            positions[tid] = coords
    require(positions.keys() == SPECS.keys(), "Missing archived sheets")
    return positions, layout


def reconcile(archive, summary):
    tables = original_tables(archive, summary)
    book = load_workbook(io.BytesIO(archive.read("Experiment_Tracker.xlsx")), read_only=True)
    positions, layout = tracker_positions(book)
    book.close()
    verdicts = decisions(tables, summary)
    require(verdicts.keys() == {r[0] for r in SPECS["T29"].rows}, "Incomplete scorecard")
    differences, omissions, rendered, counts = [], [], {}, {}
    for tid, spec in SPECS.items():
        items, kinds = [], Counter()
        for row in spec.rows:
            key = spec.row_key(row)
            line = list(row) if isinstance(row, tuple) else [row]
            for col in spec.cols[spec.n_label_cols:]:
                cell = key, col
                if cell in spec.fixed:
                    val, kind = spec.fixed[cell], "fixed"
                elif tid == "T29":
                    verdict, evidence = verdicts[row[0]]
                    val, kind = (evidence if col == spec.cols[-2] else verdict), "review"
                elif cell in tables[tid]:
                    val = tables[tid][cell]
                    kind = "placeholder" if val.startswith("—") else "archived"
                    address, previous = positions[tid][cell]
                    if previous != val:
                        differences.append([tid, address, key, col, previous, val])
                else:
                    val, kind = "—", "missing"
                if kind in ("missing", "placeholder"):
                    omissions.append([tid, key, col, "原表占位" if kind == "placeholder" else "无原生格",
                                      reason(tid, key, val)])
                line.append(val)
                kinds[kind] += 1
            items.append(line)
        rendered[tid] = items
        counts[tid] = dict(kinds)
    tally = sum((Counter(c) for c in counts.values()), Counter())
    require(tally["archived"] + tally["placeholder"] == summary["table_inventory"]["unique_keys"]
            and tally["review"] == 24, "Key count differs")
    current = load_workbook(io.BytesIO(summary["tracker"]), read_only=True)
    v2 = list(current["证据判断"].values)[2:]
    current.close()
    require([r[0] for r in v2[1:]] == [f"E{i}" for i in range(11)], "Incomplete V2 verdicts")
    return dict(source=audit.SERVER, counts=counts, totals=dict(tally), layout=layout, changes=differences,
                omissions=omissions, tables=rendered, v2=v2, sign_off="待 PI 审阅")


def run():
    from dialects_v2.worker import save
    from .sources import OUTPUT, checked_summary
    from .workbook import record_markdown, record_workbook

    with audit.snapshot() as archive:
        report = reconcile(archive, checked_summary())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT / "reconciliation.json", report)
    record_workbook(report, OUTPUT / "Experiment_Tracker_review.xlsx")
    record_markdown(report, OUTPUT / "SCORECARD.md")
    print(report["totals"], "archived Excel differences", len(report["changes"]))


if __name__ == "__main__":
    run()
