"""Internal review copy with navigation, source provenance and a per-cell change log."""
from collections import Counter
import math
import unicodedata

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as letter
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.properties import PageSetupProperties

from dialects_v2.audit import require
from idiolects.tables import SPECS

INK = "16324E"
TEAL = "006B61"
RUST = "835100"
WHITE = "FFFFFF"
GUIDE = "目录"
NOTES = {
    "T00": "仅有技术核验。D1 暂缓人工核验。",
    "T07": "MuSiQue 有 400 道完整测试题。开发与测试可共享子问题。",
    "T08": "LongMemEval-Oracle 主分析排除 18 道拒答题。人工一致性暂缓。",
    "T09": "V1 的唯一主检验。三个任务单侧检验经 Holm 校正。合并行仅作描述。",
    "T12": "原假设有正方向，原程序的 p 值为双侧 Wald 检验。这里保留原值，未另行择取检验方向。",
    "T13": "按三档全样本复算。HR 的分母很小时比值可大于 1。",
    "T14": "原资料没有最后三行的跨任务均值。按任务解释交互。",
    "T16": "自动标签未经人工校验。MuSiQue 另一次提示及判据均有变化。",
    "T17": "旧 Excel 未列人工核验行。现按原定义展示，D1 暂缓。",
    "T18": "三任务的完整子集均不足原程序的 20 例下限。自动事实指标没有人工验证。",
    "T19": "前 150 / 150 / 143 例。P2 未通过内容门槛。原始自读差接近零时保留比例不稳定。",
    "T20": "混合任务和单任务的作者识别。跨任务留出另见第二轮，两个口径不可互换。",
    "T23": "保留历史数值。总效应接近零且风格距离高度共线，比例不能用于因果解释。",
    "T24": "D1 暂缓人工评测。空缺对人类可读性不提供证据。",
    "T25": "每个干预与同一子集的默认笔记比较。ALF / MSQ / LME 分别为 150 / 150 / 143 例。",
    "T26": "标题保留设计数。LongMemEval-Oracle 排除拒答题，读者和作者版本同时涉及规模差异。",
    "T27": "原 R1 行标签沿用旧版。实际基准为前 150 / 150 / 143 例。R2 更换轨迹，LME 沿用原数据。",
    "T28": "V1 没有读者归属提示的结果。V2-E8 只测新图，不能移填。",
    "T29": "本轮回顾判定。三任务依次为 ALFWorld、MuSiQue、LongMemEval-Oracle。只对 RQ1 作确认性解释。",
}


def width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(text))


def lines(value, size):
    return sum(max(1, math.ceil(width(line) / (size * .83))) for line in str(value).splitlines())


def add_sheet(book, key, title, note, headers, data, widths, frozen=1, color=TEAL):
    page = book.create_sheet(key)
    n = len(headers)
    require(len(widths) == n and all(len(line) == n for line in data), f"Ragged page {key}")
    page.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    page.sheet_properties.tabColor = color
    page.sheet_view.showGridLines = False
    page.sheet_view.zoomScale = 85
    page.page_setup.orientation = "landscape"
    page.page_setup.paperSize = page.PAPERSIZE_A3 if sum(widths) > 190 else page.PAPERSIZE_A4
    page.page_setup.fitToWidth, page.page_setup.fitToHeight = 1, 0
    page.print_title_rows = "1:3"
    page.freeze_panes = f"{letter(frozen + 1)}4"
    for idx, size in enumerate(widths, 1):
        page.column_dimensions[letter(idx)].width = size
    for i, (text, bg, size) in enumerate([(title, INK, 15), (note, "E1F2F0", 11)], 1):
        page.merge_cells(start_row=i, start_column=1, end_row=i, end_column=n)
        c = page.cell(i, 1, text)
        c.font = Font(name="Calibri", size=size, bold=i == 1, color=WHITE if i == 1 else INK)
        c.fill = PatternFill("solid", fgColor=bg)
        c.alignment = Alignment(wrap_text=True, vertical="center", indent=1)
        page.row_dimensions[i].height = max(36, lines(text, sum(widths) * 11 / size)*21 + 10)
    if key != GUIDE:
        page["A1"].hyperlink = Hyperlink(ref="A1", location=f"'{GUIDE}'!A1", display=title)
    fixed = set()
    if key in SPECS:
        spec = SPECS[key]
        fixed = {(i, j) for i, descriptor in enumerate(spec.rows, 4)
                 for j, col in enumerate(spec.cols, 1) if (spec.row_key(descriptor), col) in spec.fixed}
    for idx, row in enumerate([headers, *data], 3):
        height = 1
        for j, (value, size) in enumerate(zip(row, widths), 1):
            c = page.cell(idx, j, value)
            require(c.data_type != "f", "Unexpected formula")
            heading = idx == 3
            muted = isinstance(value, str) and value.startswith("—")
            bg = color if heading else ("F2F6FA" if idx % 2 == 0 else WHITE)
            if (idx, j) in fixed:
                bg = "E5E9EB"
            elif not heading and muted:
                bg = "FFF2D7"
            foreground = "50606B" if (idx, j) in fixed else (RUST if muted else INK)
            c.fill = PatternFill("solid", fgColor=bg)
            c.font = Font(name="Calibri", size=11, bold=heading or j == 1,
                          color=WHITE if heading else foreground)
            c.alignment = Alignment(wrap_text=True, vertical="center",
                                    horizontal="left" if j <= frozen or size > 28 else "center", indent=1)
            height = max(height, lines(value, size - 2))
        page.row_dimensions[idx].height = min(400, 14 + 17 * height)
    page.auto_filter.ref = f"A3:{letter(n)}{len(data)+3}"
    return page


def record_workbook(audit, path):
    out = Workbook()
    out.remove(out.active)
    out.properties.creator = "ACL02"
    out.properties.title = "Machine Idiolects | 证据核对"
    changes = Counter(row[0] for row in audit["changes"])
    keys = ["T29", "V2", "格子差异", "缺项与占位", "版式差异", *list(SPECS)[:-1]]
    info = {
        "V2": "第二轮证据判断，摘自归档的独立工作簿",
        "缺项与占位": "每一格均列原因。灰色固定项依照原方案，不计入缺失。",
        "格子差异": "服务器首轮 Excel 与原生 CSV 的差异，保留原值。",
        "版式差异": "样本量标题和人工核验行的版本差异。",
    }
    index = []
    for key in keys:
        num = Counter(audit["counts"].get(key, {}))
        if key in info:
            index.append([key, info[key], *["—"] * 5, "核对"])
        else:
            index.append([key, SPECS[key].title, num["archived"], num["placeholder"], num["missing"],
                          num["fixed"], changes[key], "回顾" if key == "T29" else "归档"])
    total = Counter(audit["totals"])
    title = "Machine Idiolects     /     证据核对     ·     " + audit["sign_off"]
    note = (f"原生结果 {total['archived']} 格，原表占位 {total['placeholder']} 格，缺项 {total['missing']} 格。"
            f"另列 T29 回顾判断 {total['review']} 格。点击编号跳转，点击各页标题返回。"
            "旧表、原始记录和正式判定未改。")
    ix = add_sheet(out, GUIDE, title, note, ["表", "内容", "原生结果", "占位", "缺项", "固定", "差异", "来源"],
                   index, [20, 69, 14, 11, 11, 11, 11, 11])
    for i, target in enumerate(keys, 4):
        link = ix.cell(i, 1)
        link.hyperlink = Hyperlink(ref=link.coordinate, location=f"'{target}'!A1", display=target)
        link.font = Font(name="Calibri", color="005996", size=11, underline="single", bold=True)
    for key in keys:
        if key == "V2":
            head, *data = audit["v2"]
            add_sheet(out, key, "V2     /     证据判断", "来自冻结的 V2 工作簿。E4 为唯一新主检验。",
                      head, data, [10, 34, 25, 50, 58])
        elif key in info:
            header, data, sizes = {
                "格子差异": (["表", "归档 Excel", "行", "列", "旧值", "原生 CSV"],
                         audit["changes"], [10, 16, 46, 45, 28, 30]),
                "缺项与占位": (["表", "行", "列", "原始状态", "说明"], audit["omissions"], [10, 52, 45, 17, 49]),
                "版式差异": (["表", "原页", "旧版", "原定义"], audit["layout"], [10, 12, 62, 62]),
            }[key]
            add_sheet(out, key, key, info[key], header, data, sizes, color=RUST)
        else:
            spec = SPECS[key]
            data = audit["tables"][key]
            sizes = [max(17, min(42 if j < spec.n_label_cols else 27,
                                max(width(line[j]) for line in data) + 5))
                     for j in range(len(spec.cols))]
            head = list(spec.cols)
            if key == "T29":
                sizes = [23, 33, 20, 32, 63, 18]
                head[-2:] = ["本轮核对结果", "回顾判定"]
            add_sheet(out, key, f"{key}     /     {spec.title}",
                      NOTES.get(key, "来自首轮服务器快照。原生值按行列键逐格保留。"),
                      head, data, sizes, min(2, spec.n_label_cols), INK if key != "T29" else TEAL)
    # Excel uses zip entries with timestamps. Verify by value after reopening the file.
    out.save(path)
    check = load_workbook(path, read_only=True)
    require(check.sheetnames == [GUIDE, *keys], "Incomplete workbook")
    for sheet in out:
        rows = list(check[sheet.title].values)
        require(rows == list(sheet.values), f"Workbook readback differs for {sheet.title}")
    check.close()


def record_markdown(report, path):
    old = report["changes"]
    blank = sum(r[-2] is None for r in old)
    counts = Counter(report["totals"])
    body = ["# 两轮证据核对", "", "内部审阅稿，PI 尚未签字。原始记录和工作簿保持原样。"
            "[审阅工作簿](Experiment_Tracker_review.xlsx) · [逐格记录](reconciliation.json)", "",
            f"原生结果 {counts['archived']} 格，原生占位 {counts['placeholder']} 格，无原生格 {counts['missing']} 个。"
            f"与服务器归档 Excel 相比，{blank} 个有值的键在旧表缺失，{len(old)-blank} 个内容有差异。"
            "T07 和 T08 按 400 与 282 个主样本标注，T17 补列暂缓的人工核验行。",
            "", "## 第一轮十二条回顾判定", "",
            "三项依次为 ALFWorld、MuSiQue、LongMemEval-Oracle。pp 表示百分点。原 T29 无原生记录。"
            "本次根据原检验及完成情况重新整理，保留未执行和无法识别的情形。",
            "", "|问题|判定|证据|原表|", "|---|---|---|---|"]
    for k, _, refs, _, evidence, decision in report["tables"]["T29"]:
        body.append(f"|{k}|{decision}|{evidence}|{refs}|")
    head, *data = report["v2"]
    body.extend(["", "## 第二轮独立判断", "", "|" + "|".join(head) + "|", "|---|---|---|---|---|"])
    body.extend("|" + "|".join(line) + "|" for line in data)
    body.extend(["", "## 缺项和已有占位", "", "|表|数量|原因|", "|---|---:|---|"])
    for (tid, note), n in Counter((r[0], r[-1]) for r in report["omissions"]).items():
        body.append(f"|{tid}|{n}|{note}|")
    body.extend(["", "原始服务器快照的 SHA-256 为 " + chr(96) + report["source"] + chr(96) + "。", ""])
    path.write_text("\n".join(body), encoding="utf-8")
