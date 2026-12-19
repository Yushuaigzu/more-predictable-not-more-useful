"""Build the experiment tracker workbook (../Experiment_Tracker.xlsx at the project root).

One sheet per experiment (E0-E17) with its sub-experiment checklist and its result tables, laid out
exactly as in idiolects/tables.py (= the plan). A Dashboard sheet rolls up progress with formulas.

    python scripts/build_tracker.py            # refuses to overwrite an existing tracker
    python scripts/build_tracker.py --force    # rebuild from scratch (ERASES everything filled in)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from idiolects.tables import SPECS  # noqa: E402

OUT = REPO.parent / "Experiment_Tracker.xlsx"

# ---- experiment metadata (plan Section 6 + README run order) -----------------------------------
EXPS = [
    ("E0", "Infrastructure and sanity checks", "—", "—", "All checks pass", ["T00"],
     "Prove the pipeline is correct before any result is trusted.",
     ["Start vLLM servers (scripts/serve.sh); record each model's revision hash in configs/models.yaml",
      "python -m idiolects.run --exp E0 --stage pre   (rows 1–4 of T00)",
      "After E1 and E3: python -m idiolects.run --exp E0 --stage post",
      "Two annotators fill results/E0/word_count_check.csv and results/E0/judge_check.csv",
      "Rerun --stage post; every row of T00 shows Y"]),
    ("E1", "Source trajectories and instance building", "—", "E0", "≥ 300 test + 60 dev instances per task", ["T01"],
     "Build the 300 test + 60 dev instances per task with the held-out source agent S.",
     ["python -m idiolects.run --exp E1 --task alfworld",
      "python -m idiolects.run --exp E1 --task musique",
      "python -m idiolects.run --exp E1 --task longmemeval",
      "Check T01: ≥ 300 test and 60 dev instances for every task"]),
    ("E2", "Pilot (3×3) and power analysis", "design", "E1",
     "Budgets calibrated; n fixed; Full success of every reader 20–90%", ["T02", "T03"],
     "Estimate effect size and noise on the dev split, calibrate budgets, fix n.",
     ["python -m idiolects.run --exp E2 --stage write", "python -m idiolects.run --exp E2 --stage read",
      "python -m idiolects.run --exp E2 --stage score", "Rscript analysis/power.R",
      "Apply decision rules 1–2 (Medium HR 0.4–0.8; reader Full 20–90%); rerun pilot once if needed",
      "Copy final budgets and chosen n into configs/tasks.yaml"]),
    ("E3", "Reader bounds (None / Full)", "normalization", "E1", "Full > None for every reader and task", ["T04"],
     "Floor (no summary) and ceiling (raw prefix) for each reader.",
     ["python -m idiolects.run --exp E3 --stage read", "python -m idiolects.run --exp E3 --stage score",
      "Check Full > None in every cell of T04"]),
    ("E4", "Main writer × reader matrix", "RQ1", "E2, E3, prereg tag", "Parse failures < 2% per cell",
     ["T05", "T06", "T07", "T08", "T09"],
     "Core result: every writer summarizes every test instance (Medium); every reader continues from every summary.",
     ["git tag prereg-v1 and upload the pre-registration (before reading starts)",
      "python -m idiolects.run --exp E4 --stage write", "python -m idiolects.run --exp E4 --stage read",
      "python -m idiolects.run --exp E4 --stage score (check parse-failure gate in the log)",
      "Rscript analysis/glmm.R E4"]),
    ("E5", "State-probe matrix", "RQ1 (low noise)", "E4 summaries", "—", ["T10", "T11"],
     "Readers answer the 4 probe questions from the summary alone.",
     ["python -m idiolects.run --exp E5 --stage write", "python -m idiolects.run --exp E5 --stage read",
      "python -m idiolects.run --exp E5 --stage score"]),
    ("E6", "Family vs identity", "RQ2", "E4", "—", ["T12"],
     "Separate 'my own text' from 'text from my model family'.",
     ["python -m idiolects.run --exp E6", "Rscript analysis/glmm.R E6"]),
    ("E7", "Budget, reader size, cut position", "RQ3", "E4", "—", ["T13", "T14", "T15"],
     "Rerun the matrix at Tight and Loose budgets; moderators of the effect.",
     ["python -m idiolects.run --exp E7 --stage write", "python -m idiolects.run --exp E7 --stage read",
      "python -m idiolects.run --exp E7 --stage score", "Rscript analysis/glmm.R E7"]),
    ("E8", "Behavior after handoff", "RQ1, RQ3", "E4", "Label κ ≥ 0.6", ["T16"],
     "How readers fail on other models' notes: repeated work vs missing information.",
     ["python -m idiolects.run --exp E8 --stage label",
      "Two annotators fill human_label in results/E8/human_labels.csv (100 runs, adjudicated)",
      "python -m idiolects.run --exp E8 --stage score (κ ≥ 0.6)"]),
    ("E9", "Content control", "confound", "E4 (+ E7, E10, E14 summaries)", "Fact-check κ ≥ 0.7", ["T17", "T18"],
     "Measure key-fact recall and unsupported claims; refit with content held fixed.",
     ["Run after E10 and E14 write stages: python -m idiolects.run --exp E9 --stage content",
      "Two annotators fill human in results/E9/human_facts.csv",
      "python -m idiolects.run --exp E9 --stage score", "Rscript analysis/glmm.R E9"]),
    ("E10", "Paraphrase (style-removal) control", "confound, RQ4", "E4", "Paraphrase KFR within 3 points of original",
     ["T19"], "Keep content, remove style: P1 and P2 rewrite every Medium summary; rerun all 36 cells.",
     ["python -m idiolects.run --exp E10 --stage write", "python -m idiolects.run --exp E10 --stage read",
      "After E9 and E11: python -m idiolects.run --exp E10 --stage score"]),
    ("E11", "Writer attribution and stylometry", "RQ4", "E4 summaries", "—", ["T20", "T21"],
     "Can the writer be recognized from style, and which features make up the idiolect?",
     ["python -m idiolects.run --exp E11 --stage ngram", "python -m idiolects.run --exp E11 --stage modernbert (GPU)",
      "python -m idiolects.run --exp E11 --stage style", "Rscript analysis/glmm.R E11"]),
    ("E12", "Reader familiarity and mediation", "RQ4", "E4, E11", "—", ["T22", "T23"],
     "Do readers succeed because their own text is familiar (low surprisal) to them?",
     ["Check prompt_logprobs on 5 summaries first", "python -m idiolects.run --exp E12 --stage logprobs",
      "python -m idiolects.run --exp E12 --stage score", "python analysis/mediation.py", "Rscript analysis/glmm.R E12"]),
    ("E13", "Human readers", "implication (audit)", "E4 summaries", "IRB / ethics approval", ["T24"],
     "Are people worse readers of agent notes than models?",
     ["Ethics approval received", "python -m idiolects.human.export",
      "Recruit 12 annotators; run annotation (≈ 90 min each)",
      "Place filled sheets in results/E13/filled/", "python -m idiolects.human.score"]),
    ("E14", "Mitigations", "RQ5", "E4 (+ E10 for neutral rewrite)", "—", ["T25"],
     "Find a cheap way to remove the cross-model penalty (stranger prompt, neutral rewrite, schema).",
     ["python -m idiolects.run --exp E14 --stage write", "python -m idiolects.run --exp E14 --stage read",
      "After E9: python -m idiolects.run --exp E14 --stage score"]),
    ("E15", "Model-version drift", "implication (upgrades)", "E1", "—", ["T26"],
     "Does upgrading a model degrade memories written by its old version?",
     ["scripts/serve.sh X2 X3", "python -m idiolects.run --exp E15 --stage write",
      "python -m idiolects.run --exp E15 --stage read", "python -m idiolects.run --exp E15 --stage score"]),
    ("E16", "Robustness", "all RQs", "E4", "—", ["T27"],
     "The main result does not depend on arbitrary choices (one change per variant).",
     ["python -m idiolects.run --exp E1 --source M2 (instances for R2)",
      "R2: python -m idiolects.run --exp E16 --variant R2", "R3: --variant R3", "R4: --variant R4",
      "R5: --variant R5", "R6: --variant R6 (X1 runs on M1's server, thinking on)", "R7: --variant R7", "R8 (optional, API model): --variant R8",
      "python -m idiolects.run --exp E16 --stage score"]),
    ("E17", "Authorship framing", "alternative explanation", "E4", "—", ["T28"],
     "Rule out that readers do better only because they believe they wrote the notes.",
     ["python -m idiolects.run --exp E17 --stage write", "python -m idiolects.run --exp E17 --stage read",
      "python -m idiolects.run --exp E17 --stage score", "Rscript analysis/glmm.R E17"]),
    ("Scorecard", "Research-question scorecard", "all", "E4–E17", "Filled last; ends the experiment phase", ["T29"],
     "Give every research question a verdict. When this sheet is complete, the experiment phase is finished.",
     ["All other experiments complete (Dashboard)", "Fill T29 with key numbers and verdicts", "PI sign-off"]),
]

DROPDOWNS = {  # column header -> allowed values
    "Pass (Y/N)": "Y,N", "H1 supported (Y/N)": "Y,N", "Same sign as main in all 3 tasks (Y/N)": "Y,N",
    "Verdict (Supported / Not supported / Mixed)": "Supported,Not supported,Mixed",
}

# ---- styles -------------------------------------------------------------------------------------
F = "Arial"
NAVY = "1F3864"
f_title = Font(name=F, size=14, bold=True, color=NAVY)
f_h2 = Font(name=F, size=11, bold=True, color=NAVY)
f_body = Font(name=F, size=10)
f_bold = Font(name=F, size=10, bold=True)
f_quiet = Font(name=F, size=9, italic=True, color="595959")
f_head = Font(name=F, size=10, bold=True, color="FFFFFF")
fill_head = PatternFill("solid", fgColor=NAVY)
fill_label = PatternFill("solid", fgColor="D9E1F2")
fill_input = PatternFill("solid", fgColor="FFF2CC")
fill_fixed = PatternFill("solid", fgColor="E7E6E6")
fill_kpi = PatternFill("solid", fgColor="E2EFDA")
thin = Side(style="thin", color="A6A6A6")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical="top")
center = Alignment(horizontal="center", vertical="center", wrap_text=True)

STATUS = '"Not started,In progress,Done,Blocked"'


def style(c, font=f_body, fill=None, align=wrap, border=box):
    c.font = font
    if fill:
        c.fill = fill
    c.alignment = align
    if border:
        c.border = border


def add_status_cf(ws, rng):
    ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Done"'], fill=PatternFill("solid", fgColor="C6EFCE")))
    ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Blocked"'], fill=PatternFill("solid", fgColor="FFC7CE")))
    ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"In progress"'], fill=PatternFill("solid", fgColor="FFEB9C")))


def write_table(ws, row: int, tid: str) -> tuple[int, str, int]:
    """Write one table at `row`. Returns (next free row, input range for COUNTBLANK, number of input cells)."""
    spec = SPECS[tid]
    ws.cell(row, 1, f"{tid}. {spec.title}").font = f_h2
    row += 1
    for j, h in enumerate(spec.cols, 1):
        style(ws.cell(row, j, h), f_head, fill_head, center)
    ws.row_dimensions[row].height = 45
    head_row = row
    row += 1
    first = row
    n_inputs = 0
    nl = spec.n_label_cols
    for r in spec.rows:
        labels = list(r) if isinstance(r, tuple) else [r]
        key = spec.row_key(r)
        for j, lab in enumerate(labels, 1):
            style(ws.cell(row, j, lab), f_bold if j == 1 else f_body, fill_label)
        for j, col in enumerate(spec.cols[nl:], nl + 1):
            c = ws.cell(row, j)
            fixed = spec.fixed.get((key, col))
            if fixed is not None:
                c.value = fixed
                style(c, f_body, fill_fixed, center)
            else:
                style(c, f_body, fill_input, center)
                n_inputs += 1
        row += 1
    last = row - 1
    rng = f"{get_column_letter(nl + 1)}{first}:{get_column_letter(len(spec.cols))}{last}"
    for j, col in enumerate(spec.cols[nl:], nl + 1):
        if col in DROPDOWNS:
            dv = DataValidation(type="list", formula1=f'"{DROPDOWNS[col]}"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{get_column_letter(j)}{first}:{get_column_letter(j)}{last}")
    ws.cell(row, 1, f"Source: results/tables/{tid}.md (python -m idiolects.make_tables). Grey cells are fixed by the plan.").font = f_quiet
    return row + 2, rng, n_inputs


def exp_sheet(wb, meta):
    eid, name, answers, deps, gate, tids, goal, steps = meta
    ws = wb.create_sheet(eid)
    ws.sheet_view.showGridLines = False
    ws.cell(1, 1, f"{eid} — {name}" if eid != "Scorecard" else name).font = f_title
    info = [("Goal", goal), ("Answers", answers), ("Depends on", deps), ("Gate before moving on", gate),
            ("Tables", ", ".join(tids))]
    r = 3
    for k, v in info:
        style(ws.cell(r, 1, k), f_bold, fill_label)
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
        style(ws.cell(r, 2, v))
        r += 1
    # progress block (rows 9-13), referenced by the Dashboard
    kpi_row = r + 1
    labels = ["Steps done", "Steps total", "Result cells filled", "Result cells total", "Tables complete (%)", "Gate passed (Y/N)"]
    for j, lab in enumerate(labels, 1):
        style(ws.cell(kpi_row, j, lab), f_head, fill_head, center)
    # checklist
    r = kpi_row + 3
    ws.cell(r, 1, "Sub-experiment checklist").font = f_h2
    r += 1
    for j, h in enumerate(["No.", "Step / command", "Status", "Date done", "Done by", "Output, notes, problems"], 1):
        style(ws.cell(r, j, h), f_head, fill_head, center)
    r += 1
    s_first = r
    for i, s in enumerate(steps, 1):
        style(ws.cell(r, 1, i), f_body, fill_label, center)
        style(ws.cell(r, 2, s))
        style(ws.cell(r, 3, "Not started"), f_body, fill_input, center)
        style(ws.cell(r, 4), f_body, fill_input, center)
        ws.cell(r, 4).number_format = "yyyy-mm-dd"
        style(ws.cell(r, 5), f_body, fill_input)
        style(ws.cell(r, 6), f_body, fill_input)
        r += 1
    s_last = r - 1
    dv = DataValidation(type="list", formula1=STATUS, allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(f"C{s_first}:C{s_last}")
    add_status_cf(ws, f"C{s_first}:C{s_last}")
    # tables
    r += 1
    ws.cell(r, 1, "Result tables (fill the yellow cells)").font = f_h2
    r += 2
    ranges, total = [], 0
    for tid in tids:
        r, rng, n = write_table(ws, r, tid)
        ranges.append(rng)
        total += n
    # KPI formulas
    k = kpi_row + 1
    ws.cell(k, 1, f'=COUNTIF(C{s_first}:C{s_last},"Done")')
    ws.cell(k, 2, len(steps))
    ws.cell(k, 3, f"={total}-(" + "+".join(f"COUNTBLANK({x})" for x in ranges) + ")")
    ws.cell(k, 4, total)
    ws.cell(k, 5, f"=IF(D{k}=0,0,C{k}/D{k})")
    ws.cell(k, 5).number_format = "0%"
    for j in range(1, 7):
        style(ws.cell(k, j), f_bold, fill_kpi if j != 6 else fill_input, center)
    gdv = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    ws.add_data_validation(gdv)
    gdv.add(f"F{k}")
    # widths
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 26
    for j in range(3, 16):
        ws.column_dimensions[get_column_letter(j)].width = 17
    if any(SPECS[t].n_label_cols > 1 for t in tids):
        ws.column_dimensions["B"].width = 34
    ws.freeze_panes = None
    return ws, k, s_first, s_last


def guide_sheet(wb):
    ws = wb.active
    ws.title = "Guide"
    ws.sheet_view.showGridLines = False
    ws.cell(1, 1, "Machine Idiolects — Experiment Tracker (ACL 2027)").font = f_title
    lines = [
        ("Purpose", "One sheet per experiment (E0–E17) plus the Scorecard (T29). Each sheet has a checklist of its sub-experiments and the exact result tables from the plan."),
        ("Plan", "docs/experimental_plan.md"),
        ("Code", "idiolects/ (see idiolects/README.md for commands)"),
        ("Workflow", "1) Run a step and set its Status to Done with the date. 2) After a score stage, run `python -m idiolects.make_tables` and copy the values from results/tables/<ID>.md into the yellow cells. 3) Set 'Gate passed' on the sheet. 4) The Dashboard updates by itself."),
        ("Rules", "Never type a number by hand: copy it from the generated table. Keep rows and columns as they are. A cell that cannot be filled gets '—' plus a line in the Deviations sheet."),
        ("Blocked", "Set the step's Status to Blocked and write the problem in its notes column; the Dashboard shows it."),
        ("Formats", "Rates in % with 1 decimal (63.4) · CI as 63.4 [60.1, 66.8] · signed effects as +2.1 [+0.4, +3.9] · p as 0.012 or <0.001 · odds ratios as 1.23 [1.05, 1.44]."),
    ]
    r = 3
    for k, v in lines:
        style(ws.cell(r, 1, k), f_bold, fill_label)
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=6)
        style(ws.cell(r, 2, v))
        ws.row_dimensions[r].height = 42
        r += 1
    r += 1
    ws.cell(r, 1, "Colour legend").font = f_h2
    r += 1
    for fill, txt in [(fill_input, "Yellow — fill in (results, status, dates, notes)"), (fill_fixed, "Grey — fixed by the plan, do not edit"),
                      (fill_label, "Blue — row labels"), (fill_kpi, "Green — calculated automatically")]:
        style(ws.cell(r, 1), fill=fill)
        style(ws.cell(r, 2, txt), border=None)
        r += 1
    r += 1
    ws.cell(r, 1, "Example of filled cells (format only; these numbers are illustrative, not results)").font = f_h2
    r += 1
    ex_h = ["Task", "Diagonal mean (%)", "Δ_self, pp [95% CI]", "Permutation p", "β_self odds ratio [95% CI]", "H1 supported (Y/N)"]
    ex_v = ["T1 ALF", "63.4", "+2.1 [+0.4, +3.9]", "0.008", "1.12 [1.03, 1.22]", "Y"]
    for j, h in enumerate(ex_h, 1):
        style(ws.cell(r, j, h), f_head, fill_head, center)
    for j, v in enumerate(ex_v, 1):
        style(ws.cell(r + 1, j, v), f_quiet, fill_label if j == 1 else fill_input, center)
    ws.column_dimensions["A"].width = 22
    for c in "BCDEF":
        ws.column_dimensions[c].width = 24


def dashboard_status_formula(row: int, sheet_name: str, s_first: int, s_last: int) -> str:
    s = f"'{sheet_name}'"
    return (
        f'=IF(AND(I{row}=J{row},K{row}=L{row},N{row}="Y"),"Done",'
        f'IF(OR(LEN(P{row})>0,COUNTIF({s}!C{s_first}:C{s_last},"Blocked")>0,N{row}="N"),"Blocked",'
        f'IF(OR(I{row}+K{row}>0,COUNTIF({s}!C{s_first}:C{s_last},"In progress")>0),"In progress","Not started")))'
    )


def dashboard(wb, kpis):
    ws = wb.create_sheet("Dashboard", 1)
    ws.sheet_view.showGridLines = False
    ws.cell(1, 1, "Dashboard — experiment progress").font = f_title
    ws.cell(2, 1, "Status, steps and cells are calculated from each experiment sheet. Fill Owner, dates and Blocker here.").font = f_quiet
    heads = ["ID", "Experiment", "Answers", "Depends on", "Tables", "Owner", "Start", "Target end", "Steps done",
             "Steps total", "Cells filled", "Cells total", "Tables complete", "Gate passed", "Status (auto)", "Blocker / note"]
    for j, h in enumerate(heads, 1):
        style(ws.cell(4, j, h), f_head, fill_head, center)
    targets = {'E0': '2026-12-05', 'E1': '2026-12-03', 'E2': '2026-12-05', 'E3': '2026-12-05', 'E4': '2026-12-09', 'E5': '2026-12-09', 'E6': '2026-12-10', 'E7': '2026-12-10', 'E8': '2026-12-13', 'E9': '2026-12-13', 'E10': '2026-12-13', 'E11': '2026-12-13', 'E12': '2026-12-13', 'E13': '2026-12-16', 'E14': '2026-12-13', 'E15': '2026-12-15', 'E16': '2026-12-15', 'E17': '2026-12-15', 'Scorecard': '2026-12-18'}
    from datetime import date
    r = 5
    for meta, (k, s_first, s_last) in zip(EXPS, kpis):
        eid, name, answers, deps, _, tids, _, _ = meta
        s = f"'{eid}'"
        vals = [eid, name, answers, deps, ", ".join(tids)]
        for j, v in enumerate(vals, 1):
            style(ws.cell(r, j, v), f_bold if j == 1 else f_body, fill_label if j == 1 else None)
        style(ws.cell(r, 6), f_body, fill_input)
        style(ws.cell(r, 7), f_body, fill_input, center)
        ws.cell(r, 7).number_format = "yyyy-mm-dd"
        y, m, d = map(int, targets[eid].split("-"))
        style(ws.cell(r, 8, date(y, m, d)), f_body, fill_input, center)
        ws.cell(r, 8).number_format = "yyyy-mm-dd"
        for j, col in zip(range(9, 14), "ABCDE"):
            style(ws.cell(r, j, f"={s}!{col}{k}"), f_body, fill_kpi, center)
        style(ws.cell(r, 14, f'=IF({s}!F{k}="","",{s}!F{k})'), f_body, fill_kpi, center)
        ws.cell(r, 13).number_format = "0%"
        ws.cell(r, 15, dashboard_status_formula(r, eid, s_first, s_last))
        style(ws.cell(r, 15), f_bold, fill_kpi, center)
        style(ws.cell(r, 16), f_body, fill_input)
        r += 1
    last = r - 1
    add_status_cf(ws, f"O5:O{last}")
    ws.conditional_formatting.add(f"H5:H{last}", FormulaRule(formula=[f'AND(O5<>"Done",H5<TODAY())'],
                                                              font=Font(name=F, color="C00000", bold=True)))
    style(ws.cell(r, 1, "Total"), f_bold, fill_label)
    for j, col in [(9, "I"), (10, "J"), (11, "K"), (12, "L")]:
        style(ws.cell(r, j, f"=SUM({col}5:{col}{last})"), f_bold, fill_kpi, center)
    style(ws.cell(r, 13, f"=IF(L{r}=0,0,K{r}/L{r})"), f_bold, fill_kpi, center)
    ws.cell(r, 13).number_format = "0%"
    style(ws.cell(r, 15, f'=COUNTIF(O5:O{last},"Done")&" of {len(EXPS)} done"'), f_bold, fill_kpi, center)
    ws.cell(r + 2, 1, "Target end dates follow the plan's schedule (Section 10). A red date = overdue and not done.").font = f_quiet
    widths = [10, 34, 18, 22, 22, 14, 12, 12, 10, 10, 11, 11, 12, 10, 14, 36]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "C5"


def deviations(wb):
    ws = wb.create_sheet("Deviations")
    ws.sheet_view.showGridLines = False
    ws.cell(1, 1, "Deviations log — every change to a frozen decision, every '—' cell").font = f_title
    heads = ["Date", "Experiment", "What changed", "Why", "Tables affected", "Approved by"]
    for j, h in enumerate(heads, 1):
        style(ws.cell(3, j, h), f_head, fill_head, center)
    for r in range(4, 34):
        for j in range(1, 7):
            style(ws.cell(r, j), f_body, fill_input)
        ws.cell(r, 1).number_format = "yyyy-mm-dd"
    for j, w in enumerate([12, 12, 40, 40, 16, 16], 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        raise SystemExit(f"{OUT} exists; refusing to overwrite filled data (use --force to rebuild from scratch).")
    covered = [t for m in EXPS for t in m[5]]
    assert sorted(covered) == sorted(SPECS), "every table must belong to exactly one sheet"
    wb = Workbook()
    guide_sheet(wb)
    kpis = [exp_sheet(wb, m)[1:] for m in EXPS]
    dashboard(wb, kpis)
    deviations(wb)
    wb.calculation.fullCalcOnLoad = True
    wb.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
