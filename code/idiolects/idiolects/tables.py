"""Exact layouts of T00-T29 (plan Sections 7-9). Rows and columns here MUST stay identical to
the plan. Values come from results/cells/<ID>.csv (columns: row, col, value), written by the
experiment code and the R scripts; `make_tables` merges and renders them."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

from . import config

M = ["M1", "M2", "M3", "M4", "M5", "M6"]
MNAMES = ["M1 Qwen3-8B", "M2 Qwen3-14B", "M3 Ministral-8B", "M4 Mistral-NeMo-12B", "M5 Llama-3.1-8B", "M6 Gemma-3-12B"]
TASKS3 = ["T1 ALF", "T2 MSQ", "T3 LME"]


@dataclass
class Spec:
    id: str
    title: str
    cols: list[str]                 # cols[0] is the header of the row-label column
    rows: list[str] | list[tuple]   # row label(s); tuples = several leading label columns
    fixed: dict[tuple[str, str], str] = field(default_factory=dict)  # (row_key, col) -> value
    n_label_cols: int = 1

    def row_key(self, r) -> str:
        return " | ".join(r) if isinstance(r, tuple) else r


def _matrix(tid: str, title: str) -> Spec:
    cols = ["Writer ↓ / Reader →", *M, "Row mean (writer quality)"]
    rows = [*M, "Column mean (reader skill)", "Δ_self(r): diagonal minus additive prediction (pp)"]
    return Spec(tid, title, cols, rows)


def _cross(tasks_rows: list[tuple[str, str]], first_cols: list[str], cols: list[str], tid: str, title: str,
           fixed=None) -> Spec:
    return Spec(tid, title, [*first_cols, *cols], tasks_rows, fixed or {}, n_label_cols=len(first_cols))


SPECS: dict[str, Spec] = {}


def _add(s: Spec):
    SPECS[s.id] = s


_add(Spec("T00", "Infrastructure checks",
          ["Check", "Scope", "Pass criterion", "Measured value", "Pass (Y/N)"],
          [("Model ids and revisions resolve", "13 models", "all load in vLLM"),
           ("Chat-template smoke test", "13 models", "well-formed reply to 5 fixed prompts"),
           ("Decoding determinism", "M1–M6, 200 repeated requests each", "≥ 98% identical outputs"),
           ("Cache replay", "500 cached requests", "100% served from cache, 0 GPU calls"),
           ("ALFWorld replay fidelity", "100 S episodes", "100% of observations match after replay"),
           ("MuSiQue retrieval determinism", "100 questions", "identical top-2 for repeated queries"),
           ("Action parser coverage", "S + M1–M6, 200 turns each per task", "≥ 98% of turns parse"),
           ("Word counter", "50 summaries, hand-counted", "exact match"),
           ("Judge J vs human (T3 correctness)", "100 answers, 2 annotators", "Cohen's κ ≥ 0.80")], n_label_cols=3))

_add(Spec("T01", "Instance statistics",
          ["Task", "Source episodes run", "Source success (%)", "Test instances", "Dev instances",
           "Prefix length, words (mean ± SD)", "Prefix steps or sessions (mean)", "Key facts per instance (mean)",
           "Probe questions per instance", "Remaining gold steps (mean)"], TASKS3))

_add(_cross([(t, w) for t in TASKS3 for w in ["M1", "M3", "M5", "Δ_self (pp)"]], ["Task", "Writer ↓ / Reader →"],
            ["M1", "M3", "M5", "Row mean"], "T02", "Pilot matrix (Medium budget, dev split)"))

_add(Spec("T03", "Budget calibration and power",
          ["Task", "Tight (words)", "Medium (words)", "Loose (words)", "Median HR at Medium", "Instance SD σ_u (logit)",
           "Power, n = 300", "Power, n = 400", "Power, n = 500", "Chosen n"], TASKS3))

_add(Spec("T04", "Reader bounds (test split)",
          ["Reader", "T1 ALF None", "T1 ALF Full", "T2 MSQ None", "T2 MSQ Full", "T3 LME None", "T3 LME Full",
           "Mean Full (reader strength)"], MNAMES))

_add(Spec("T05", "Summary statistics (Medium budget)",
          ["Writer", "T1 words (mean)", "T1 first-try compliance (%)", "T2 words (mean)", "T2 first-try compliance (%)",
           "T3 words (mean)", "T3 first-try compliance (%)", "Truncated after retry, all tasks (%)"], MNAMES))

_add(_matrix("T06", "T1 ALF success matrix (Medium budget, n = 300 per cell)"))
_add(_matrix("T07", "T2 MSQ success matrix (EM, Medium budget, n = 400 per cell)"))
_add(_matrix("T08", "T3 LME success matrix (judge-correct, Medium budget, n = 282 per cell)"))

_add(Spec("T09", "Self-advantage summary (RQ1, confirmatory)",
          ["Task", "Diagonal mean (%)", "Same-family mean (%)", "Cross-family mean (%)", "Δ_self, pp [95% CI]",
           "Permutation p", "β_self odds ratio [95% CI]", "One-sided p", "Holm-adjusted p", "H1 supported (Y/N)"],
          [*TASKS3, "Pooled (task fixed effect)"],
          {("Pooled (task fixed effect)", c): "—" for c in ["One-sided p", "Holm-adjusted p", "H1 supported (Y/N)"]}))

_add(_matrix("T10", "T1 ALF probe accuracy matrix (PACC %, Medium)"))
_add(_matrix("T11", "T2 MSQ probe accuracy matrix (PACC %, Medium)"))

_add(Spec("T12", "Identity vs family effects (Medium)",
          ["Task", "β_self odds ratio [95% CI]", "β_fam odds ratio [95% CI]", "β_self − β_fam, logit [95% CI]",
           "p (contrast)", "Marginal effect self (pp)", "Marginal effect family (pp)", "Δ_fam from matrix (pp) [95% CI]"],
          [*TASKS3, "Pooled"]))

_add(Spec("T13", "Self-advantage by budget",
          ["Task", "Δ_self Tight (pp) [95% CI]", "Δ_self Medium (pp) [95% CI]", "Δ_self Loose (pp) [95% CI]",
           "Mean HR Tight", "Mean HR Medium", "Mean HR Loose", "self × log2(budget), logit [95% CI]", "p (interaction)"],
          TASKS3))

_T14_rows = [*MNAMES, "Small readers, mean", "Large readers, mean", "self × reader_size, logit [95% CI] (p)"]
_T14_fixed = {(r, "Size"): s for r, s in zip(MNAMES, ["small", "large"] * 3)}
for r in _T14_rows[6:]:
    _T14_fixed[(r, "Size")] = "—"
    _T14_fixed[(r, "Reader strength: mean Full success (%)")] = "—"
_add(Spec("T14", "Self-advantage by reader (Medium)",
          ["Reader", "Size", "Reader strength: mean Full success (%)", "Δ_self(r) T1 ALF (pp)", "Δ_self(r) T2 MSQ (pp)",
           "Δ_self(r) T3 LME (pp)", "Mean Δ_self(r) (pp)"], _T14_rows, _T14_fixed))

_T15_rows = [("T1 ALF", "Early cut (⅓)"), ("T1 ALF", "Late cut (⅔)"), ("T2 MSQ", "3-hop"), ("T2 MSQ", "4-hop"),
             ("T3 LME", "Information extraction"), ("T3 LME", "Multi-session reasoning"), ("T3 LME", "Knowledge update"),
             ("T3 LME", "Temporal reasoning"), ("T3 LME", "Single-session preference"), ("T3 LME", "Abstention")]
_T15_first = {("T1 ALF", "Early cut (⅓)"), ("T2 MSQ", "3-hop"), ("T3 LME", "Information extraction")}
_add(_cross(_T15_rows, ["Task", "Subgroup"],
            ["Instances", "Mean success, all cells (%)", "Δ_self (pp) [95% CI]", "p (interaction with subgroup)"],
            "T15", "Self-advantage by instance type (Medium)",
            {(" | ".join(r), "p (interaction with subgroup)"): "—" for r in _T15_rows if r not in _T15_first}))

_G = ["Self (6 cells)", "Same family (4 cells)", "Cross family (26 cells)"]
_T16_rows = [(t, g) for t in TASKS3 for g in _G] + [("All", "Label validation, J vs human (Cohen's κ)")]
_T16_fixed = {}
for g in _G:
    _T16_fixed[(f"T3 LME | {g}", "Steps (mean)")] = "—"
    _T16_fixed[(f"T3 LME | {g}", "Repeated work (%)")] = "—"
_T16_fixed[("All | Label validation, J vs human (Cohen's κ)", "Steps (mean)")] = "—"
_T16_fixed[("All | Label validation, J vs human (Cohen's κ)", "Repeated work (%)")] = "—"
_add(_cross(_T16_rows, ["Task", "Cell group"],
            ["Steps (mean)", "Repeated work (%)", "Missing-in-summary (% of failures)", "Misread-summary (%)",
             "Wrong-in-summary (%)", "Reader-planning (%)", "Other (%)"], "T16", "Behavior by cell group (Medium)", _T16_fixed))

_T17_VAL_ROW = "Fact checker J vs human (KFR, 100 pairs, gate κ ≥ 0.70)"
_T17_COLS = ["KFR T1 ALF (%)", "KFR T2 MSQ (%)", "KFR T3 LME (%)", "HALL T1 ALF (%)", "HALL T2 MSQ (%)", "HALL T3 LME (%)"]
_add(Spec("T17", "Summary content by writer (Medium)",
          ["Writer", *_T17_COLS],
          [*MNAMES, _T17_VAL_ROW],
          {(_T17_VAL_ROW, c): "—" for c in _T17_COLS[1:]}))

_add(Spec("T18", "Self-advantage with content held fixed",
          ["Task", "Δ_self, raw (pp)", "β_self OR, no covariates", "β_self OR with KFR + HALL [95% CI]", "p",
           "Instances where all 6 writers have KFR = 100%", "Δ_self on that subset (pp) [95% CI]"], TASKS3))

_T19_rows = [(t, c) for t in TASKS3 for c in ["Original", "Paraphrased by P1", "Paraphrased by P2"]]
_add(_cross(_T19_rows, ["Task", "Summaries read"],
            ["Mean success, all cells (%)", "Diagonal mean (%)", "Δ_self (pp) [95% CI]", "Permutation p", "KFR (%)",
             "Writer attribution accuracy (%)", "Δ_self kept (% of original)"], "T19", "Effect of removing style",
            {(f"{t} | Original", "Δ_self kept (% of original)"): "100" for t in TASKS3}))

_T20_rows = [("Char n-gram LR", f"{t} original") for t in TASKS3] + [("Char n-gram LR", "All tasks original")] + \
            [("ModernBERT", f"{t} original") for t in TASKS3] + [("ModernBERT", "All tasks original"),
                                                                 ("ModernBERT", "All tasks, paraphrased by P1"),
                                                                 ("ModernBERT", "All tasks, paraphrased by P2")]
_add(_cross(_T20_rows, ["Classifier", "Texts"],
            ["Accuracy (%)", "Macro-F1", *[f"Recall {m}" for m in M], "Most confused pair"], "T20",
            "Writer attribution (6-way, chance = 16.7%)"))

STYLE_COLS = ["Words per sentence", "Bullet or header lines (%)", "Abbreviations per 100 words",
              "Undefined acronyms per 100 words", "Pronoun-to-noun ratio", "Numbers per 100 words", "Type–token ratio",
              "Key-value or JSON lines (%)"]
_add(Spec("T21", "Stylometric profile by writer (Medium, all tasks pooled)", ["Writer", *STYLE_COLS],
          [*MNAMES, "P1 paraphrases (reference)", "Writer–reader distance effect, logit per SD [95% CI]"]))

_add(Spec("T22", "Cross-surprisal matrix (z-score within reader, Medium, all tasks pooled; lower = more familiar)",
          ["Writer ↓ / Reader →", *M, "Row mean"], [*M, "Rank of own text within column (1 = most familiar)"]))

_add(Spec("T23", "Mediation and graded distance",
          ["Task", "Total self effect (pp)", "Indirect effect via XSUR (pp) [95% CI]", "Direct effect (pp) [95% CI]",
           "Proportion mediated (%)", "Style distance d(w, r), logit per SD [95% CI]", "p",
           "β_self OR after adding d(w, r) [95% CI]"], TASKS3))

_T24_rows = [*MNAMES, "All writers", "Inter-annotator agreement (Krippendorff's α)",
             "Spearman ρ of writer ranking, human vs models"]
_T24_fixed = {}
for r in _T24_rows[-2:]:
    for c in ["Model readers' PACC, same items (%)", "Best model reader's PACC (%)", "Human − model mean (pp)",
              "Human time per summary (s)"]:
        _T24_fixed[(r, c)] = "—"
_add(Spec("T24", "Human vs model readers (probe questions, Medium)",
          ["Writer", "Human PACC (%) [95% CI]", "Model readers' PACC, same items (%)", "Best model reader's PACC (%)",
           "Human − model mean (pp)", "Human time per summary (s)", "Clarity, 1–5 (mean)"], _T24_rows, _T24_fixed))

MITIG = ["Default", "Stranger prompt", "Neutral rewrite (P1)", "Schema"]
_T25_rows = [(t, c) for t in TASKS3 for c in MITIG]
_T25_fixed = {}
for t in TASKS3:
    _T25_fixed[(f"{t} | Default", "Off-diagonal gain vs Default (pp) [95% CI]")] = "0"
    for c, v in zip(MITIG, ["0", "0", "1", "0"]):
        _T25_fixed[(f"{t} | {c}", "Extra model calls per instance")] = v
_add(_cross(_T25_rows, ["Task", "Condition"],
            ["Mean success, all cells (%)", "Diagonal mean (%)", "Off-diagonal mean (%)", "Δ_self (pp) [95% CI]",
             "Off-diagonal gain vs Default (pp) [95% CI]", "KFR (%)", "Words (mean)", "Extra model calls per instance"],
            "T25", "Mitigation results (Medium)", _T25_fixed))

PEN = "Upgrade penalty = (old → new) − (new → new), pp [95% CI]"
_T26_rows = []
for fam, old, new in [("Qwen", "Old (Qwen2.5-7B)", "New (Qwen3-8B)"), ("Mistral", "Old (Mistral-7B-v0.3)", "New (Ministral-8B)")]:
    _T26_rows += [(fam, old, old), (fam, new, old), (fam, old, new), (fam, new, new), (fam, PEN, "—")]
_add(_cross(_T26_rows, ["Pair", "Writer", "Reader"], ["T1 ALF", "T2 MSQ", "T3 LME"], "T26",
            "Version drift (success %, Medium, n = 150)"))

_T27_rows = [("R1 Main", "Reference, copied from T09"),
             ("R2 Source = M2", "Trajectories written by a matrix model (self-trajectory check)"),
             ("R3 Sampling", "Temperature 0.7, 3 samples per run, averaged"),
             ("R4 Writer prompt", "A reworded writer instruction"),
             ("R5 Reader prompt", "A reworded reader instruction"),
             ("R6 Reasoning model", "X1 = Qwen3-8B with thinking on, added: 7×7 matrix"),
             ("R7 Token budget", "Budget in each writer's own tokens instead of words"),
             ("R8 API model (optional)", "One closed model added as 7th writer and reader")]
_add(_cross(_T27_rows, ["Variant", "What changes"], ["T1 ALF", "T2 MSQ", "T3 LME", "Same sign as main in all 3 tasks (Y/N)"],
            "T27", "Δ_self under variations (pp [95% CI], Medium)",
            {("R1 Main | Reference, copied from T09", "Same sign as main in all 3 tasks (Y/N)"): "—"}))

_T28_rows = [(t, a) for t in TASKS3 for a in ["Self", "Other model"]]
_add(_cross(_T28_rows, ["Task", "True author"],
            ["Stated: \"written by you\"", "Stated: \"written by another AI model\"", "No statement (from E4)",
             "Framing effect, you − another (pp)", "p (framing × true author)"], "T28",
            "Success by stated and true author (%, Medium, n = 150)",
            {(f"{t} | Other model", "p (framing × true author)"): "—" for t in TASKS3}))

_T29 = [("RQ1", "Diagonal > off-diagonal after writer and reader effects", "T09, T10, T11", "β_self > 0, Holm, ≥ 2 of 3 tasks"),
        ("RQ2", "Identity matters beyond family", "T12", "β_self − β_fam > 0"),
        ("RQ3a", "Δ_self grows with compression", "T13", "self × log2(budget) < 0"),
        ("RQ3b", "Δ_self larger for weaker readers", "T14", "self × reader_size < 0"),
        ("RQ4a", "The writer is identifiable from style", "T20", "Accuracy well above 16.7%"),
        ("RQ4b", "Style, not content, carries the effect", "T18, T19", "Δ_self survives KFR control and shrinks after paraphrase"),
        ("RQ4c", "Familiarity mediates the effect", "T22, T23", "Proportion mediated > 0"),
        ("RQ5", "A cheap intervention removes the penalty", "T25", "Off-diagonal gain > 0 with Δ_self CI covering 0"),
        ("Implication: upgrades", "New versions read old memories worse", "T26", "Upgrade penalty < 0"),
        ("Implication: audit", "People read agent notes worse than models", "T24", "Human − model < 0"),
        ("Alternative: belief", "Framing does not explain the effect", "T28", "Framing × true-author interaction not significant"),
        ("Robustness", "The effect has the same sign under all variants", "T27", "Same sign in R2–R7")]
_add(_cross(_T29, ["Question", "Hypothesis", "Deciding tables", "Test"],
            ["Result (key numbers)", "Verdict (Supported / Not supported / Mixed)"], "T29", "Research-question scorecard"))


# ---- cells I/O ---------------------------------------------------------------------------------
def write_cells(tid: str, cells: dict[tuple[str, str], str], merge: bool = True) -> None:
    """cells: {(row_key, col): value}. row_key = ' | '.join(label columns) for multi-label rows."""
    spec = SPECS[tid]
    valid_rows = {spec.row_key(r) for r in spec.rows}
    valid_cols = set(spec.cols[spec.n_label_cols:])
    for (r, c) in cells:
        if r not in valid_rows or c not in valid_cols:
            raise KeyError(f"{tid}: unknown cell ({r!r}, {c!r})")
    import fcntl
    import os
    import tempfile
    path = config.cells_path(tid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read_cells(tid) if merge else {}
        old.update({k: str(v) for k, v in cells.items()})
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        try:
            with os.fdopen(fd, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["row", "col", "value"])
                for (r, c), v in old.items():
                    w.writerow([r, c, v])
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


def read_cells(tid: str) -> dict[tuple[str, str], str]:
    p = config.cells_path(tid)
    if not p.exists():
        return {}
    with open(p, newline="") as f:
        return {(row["row"], row["col"]): row["value"] for row in csv.DictReader(f)}


def render(tid: str, template: bool = False) -> tuple[str, int]:
    """-> (markdown, number of empty cells)."""
    spec = SPECS[tid]
    cells = {} if template else read_cells(tid)
    lines = [f"**{tid}. {spec.title}**", "", "| " + " | ".join(spec.cols) + " |", "|" + " --- |" * len(spec.cols)]
    empty = 0
    for r in spec.rows:
        labels = list(r) if isinstance(r, tuple) else [r]
        key = spec.row_key(r)
        vals = []
        for c in spec.cols[spec.n_label_cols:]:
            v = spec.fixed.get((key, c)) or cells.get((key, c), "")
            if v == "":
                empty += 1
            vals.append(v)
        lines.append("| " + " | ".join(labels + vals) + " |")
    return "\n".join(lines), empty
