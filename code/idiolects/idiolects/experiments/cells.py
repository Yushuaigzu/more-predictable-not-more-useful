"""Score stage: turn runs/summaries into table cells (results/cells/<ID>.csv) and write the
flat CSVs the R scripts read. One function per experiment, named after it."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import config
from .. import metrics as mx
from ..schemas import io, load_instances
from ..tables import MNAMES, TASKS3, write_cells

M = config.model_group("matrix")
LBL = config.TASK_LABEL
NAME = dict(zip(M, MNAMES))
SELF_ROW = "Δ_self(r): diagonal minus additive prediction (pp)"


# ---- loading ------------------------------------------------------------------------------------
def runs(exp: str) -> pd.DataFrame:
    df = pd.DataFrame(list(io.read(config.Paths(exp).runs)))
    if df.empty:
        raise SystemExit(f"No runs for {exp}. Run its read stage first.")
    return df


def summaries(exp: str) -> pd.DataFrame:
    return pd.DataFrame(list(io.read(config.Paths(exp).summaries)))


def inst_meta(task: str, split: str = "test") -> pd.DataFrame:
    rows = []
    for it in load_instances(config.instances_path(task, split)):
        m = it.meta
        rows.append({"instance_id": it.instance_id, "cut": m.get("cut"), "hops": m.get("hops"), "group": m.get("group")})
    return pd.DataFrame(rows)


def _is_lme_abs(df: pd.DataFrame) -> pd.Series:
    """C4: identify LongMemEval abstention (_abs) rows for secondary analysis."""
    is_lme = df["task"] == "longmemeval"
    by_id = df["instance_id"].astype(str).str.endswith("_abs")
    by_grp = df["group"].eq("Abstention") if "group" in df.columns else False
    return is_lme & (by_id | by_grp)


def primary_lme(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude LME abstention (_abs) rows from primary handover-success metrics and HR."""
    if df.empty:
        return df
    return df[~_is_lme_abs(df)]


def write_lme_abstention_secondary(df: pd.DataFrame, exp: str) -> dict:
    """C4 secondary report: LongMemEval abstention accuracy by condition, budget, writer, reader."""
    sub = df[_is_lme_abs(df)]
    out: dict = {"exp": exp, "n_rows": int(len(sub)), "n_instances": int(sub["instance_id"].nunique()) if len(sub) else 0}
    if len(sub):
        by_cond = {}
        for cond, grp in sub.groupby("condition", dropna=False):
            by_cond[str(cond)] = {
                "n": int(len(grp)),
                "mean_success": float(grp["success"].mean()),
                "by_reader": {str(r): float(g["success"].mean()) for r, g in grp.groupby("reader")},
            }
            if grp["budget"].notna().any():
                by_cond[str(cond)]["by_budget"] = {
                    str(b): float(g["success"].mean()) for b, g in grp.groupby("budget")
                }
        out["by_condition"] = by_cond
    p = config.Paths(exp).dir / "lme_abstention_secondary.json"
    p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def sel(df, task=None, cond=None, budget=None, exclude_lme_abs: bool = False):
    d = df
    if task:
        d = d[d.task == task]
    if exclude_lme_abs:
        d = primary_lme(d)
    if cond:
        d = d[d.condition == cond]
    if budget:
        d = d[d.budget == budget]
    return d


def matrix_stats(d: pd.DataFrame, ids: list[str], value: str = "success") -> dict:
    insts, arr = mx.cube(d, value, ids)
    return _cube_stats(insts, arr, ids)


def _cube_stats(insts: list[str], arr: np.ndarray, ids: list[str]) -> dict:
    S = mx.cell_means(arr)
    fit = mx.cell_fit(S, ids)
    ci = mx.bootstrap(arr, lambda X: mx.delta_self(X, ids))
    return {"insts": insts, "arr": arr, "S": S, "dself": fit["dself"], "dfam": fit["dfam"], "per_reader": fit["per_reader"], "ci": ci,
            "p": mx.perm_p(S), "groups": mx.group_means(S, ids), "n": len(insts)}


def fill_matrix(tid: str, d: pd.DataFrame, ids=M, value="success") -> dict:
    st = matrix_stats(d, ids, value)
    S, pr = st["S"], st["per_reader"]
    c = {}
    for i, w in enumerate(ids):
        for j, r in enumerate(ids):
            c[(w, r)] = mx.pct(S[i, j])
        c[(w, "Row mean (writer quality)")] = mx.pct(S[i].mean())
    for j, r in enumerate(ids):
        c[("Column mean (reader skill)", r)] = mx.pct(S[:, j].mean())
        c[(SELF_ROW, r)] = mx.pp(pr[j])
    c[("Column mean (reader skill)", "Row mean (writer quality)")] = mx.pct(S.mean())
    c[(SELF_ROW, "Row mean (writer quality)")] = f"Δ_self = {mx.pp(st['dself'])}"
    write_cells(tid, c)
    return st


# ---- GLMM export --------------------------------------------------------------------------------
def export_glmm(df: pd.DataFrame, path, extra: pd.DataFrame | None = None) -> None:
    d = df[df.writer.notna()].copy()
    d["self"] = (d.writer == d.reader).astype(int)
    d["same_family"] = [int(config.family(w) == config.family(r) and w != r) for w, r in zip(d.writer, d.reader)]
    d["reader_size"] = [config.size(r) for r in d.reader]
    d["budget_words"] = [config.budget_words(t, b) for t, b in zip(d.task, d.budget)]
    if extra is not None:
        d = d.merge(extra, how="left")
    cols = [c for c in ["exp", "condition", "task", "instance_id", "writer", "reader", "budget", "budget_words", "sample",
                        "success", "self", "same_family", "reader_size", "cut", "hops", "group", "kfr", "hall", "xsur", "dist"]
            if c in d.columns]
    d[cols].to_csv(path, index=False)


# ---- E1 ----------------------------------------------------------------------------------------
def E1(variant=None, only_task=None):
    c = {}
    for t in config.TASKS:
        if only_task and t != only_task:
            continue
        test = load_instances(config.instances_path(t, "test"))
        dev = load_instances(config.instances_path(t, "dev"))
        if not test:
            continue
        log = list(io.read(config.RESULTS / "E1" / f"source_log_{t}.jsonl"))
        L = LBL[t]
        allx = test + dev
        if t == "longmemeval":
            words = [sum(len(turn["content"].split()) for s in x.history for turn in s["turns"]) for x in test]
            steps = [len(x.history) for x in test]
            c[(L, "Source episodes run")] = "—"
            c[(L, "Source success (%)")] = "—"
            c[(L, "Remaining gold steps (mean)")] = "—"
        else:
            from ..textutil import render_prefix
            words = [len(render_prefix(x.prefix).split()) for x in test]
            steps = [len(x.prefix) for x in test]
            c[(L, "Source episodes run")] = str(len(log))
            c[(L, "Source success (%)")] = mx.pct(np.mean([r["won"] for r in log])) if log else "—"
            c[(L, "Remaining gold steps (mean)")] = mx.num(np.mean([x.meta["remaining_gold_steps"] for x in test]), 1)
        c[(L, "Test instances")] = str(len(test))
        c[(L, "Dev instances")] = str(len(dev))
        c[(L, "Prefix length, words (mean ± SD)")] = f"{np.mean(words):.0f} ± {np.std(words):.0f}"
        c[(L, "Prefix steps or sessions (mean)")] = mx.num(np.mean(steps), 1)
        c[(L, "Key facts per instance (mean)")] = mx.num(np.mean([len(x.key_facts) for x in allx]), 1)
        c[(L, "Probe questions per instance")] = mx.num(np.mean([len(x.probes) for x in allx]), 1) if t != "longmemeval" else "—"
    write_cells("T01", c)


# ---- E2 pilot ----------------------------------------------------------------------------------
def E2(variant=None):
    df = runs("E2")
    sm = summaries("E2")
    ids = config.model_group("pilot")
    write_lme_abstention_secondary(df, "E2")
    c, hr_c = {}, {}
    trunc_report = {}
    hr_diagnostics = {}
    for t in config.TASKS:
        L = LBL[t]
        d = sel(df, t, "default", "medium", exclude_lme_abs=True)
        st = matrix_stats(d, ids)
        S, pr = st["S"], st["per_reader"]
        for i, w in enumerate(ids):
            for j, r in enumerate(ids):
                c[(f"{L} | {w}", r)] = mx.pct(S[i, j])
            c[(f"{L} | {w}", "Row mean")] = mx.pct(S[i].mean())
        for j, r in enumerate(ids):
            c[(f"{L} | Δ_self (pp)", r)] = mx.pp(pr[j])
        c[(f"{L} | Δ_self (pp)", "Row mean")] = mx.pp(st["dself"])
        none = sel(df, t, "none", exclude_lme_abs=True).groupby("reader").success.mean().reindex(ids).to_numpy()
        full = sel(df, t, "full", exclude_lme_abs=True).groupby("reader").success.mean().reindex(ids).to_numpy()
        hr_info = mx.handoff_retention_summary(S, none, full, ids)
        hr_c[(L, "Median HR at Medium")] = mx.num(hr_info["median_reader_hr"])
        hr_diagnostics[t] = {k: v for k, v in hr_info.items() if k != "hr"}
        hr_diagnostics[t]["median_reader_hr"] = (
            None if not np.isfinite(hr_info["median_reader_hr"]) else hr_info["median_reader_hr"]
        )
        hr_diagnostics[t]["mean_hr"] = (
            None if not np.isfinite(hr_info["mean_hr"]) else hr_info["mean_hr"]
        )
        if hr_info["n_invalid_readers"] > 0:
            print(
                f"[E2] {L}: HR undefined (Full <= None) for {hr_info['n_invalid_readers']}/{len(ids)} readers "
                f"({hr_info['invalid_readers']}; {hr_info['n_invalid_cells']}/{hr_info['n_total_cells']} cells NA)"
            )
        for lvl, col in [("tight", "Tight (words)"), ("medium", "Medium (words)"), ("loose", "Loose (words)")]:
            hr_c[(L, col)] = str(config.budget_words(t, lvl))
        flags = [f"{r}:{v:.0%}" for r, v in zip(ids, full) if v < 0.2 or v > 0.9]
        if flags:
            print(f"[E2] {L}: reader Full success outside 20–90%: {flags}  (decision rule 2)")
        if not sm.empty and "truncated" in sm.columns:
            ts = sm[sm.task == t]
            if len(ts):
                trunc_report[t] = {
                    b: {
                        "all": float(g["truncated"].mean()),
                        "by_writer": {str(w): float(gw["truncated"].mean()) for w, gw in g.groupby("writer")},
                        "first_try_ok": float(g["first_try_ok"].mean()),
                    }
                    for b, g in ts.groupby("budget")
                }
                if "medium" in trunc_report[t]:
                    print(f"[E2] {L}: Medium truncation rate = {trunc_report[t]['medium']['all']:.1%} "
                          f"(first-try ok = {trunc_report[t]['medium']['first_try_ok']:.1%})")
    if trunc_report:
        (config.Paths("E2").dir / "truncation_summary.json").write_text(json.dumps(trunc_report, indent=2, sort_keys=True) + "\n")
    (config.Paths("E2").dir / "hr_diagnostics.json").write_text(json.dumps(hr_diagnostics, indent=2, sort_keys=True) + "\n")
    write_cells("T02", c)
    write_cells("T03", hr_c)
    export_glmm(df[df.condition == "default"], config.Paths("E2").dir / "glmm_input.csv",
                pd.concat([inst_meta(t, "dev") for t in config.TASKS]))
    print("[E2] now run: Rscript analysis/power.R  (fills σ_u, power and chosen n in T03)")


# ---- E3 bounds ---------------------------------------------------------------------------------
def bounds(split="test") -> dict:
    df = runs("E3")
    out = {}
    for t in config.TASKS:
        for b in ["none", "full"]:
            out[(t, b)] = sel(df, t, b, exclude_lme_abs=True).groupby("reader").success.mean().reindex(M).to_numpy()
    return out


def E3(variant=None):
    write_lme_abstention_secondary(runs("E3"), "E3")
    B = bounds()
    c = {}
    gate_failures = []
    for i, m in enumerate(M):
        for t in config.TASKS:
            none_v = float(B[(t, "none")][i])
            full_v = float(B[(t, "full")][i])
            c[(NAME[m], f"{LBL[t]} None")] = mx.pct(none_v)
            c[(NAME[m], f"{LBL[t]} Full")] = mx.pct(full_v)
            if not np.isfinite(full_v - none_v) or full_v <= none_v:
                gate_failures.append({"task": t, "reader": m, "none": none_v, "full": full_v})
        c[(NAME[m], "Mean Full (reader strength)")] = mx.pct(np.mean([B[(t, "full")][i] for t in config.TASKS]))
    write_cells("T04", c)
    gate = {"all_full_gt_none": len(gate_failures) == 0, "n_failures": len(gate_failures), "failures": gate_failures}
    (config.Paths("E3").dir / "bounds_gate.json").write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
    if gate_failures:
        print(f"[E3] Full > None gate FAILED for {len(gate_failures)} reader×task cells: {gate_failures}")


# ---- E4 main -----------------------------------------------------------------------------------
def E4(variant=None):
    df = runs("E4")
    sm = summaries("E4")
    write_lme_abstention_secondary(df, "E4")
    c5 = {}
    for m in M:
        for t, k in zip(config.TASKS, ["T1", "T2", "T3"]):
            s = sm[(sm.writer == m) & (sm.task == t) & (sm.budget == "medium")]
            c5[(NAME[m], f"{k} words (mean)")] = mx.num(s.n_words.mean(), 1)
            c5[(NAME[m], f"{k} first-try compliance (%)")] = mx.pct(s.first_try_ok.mean())
        s = sm[(sm.writer == m) & (sm.budget == "medium")]
        c5[(NAME[m], "Truncated after retry, all tasks (%)")] = mx.pct(s.truncated.mean())
    write_cells("T05", c5)

    c9, arrs = {}, []
    for t, tid in zip(config.TASKS, ["T06", "T07", "T08"]):
        st = fill_matrix(tid, sel(df, t, "default", "medium", exclude_lme_abs=True))
        arrs.append(st["arr"])
        L = LBL[t]
        c9[(L, "Diagonal mean (%)")] = mx.pct(st["groups"]["self"])
        c9[(L, "Same-family mean (%)")] = mx.pct(st["groups"]["family"])
        c9[(L, "Cross-family mean (%)")] = mx.pct(st["groups"]["cross"])
        c9[(L, "Δ_self, pp [95% CI]")] = mx.pct_ci(st["dself"], st["ci"], signed=True)
        c9[(L, "Permutation p")] = mx.pval(st["p"])
        pf = sel(df, t, "default", "medium", exclude_lme_abs=True)
        print(f"[E4] {L}: parse-failure rate per cell max = "
              f"{pf.assign(pf=pf.error.eq('parse')).groupby(['writer', 'reader']).pf.mean().max():.1%} (gate < 2%)")
    pooled = np.concatenate(arrs, axis=0)
    S = mx.cell_means(pooled)
    P = "Pooled (task fixed effect)"
    g = mx.group_means(S, M)
    c9[(P, "Diagonal mean (%)")] = mx.pct(g["self"])
    c9[(P, "Same-family mean (%)")] = mx.pct(g["family"])
    c9[(P, "Cross-family mean (%)")] = mx.pct(g["cross"])
    c9[(P, "Δ_self, pp [95% CI]")] = mx.pct_ci(mx.delta_self(S, M), mx.bootstrap(pooled, lambda X: mx.delta_self(X, M)), signed=True)
    c9[(P, "Permutation p")] = mx.pval(mx.perm_p(S))
    write_cells("T09", c9)
    meta = pd.concat([inst_meta(t) for t in config.TASKS])
    export_glmm(df, config.Paths("E4").dir / "glmm_input.csv", meta)
    print("[E4] now run: Rscript analysis/glmm.R E4   (fills odds ratios, p, Holm in T09 and T12)")


# ---- E5 probes ---------------------------------------------------------------------------------
def E5(variant=None):
    df = runs("E5")
    fill_matrix("T10", sel(df, "alfworld", "probe", "medium"))
    fill_matrix("T11", sel(df, "musique", "probe", "medium"))


# ---- E7 budgets / readers / subgroups (also T14, T15 from E4) ------------------------------------
def E7(variant=None):
    df4, df7 = runs("E4"), runs("E7")
    B = bounds()
    c13, c14, c15 = {}, {}, {}
    for t in config.TASKS:
        L = LBL[t]
        for lvl, df, cap in [("tight", df7, "Tight"), ("medium", df4, "Medium"), ("loose", df7, "Loose")]:
            st = matrix_stats(sel(df, t, "default", lvl, exclude_lme_abs=True), M)
            c13[(L, f"Δ_self {cap} (pp) [95% CI]")] = mx.pct_ci(st["dself"], st["ci"], signed=True)
            hr_info = mx.handoff_retention_summary(st["S"], B[(t, "none")], B[(t, "full")], M)
            c13[(L, f"Mean HR {cap}")] = mx.num(hr_info["mean_hr"])
            if hr_info["n_invalid_readers"] > 0:
                print(
                    f"[E7] {L} ({cap}): HR undefined (Full <= None) for {hr_info['n_invalid_readers']}/{len(M)} readers "
                    f"({hr_info['invalid_readers']}; {hr_info['n_invalid_cells']}/{hr_info['n_total_cells']} cells NA)"
                )
        st = matrix_stats(sel(df4, t, "default", "medium", exclude_lme_abs=True), M)
        diagE = st["per_reader"]
        for i, m in enumerate(M):
            c14[(NAME[m], f"Δ_self(r) {L} (pp)")] = mx.pp(diagE[i])
        small = [i for i, m in enumerate(M) if config.size(m) == "small"]
        large = [i for i, m in enumerate(M) if config.size(m) == "large"]
        c14[("Small readers, mean", f"Δ_self(r) {L} (pp)")] = mx.pp(diagE[small].mean())
        c14[("Large readers, mean", f"Δ_self(r) {L} (pp)")] = mx.pp(diagE[large].mean())
        # subgroups
        meta = inst_meta(t)
        d = sel(df4, t, "default", "medium").merge(meta, on="instance_id")
        key, groups = {"alfworld": ("cut", [("early", "Early cut (⅓)"), ("late", "Late cut (⅔)")]),
                       "musique": ("hops", [(3, "3-hop"), (4, "4-hop")]),
                       "longmemeval": ("group", [(g, g) for g in ["Information extraction", "Multi-session reasoning",
                                                                   "Knowledge update", "Temporal reasoning",
                                                                   "Single-session preference", "Abstention"]])}[t]
        for val, lab in groups:
            dd = d[d[key] == val]
            if dd.empty:
                continue
            s = matrix_stats(dd, M)
            c15[(f"{L} | {lab}", "Instances")] = str(s["n"])
            c15[(f"{L} | {lab}", "Mean success, all cells (%)")] = mx.pct(s["S"].mean())
            c15[(f"{L} | {lab}", "Δ_self (pp) [95% CI]")] = mx.pct_ci(s["dself"], s["ci"], signed=True)
    for i, m in enumerate(M):
        c14[(NAME[m], "Reader strength: mean Full success (%)")] = mx.pct(np.mean([B[(t, "full")][i] for t in config.TASKS]))
        c14[(NAME[m], "Mean Δ_self(r) (pp)")] = mx.pp(np.mean([
            matrix_stats(sel(df4, t, "default", "medium", exclude_lme_abs=True), M)["per_reader"][i] for t in config.TASKS]))
    write_cells("T13", c13)
    write_cells("T14", c14)
    write_cells("T15", c15)
    both = pd.concat([df4[df4.condition == "default"], df7[df7.condition == "default"]])
    meta = pd.concat([inst_meta(t) for t in config.TASKS])
    export_glmm(both, config.Paths("E7").dir / "glmm_input.csv", meta)
    print("[E7] now run: Rscript analysis/glmm.R E7")


# ---- E10 paraphrase ----------------------------------------------------------------------------
def _kfr_index() -> pd.DataFrame:
    p = config.RESULTS / "E9" / "content.jsonl"
    return pd.DataFrame(list(io.read(p)))


def _complete_primary_cube(df: pd.DataFrame, task: str, cond: str) -> tuple[list[str], np.ndarray, set[str]]:
    d = sel(df, task, cond, "medium", exclude_lme_abs=True)
    if "sample" in d:
        d = d[d["sample"].fillna(0) == 0]
    insts, arr = mx.cube(d, "success", M)
    complete = {iid for iid, matrix in zip(insts, arr) if np.isfinite(matrix).all()}
    return insts, arr, complete


def _paired_matrix_stats(task: str, runs_by_condition: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """Score each condition on the same ordered IDs with a complete primary matrix in every arm."""
    cubes = {}
    complete_ids = []
    for cond, df in runs_by_condition.items():
        insts, arr, complete = _complete_primary_cube(df, task, cond)
        cubes[cond] = insts, arr
        complete_ids.append(complete)

    common = sorted(set.intersection(*complete_ids))
    if not common:
        raise RuntimeError(f"No complete paired primary instances on {task} across {', '.join(cubes)}")
    return {cond: _cube_stats(common, arr[pd.Index(insts).get_indexer(common)], M)
            for cond, (insts, arr) in cubes.items()}


def _paired_means(df, task, insts, column):
    if df.empty:
        return {}
    paired = df[(df.task == task) & (df.budget == "medium") & df.writer.isin(M) & df.instance_id.isin(insts)]
    return paired.groupby("condition")[column].mean().to_dict()


def E10(variant=None):
    df4, df10 = runs("E4"), runs("E10")
    content = primary_lme(_kfr_index())
    attr_path = config.RESULTS / "E11" / "attribution_by_condition.json"
    attr = json.loads(attr_path.read_text()) if attr_path.exists() else {}
    c = {}
    any_para = False
    for t in config.TASKS:
        L = LBL[t]
        observed = set(df10.loc[(df10.task == t) & (df10.budget == "medium"), "condition"])
        arms = {"default": df4}
        for cond in ("para_P1", "para_P2"):
            if cond in observed:
                _, _, complete = _complete_primary_cube(df10, t, cond)
                if complete:
                    arms[cond] = df10
        if len(arms) == 1:
            continue
        any_para = True
        stats = _paired_matrix_stats(t, arms)
        base = stats["default"]
        kfr = _paired_means(content, t, base["insts"], "kfr")
        for cond, st in stats.items():
            transform = cond.removeprefix("para_") if cond != "default" else "-"
            lab = "Original" if cond == "default" else f"Paraphrased by {transform}"
            scond = f"default|{transform}|S|words|t0.0"
            k = f"{L} | {lab}"
            c[(k, "Mean success, all cells (%)")] = mx.pct(st["S"].mean())
            c[(k, "Diagonal mean (%)")] = mx.pct(st["groups"]["self"])
            c[(k, "Δ_self (pp) [95% CI]")] = mx.pct_ci(st["dself"], st["ci"], signed=True)
            c[(k, "Permutation p")] = mx.pval(st["p"])
            if not content.empty:
                c[(k, "KFR (%)")] = mx.pct(kfr[scond]) if scond in kfr else ""
            if f"{t}|{scond}" in attr:
                c[(k, "Writer attribution accuracy (%)")] = mx.pct(attr[f"{t}|{scond}"])
            if cond != "default":
                c[(k, "Δ_self kept (% of original)")] = f"{100 * st['dself'] / base['dself']:.0f}" if base["dself"] else "—"
    if not any_para:
        raise RuntimeError("[E10] no paraphrase runs to compare with Original")
    write_cells("T19", c)


# ---- E14 mitigations ---------------------------------------------------------------------------
def E14(variant=None):
    df4, df10, df14 = runs("E4"), runs("E10"), runs("E14")
    arms = {"default": df4, "stranger": df14, "para_P1": df10, "schema": df14}
    content = primary_lme(_kfr_index())
    sm = primary_lme(pd.concat([summaries("E4"), summaries("E10"), summaries("E14")], ignore_index=True))
    off = lambda S: float(S[~np.eye(len(S), dtype=bool)].mean())  # noqa: E731
    c = {}
    for t in config.TASKS:
        L = LBL[t]
        stats = _paired_matrix_stats(t, arms)
        base = stats["default"]
        words = _paired_means(sm, t, base["insts"], "n_words")
        kfr = _paired_means(content, t, base["insts"], "kfr")
        for cond, lab, scond in [("default", "Default", "default|-|S|words|t0.0"),
                                 ("stranger", "Stranger prompt", "stranger|-|S|words|t0.0"),
                                 ("para_P1", "Neutral rewrite (P1)", "default|P1|S|words|t0.0"),
                                 ("schema", "Schema", "schema|-|S|words|t0.0")]:
            st = stats[cond]
            k = f"{L} | {lab}"
            c[(k, "Mean success, all cells (%)")] = mx.pct(st["S"].mean())
            c[(k, "Diagonal mean (%)")] = mx.pct(st["groups"]["self"])
            c[(k, "Off-diagonal mean (%)")] = mx.pct(off(st["S"]))
            c[(k, "Δ_self (pp) [95% CI]")] = mx.pct_ci(st["dself"], st["ci"], signed=True)
            if lab != "Default":
                gain = off(st["S"]) - off(base["S"])
                c[(k, "Off-diagonal gain vs Default (pp) [95% CI]")] = mx.pct_ci(
                    gain, mx.bootstrap_diff(st["arr"], base["arr"], off), signed=True
                )
            c[(k, "Words (mean)")] = mx.num(words[scond], 1) if scond in words else ""
            if not content.empty:
                c[(k, "KFR (%)")] = mx.pct(kfr[scond]) if scond in kfr else ""
    write_cells("T25", c)


# ---- E15 version drift -------------------------------------------------------------------------
def E15(variant=None):
    df = runs("E15")
    c = {}
    pairs = [("Qwen", "X2", "M1", "Old (Qwen2.5-7B)", "New (Qwen3-8B)"), ("Mistral", "X3", "M3", "Old (Mistral-7B-v0.3)", "New (Ministral-8B)")]
    for t in config.TASKS:
        L = LBL[t]
        d = sel(df, t, "default", "medium", exclude_lme_abs=True)
        for fam, old, new, lo, ln in pairs:
            ids = [old, new]
            _, arr = mx.cube(d, "success", ids)
            S = mx.cell_means(arr)
            for (wi, w), (ri, r) in [((0, lo), (0, lo)), ((1, ln), (0, lo)), ((0, lo), (1, ln)), ((1, ln), (1, ln))]:
                c[(f"{fam} | {w} | {r}", L)] = mx.pct(S[wi, ri])
            pen = lambda S: float(S[0, 1] - S[1, 1])  # noqa: E731  old->new minus new->new
            c[(f"{fam} | {PEN_ROW} | —", L)] = mx.pct_ci(pen(S), mx.bootstrap(arr, pen), signed=True)
    write_cells("T26", c)


PEN_ROW = "Upgrade penalty = (old → new) − (new → new), pp [95% CI]"


# ---- E16 robustness ----------------------------------------------------------------------------
R_ROWS = {"R2": "R2 Source = M2 | Trajectories written by a matrix model (self-trajectory check)",
          "R3": "R3 Sampling | Temperature 0.7, 3 samples per run, averaged",
          "R4": "R4 Writer prompt | A reworded writer instruction",
          "R5": "R5 Reader prompt | A reworded reader instruction",
          "R6": "R6 Reasoning model | X1 = Qwen3-8B with thinking on, added: 7×7 matrix",
          "R7": "R7 Token budget | Budget in each writer's own tokens instead of words",
          "R8": "R8 API model (optional) | One closed model added as 7th writer and reader"}


def E16(variant=None):
    from ..run import exp_cfg
    c = {}
    main = runs("E4")
    signs = {}
    for t in config.TASKS:
        st = matrix_stats(sel(main, t, "default", "medium", exclude_lme_abs=True), M)
        c[("R1 Main | Reference, copied from T09", LBL[t])] = mx.pct_ci(st["dself"], st["ci"], signed=True)
        signs[t] = np.sign(st["dself"])
    for v in ([variant] if variant else list(R_ROWS)):
        p = config.Paths(f"E16_{v}").runs
        if not p.exists():
            continue
        df = runs(f"E16_{v}")
        cfg = exp_cfg("E16", v)
        ids = cfg["writers"]
        same = True
        for t in config.TASKS:
            st = matrix_stats(sel(df, t, None, "medium", exclude_lme_abs=True), ids)
            c[(R_ROWS[v], LBL[t])] = mx.pct_ci(st["dself"], st["ci"], signed=True)
            same &= np.sign(st["dself"]) == signs[t]
        c[(R_ROWS[v], "Same sign as main in all 3 tasks (Y/N)")] = "Y" if same else "N"
    write_cells("T27", c)


# ---- E17 framing -------------------------------------------------------------------------------
def E17(variant=None):
    df, df4 = runs("E17"), runs("E4")
    n = config.load("experiments")["E17"]["n_per_task"]
    c = {}
    for t in config.TASKS:
        L = LBL[t]
        keep = set(sorted(df[df.task == t].instance_id.unique()))
        for author, is_self in [("Self", True), ("Other model", False)]:
            def mean(d):
                d = d[(d.writer == d.reader) == is_self]
                return d.success.mean()
            ys = mean(sel(df, t, "frame_self", "medium", exclude_lme_abs=True))
            yo = mean(sel(df, t, "frame_other", "medium", exclude_lme_abs=True))
            yn = mean(sel(df4[df4.instance_id.isin(keep)], t, "default", "medium", exclude_lme_abs=True))
            k = f"{L} | {author}"
            c[(k, "Stated: \"written by you\"")] = mx.pct(ys)
            c[(k, "Stated: \"written by another AI model\"")] = mx.pct(yo)
            c[(k, "No statement (from E4)")] = mx.pct(yn)
            c[(k, "Framing effect, you − another (pp)")] = mx.pp(ys - yo)
    write_cells("T28", c)
    export_glmm(df, config.Paths("E17").dir / "glmm_input.csv")
    print(f"[E17] n per task = {n}; now run: Rscript analysis/glmm.R E17")
