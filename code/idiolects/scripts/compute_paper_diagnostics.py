"""Compute all ACL 2027 paper & reviewer-defense diagnostics (read-only on live results).

Writes clean, reproducible JSON, CSV, and Markdown outputs strictly inside:
    results/diagnostics/

Sections:
  1. Confirmatory E4 & Sensitivity Suite (t-TOST, LME 300, crossed GLMM, MSQ chain clustering, 36-cell ANOVA SS)
  2. Authorship & Familiarity vs. Utility Dissociation (E11 + E12 + UTF-8 byte/word XSUR + T23 collinearity)
  3. Mechanistic Forensics of Task-Specific Writer Failures (T2 MSQ premature conjecture, T3 LME temporal loss & T17, T1 ALF probe reversal & headroom)
  4. Version Drift 2x2 Difference-in-Differences (E15)
  5. Paraphrase Content Gate (E9/E10) & Live Interim Progress Snapshot
"""
from __future__ import annotations

import datetime as dt
import fcntl
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.mediation import effects as mediation_effects  # noqa: E402
from idiolects import config, metrics as mx, textutil  # noqa: E402
from idiolects.experiments import cells as exp_cells  # noqa: E402
from idiolects.reader import score_probe  # noqa: E402
from idiolects.schemas import Step  # noqa: E402
from idiolects.surprisal import WRAP  # noqa: E402
from idiolects.tasks.alfworld import parse_state  # noqa: E402
from idiolects.tokenization import NativeMistral, tokenizer as serving_tokenizer  # noqa: E402
from scripts.tier2_common import find_rscript  # noqa: E402

M = config.model_group("matrix")
TASKS = list(config.TASKS)
LBL = config.TASK_LABEL
DIAG_DIR = config.RESULTS / "diagnostics"
RSCRIPT_BIN = find_rscript(ROOT)
N_BOOT = 2000
SEED = 13
ALF_SOURCE_PROTOCOL = "13ab50fa479c26763af68f995413bcaaed2eb1eb07e8a90dd8fc9c3b56fa3d89"


# ---- Provenance & Safe Read Helpers -------------------------------------------------------------
def read_bytes_snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
    """Atomically snapshot raw file bytes under .update.lock (if applicable) and compute SHA-256."""
    lock_path = Path(str(path) + ".update.lock")
    if lock_path.exists():
        with lock_path.open("r") as guard:
            fcntl.flock(guard, fcntl.LOCK_SH)
            with path.open("rb") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                raw = f.read()
    else:
        raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    return raw, {"path": str(path), "sha256": sha, "bytes": len(raw)}


def load_jsonl_snapshot(path: Path, provenance: dict[str, dict]) -> list[dict]:
    """Read JSONL from an exact byte snapshot (splitting only on LF/CRLF) and record SHA-256 + row count."""
    raw, meta = read_bytes_snapshot(path)
    rows = []
    lines = [ln for ln in raw.decode("utf-8").split("\n") if ln.strip()]
    skipped_incomplete = 0
    for idx, s in enumerate(lines):
        try:
            rows.append(json.loads(s))
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                skipped_incomplete += 1
            else:
                raise
    meta["n_rows"] = len(rows)
    if skipped_incomplete:
        meta["skipped_incomplete_lines"] = skipped_incomplete
    rel = str(path.relative_to(ROOT))
    provenance[rel] = meta
    return rows


def load_csv_snapshot(path: Path, provenance: dict[str, dict]) -> pd.DataFrame:
    """Read CSV from an exact byte snapshot and record SHA-256 + row count."""
    raw, meta = read_bytes_snapshot(path)
    from io import BytesIO
    df = pd.read_csv(BytesIO(raw))
    meta["n_rows"] = int(len(df))
    provenance[str(path.relative_to(ROOT))] = meta
    return df


def load_json_snapshot(path: Path, provenance: dict[str, dict]) -> Any:
    raw, meta = read_bytes_snapshot(path)
    obj = json.loads(raw.decode("utf-8"))
    meta["n_rows"] = len(obj) if isinstance(obj, (list, dict)) else 1
    provenance[str(path.relative_to(ROOT))] = meta
    return obj


# ---- Shared Statistical Helpers -----------------------------------------------------------------
def paired_instance_tost(deltas: np.ndarray, bounds_pp: tuple[float, ...] = (2.0, 1.5)) -> dict[str, Any]:
    """Paired-instance t-test, one-sided 95% upper bound, 90%/95% t-CIs, and TOST at given pp bounds."""
    n = int(len(deltas))
    est = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / np.sqrt(n))
    df = n - 1
    t90 = float(stats.t.ppf(0.95, df))
    t95 = float(stats.t.ppf(0.975, df))
    out: dict[str, Any] = {
        "n": n,
        "df": df,
        "estimate_pp": 100.0 * est,
        "se_pp": 100.0 * se,
        "ci90_pp": [100.0 * (est - t90 * se), 100.0 * (est + t90 * se)],
        "ci95_pp": [100.0 * (est - t95 * se), 100.0 * (est + t95 * se)],
        "one_sided_95_upper_bound_pp": 100.0 * (est + t90 * se),
        "one_sided_95_lower_bound_pp": 100.0 * (est - t90 * se),
        "p_one_sided_gt0": float(stats.t.sf(est / se, df)) if se > 0 else float(est <= 0),
        "p_two_sided": float(2.0 * stats.t.sf(abs(est) / se, df)) if se > 0 else float(est == 0),
        "tost": {},
    }
    for b_pp in bounds_pp:
        b = b_pp / 100.0
        if se == 0:
            p_low = float(est <= -b)
            p_up = float(est >= b)
        else:
            p_low = float(stats.t.sf((est + b) / se, df))
            p_up = float(stats.t.cdf((est - b) / se, df))
        p_tost = max(p_low, p_up)
        out["tost"][f"pm_{b_pp:.1f}pp"] = {
            "bound_pp": b_pp,
            "p_lower": p_low,
            "p_upper": p_up,
            "p_tost": p_tost,
            "equivalent": bool(p_tost < 0.05),
        }
    return out


def summarize_matrix_cube(arr: np.ndarray, ids: list[str] = M) -> dict[str, Any]:
    """Compute matrix means, Delta_self, Delta_fam, 2000-rep bootstrap CIs, exact perm_p, and per-instance t-TOST."""
    S = mx.cell_means(arr)
    fit = mx.cell_fit(S, ids)
    groups = mx.group_means(S, ids)
    ci_self = mx.bootstrap(arr, lambda X: mx.delta_self(X, ids), n_boot=N_BOOT, seed=SEED)
    ci_fam = mx.bootstrap(arr, lambda X: mx.delta_family(X, ids), n_boot=N_BOOT, seed=SEED)
    E = mx.double_center(S)
    import itertools
    obs = float(np.mean(np.diag(E)))
    perm_vals = np.array([E[np.arange(len(ids)), list(p)].mean() for p in itertools.permutations(range(len(ids)))])
    perm_ge = int(np.sum(perm_vals >= obs - 1e-12))
    inst_deltas = np.array([mx.delta_self(arr[i], ids) for i in range(arr.shape[0])], dtype=float)
    tost = paired_instance_tost(inst_deltas)
    return {
        "n_instances": int(arr.shape[0]),
        "overall_mean_pct": 100.0 * float(S.mean()),
        "diagonal_mean_pct": 100.0 * float(groups["self"]),
        "same_family_mean_pct": 100.0 * float(groups["family"]),
        "cross_family_mean_pct": 100.0 * float(groups["cross"]),
        "delta_self_pp": 100.0 * float(fit["dself"]),
        "delta_self_boot_ci95_pp": [100.0 * ci_self[0], 100.0 * ci_self[1]],
        "delta_family_pp": 100.0 * float(fit["dfam"]),
        "delta_family_boot_ci95_pp": [100.0 * ci_fam[0], 100.0 * ci_fam[1]],
        "perm_p": float(perm_ge / len(perm_vals)),
        "perm_ge_count": perm_ge,
        "perm_total": int(len(perm_vals)),
        "per_reader_delta_self_pp": {m: 100.0 * float(v) for m, v in zip(ids, fit["per_reader"])},
        "writer_means_pct": {m: 100.0 * float(v) for m, v in zip(ids, S.mean(axis=1))},
        "reader_means_pct": {m: 100.0 * float(v) for m, v in zip(ids, S.mean(axis=0))},
        "cell_matrix_pct": [[100.0 * float(S[i, j]) for j in range(len(ids))] for i in range(len(ids))],
        "paired_t_tost": tost,
    }


def anova_ss_decomposition(S: np.ndarray, ids: list[str] = M) -> dict[str, float]:
    """Orthogonal sequential SS partition of 36-cell matrix S into Writer, Reader, Self+Family, and Other Interaction."""
    n = len(ids)
    y = S.reshape(-1)
    ss_total = float(np.sum((y - y.mean()) ** 2))
    ss_writer = float(n * np.sum((S.mean(axis=1) - S.mean()) ** 2))
    ss_reader = float(n * np.sum((S.mean(axis=0) - S.mean()) ** 2))
    ss_inter_total = float(np.sum(mx.double_center(S) ** 2))

    # Build OLS designs for W+R, W+R+self, W+R+self+fam
    masks = mx.masks(ids)
    self_ind = masks["self"].reshape(-1).astype(float)
    fam_ind = masks["family"].reshape(-1).astype(float)
    rows_wr = []
    for w in range(n):
        for r in range(n):
            rows_wr.append([1.0] + [float(w == k) for k in range(1, n)] + [float(r == k) for k in range(1, n)])
    X_wr = np.array(rows_wr)
    X_wrs = np.column_stack([X_wr, self_ind])
    X_wrsf = np.column_stack([X_wr, self_ind, fam_ind])

    def ss_resid(X: np.ndarray) -> float:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return float(np.sum((y - X @ beta) ** 2))

    ss_res_wr = ss_resid(X_wr)
    ss_res_wrs = ss_resid(X_wrs)
    ss_res_wrsf = ss_resid(X_wrsf)
    ss_self = ss_res_wr - ss_res_wrs
    ss_fam_given_self = ss_res_wrs - ss_res_wrsf
    ss_self_plus_fam = ss_res_wr - ss_res_wrsf
    ss_other_inter = ss_res_wrsf

    denom = ss_total if ss_total > 0 else 1.0
    return {
        "ss_total": ss_total,
        "writer_pct": 100.0 * ss_writer / denom,
        "reader_pct": 100.0 * ss_reader / denom,
        "self_plus_family_pct": 100.0 * ss_self_plus_fam / denom,
        "self_pct": 100.0 * ss_self / denom,
        "family_given_self_pct": 100.0 * ss_fam_given_self / denom,
        "other_interaction_pct": 100.0 * ss_other_inter / denom,
        "additive_wr_r2_pct": 100.0 * (ss_writer + ss_reader) / denom,
        "total_interaction_pct": 100.0 * ss_inter_total / denom,
    }


def paired_bootstrap_stat(values_a: np.ndarray, values_b: np.ndarray | None = None,
                          n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """2,000-rep paired instance bootstrap for mean(A) or mean(A - B)."""
    rng = np.random.default_rng(seed)
    n = len(values_a)
    diff = values_a if values_b is None else (values_a - values_b)
    est = float(np.mean(diff))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = float(np.mean(diff[idx]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"estimate_pp": 100.0 * est, "ci95_pp": [100.0 * float(lo), 100.0 * float(hi)]}


# ---- Section 1: Confirmatory E4 & Sensitivity Suite ---------------------------------------------
def run_isolated_r_glmm(e4_glmm_csv: Path, e9_glmm_df: pd.DataFrame) -> dict[str, Any]:
    """Run glmm.R E4 and E9 inside an isolated temporary IDIOLECTS_RESULTS directory."""
    if RSCRIPT_BIN is None:
        raise RuntimeError("Could not find Rscript. Set RSCRIPT_BIN to the executable path.")
    with tempfile.TemporaryDirectory(prefix="diag_glmm_") as tmp:
        tmp_res = Path(tmp)
        (tmp_res / "E4").mkdir(parents=True)
        (tmp_res / "E9").mkdir(parents=True)
        (tmp_res / "cells").mkdir(parents=True)
        os.symlink(e4_glmm_csv, tmp_res / "E4" / "glmm_input.csv")
        e9_glmm_df.to_csv(tmp_res / "E9" / "glmm_input.csv", index=False)

        env = dict(os.environ, IDIOLECTS_RESULTS=str(tmp_res))
        r_e4 = subprocess.run(
            [str(RSCRIPT_BIN), str(ROOT / "analysis" / "glmm.R"), "E4"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
        )
        r_e9 = subprocess.run(
            [str(RSCRIPT_BIN), str(ROOT / "analysis" / "glmm.R"), "E9"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
        )

        # Also run a clean inline R fit for LME n=300 (incl. 18 _abs) base + crossed random effects
        r_lme300 = subprocess.run(
            [str(RSCRIPT_BIN), "-", str(e4_glmm_csv)],
            input="""
            suppressPackageStartupMessages({ library(lme4); library(data.table) })
            args <- commandArgs(trailingOnly=TRUE)
            D <- fread(args[1])[condition == "default" & budget == "medium" & task == "longmemeval"]
            D[, `:=`(writer=factor(writer), reader=factor(reader), instance_id=factor(instance_id),
                     iw=factor(paste(instance_id, writer, sep=":")), ir=factor(paste(instance_id, reader, sep=":")))]
            options(contrasts=c("contr.sum", "contr.poly"))
            m_base <- glmer(success ~ self + same_family + writer + reader + (1 | instance_id),
                            data=D, family=binomial, control=glmerControl(optimizer="bobyqa", optCtrl=list(maxfun=2e5)))
            m_cross <- glmer(success ~ self + same_family + writer + reader + (1 | instance_id) + (1 | iw) + (1 | ir),
                             data=D, family=binomial, control=glmerControl(optimizer="bobyqa", optCtrl=list(maxfun=2e5)))
            out <- rbindlist(list(
              data.table(model="lme300_base", n_rows=nrow(D), n_inst=uniqueN(D$instance_id),
                         beta_self=fixef(m_base)["self"], se_self=sqrt(diag(vcov(m_base)))["self"],
                         p_one_sided=pnorm(fixef(m_base)["self"]/sqrt(diag(vcov(m_base)))["self"], lower.tail=FALSE),
                         singular=isSingular(m_base), conv_msgs=length(m_base@optinfo$conv$lme4$messages)),
              data.table(model="lme300_crossed", n_rows=nrow(D), n_inst=uniqueN(D$instance_id),
                         beta_self=fixef(m_cross)["self"], se_self=sqrt(diag(vcov(m_cross)))["self"],
                         p_one_sided=pnorm(fixef(m_cross)["self"]/sqrt(diag(vcov(m_cross)))["self"], lower.tail=FALSE),
                         singular=isSingular(m_cross), conv_msgs=length(m_cross@optinfo$conv$lme4$messages))
            ))
            cat(paste(capture.output(write.csv(out, row.names=FALSE)), collapse="\\n"))
            """,
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )

        crossed_df = pd.read_csv(tmp_res / "E4" / "crossed_effects_sensitivity.csv")
        e9_iw_df = pd.read_csv(tmp_res / "E9" / "kfr_hall_iw_sensitivity.csv")
        t09_df = pd.read_csv(tmp_res / "cells" / "T09.csv")
        t12_df = pd.read_csv(tmp_res / "cells" / "T12.csv")
        t18_df = pd.read_csv(tmp_res / "cells" / "T18.csv")
        eq_df = pd.read_csv(tmp_res / "E4" / "equivalence.csv")
        ep_df = pd.read_csv(tmp_res / "E4" / "episode_sensitivity.csv")
        from io import StringIO
        lme300_df = pd.read_csv(StringIO(r_lme300.stdout))

        # Check stdout/stderr for fallback messages
        e4_msg = (r_e4.stdout + "\n" + r_e4.stderr).strip()
        e9_msg = (r_e9.stdout + "\n" + r_e9.stderr).strip()
        if "glmmTMB" in e4_msg or "glmmTMB" in e9_msg:
            raise RuntimeError(f"Unexpected glmmTMB fallback during R test: E4={e4_msg}, E9={e9_msg}")

        return {
            "crossed_df": crossed_df,
            "e9_iw_df": e9_iw_df,
            "t09_df": t09_df,
            "t12_df": t12_df,
            "t18_df": t18_df,
            "eq_df": eq_df,
            "ep_df": ep_df,
            "lme300_df": lme300_df,
            "r_stdout_e4": r_e4.stdout.strip(),
            "r_stderr_e4": r_e4.stderr.strip(),
            "r_stdout_e9": r_e9.stdout.strip(),
            "r_stderr_e9": r_e9.stderr.strip(),
        }


def compute_msq_chain_clustering(df_msq: pd.DataFrame, msq_eligible: dict[str, dict]) -> dict[str, Any]:
    """Compute MuSiQue final-2-hop (274) and final-1-hop (229) CR1 SEs, t-intervals, and cluster bootstrap."""
    insts, arr = mx.cube(df_msq, "success", M)
    if not np.isfinite(arr).all():
        raise ValueError("MSQ chain clustering requires a complete writer-reader matrix for every instance")
    n_inst = len(insts)
    n_obs = arr.size
    full_row_rank = 1 + (len(M) - 1) + (len(M) - 1) + 2  # intercept, writer, reader, self, family
    deltas = np.array([mx.delta_self(arr[i], M) for i in range(n_inst)], dtype=float)
    est = float(np.mean(deltas))

    # Parse IDs and verify against E1 raw question_decomposition
    final_2_hop = []
    final_1_hop = []
    source_splits = []
    hops_list = []
    for iid in insts:
        parts = iid.split("__", 1)[1].split("_")
        final_2_hop.append("__".join(parts[-2:]))
        final_1_hop.append(parts[-1])
        meta_raw = msq_eligible[iid]["meta"]
        assert len(parts) == len(meta_raw["raw"]["question_decomposition"]), f"Hop mismatch for {iid}"
        hops_list.append(int(meta_raw["hops"]))
        source_splits.append(meta_raw.get("source_split", "dev"))

    def eval_clustering(label: str, cluster_ids: list[str]) -> dict[str, Any]:
        groups: dict[str, list[int]] = {}
        for idx, cid in enumerate(cluster_ids):
            groups.setdefault(cid, []).append(idx)
        keys = sorted(groups.keys())
        G = len(keys)
        sizes = np.array([len(groups[k]) for k in keys], dtype=int)
        totals = np.array([deltas[groups[k]].sum() for k in keys])
        means = totals / sizes

        # The full-row fit uses the same cluster scores with an additional finite-sample correction.
        scores = totals - sizes * est
        se_cr1 = float(np.sqrt((G / (G - 1)) * np.sum(scores ** 2) / (n_inst ** 2)))
        se_cr1_full = float(se_cr1 * np.sqrt((n_obs - 1) / (n_obs - full_row_rank)))

        df = G - 1
        t90 = float(stats.t.ppf(0.95, df))
        t95 = float(stats.t.ppf(0.975, df))
        p_tost_2_0 = float(max(stats.t.sf((est + 0.020) / se_cr1, df), stats.t.cdf((est - 0.020) / se_cr1, df)))
        p_tost_1_5 = float(max(stats.t.sf((est + 0.015) / se_cr1, df), stats.t.cdf((est - 0.015) / se_cr1, df)))

        # On complete matrices Δ_self is linear, so cluster totals and sizes suffice for both estimands.
        rng = np.random.default_rng(SEED)
        picks = rng.integers(0, G, size=(N_BOOT, G))
        instance_weighted = totals[picks].sum(axis=1) / sizes[picks].sum(axis=1)
        equal_cluster_weighted = means[picks].mean(axis=1)
        boot = {}
        for weighting, point, draws in [
            ("instance_weighted", est, instance_weighted),
            ("equal_cluster_weighted", means.mean(), equal_cluster_weighted),
        ]:
            lo95, lo90, hi90, hi95 = np.quantile(100.0 * draws, [0.025, 0.05, 0.95, 0.975])
            boot[f"{weighting}_estimate_pp"] = 100.0 * float(point)
            boot[f"{weighting}_boot_ci90_pp"] = [float(lo90), float(hi90)]
            boot[f"{weighting}_boot_ci95_pp"] = [float(lo95), float(hi95)]
            boot[f"{weighting}_boot_se_pp"] = 100.0 * float(draws.std(ddof=1))

        return {
            "scheme": label,
            "n_instances": n_inst,
            "n_clusters": G,
            "df": df,
            "singleton_clusters": int(np.sum(sizes == 1)),
            "multi_item_clusters": int(np.sum(sizes > 1)),
            "max_cluster_size": int(np.max(sizes)),
            "mean_cluster_size": float(np.mean(sizes)),
            "estimate_pp": 100.0 * est,
            "se_cr1_pp": 100.0 * se_cr1,
            "full_row_rank": full_row_rank,
            "se_cr1_full_row_pp": 100.0 * se_cr1_full,
            "t_ci90_pp": [100.0 * (est - t90 * se_cr1), 100.0 * (est + t90 * se_cr1)],
            "t_ci95_pp": [100.0 * (est - t95 * se_cr1), 100.0 * (est + t95 * se_cr1)],
            "p_tost_2_0pp": p_tost_2_0,
            "equiv_2_0pp": bool(p_tost_2_0 < 0.05),
            "p_tost_1_5pp": p_tost_1_5,
            "equiv_1_5pp": bool(p_tost_1_5 < 0.05),
            **boot,
        }

    return {
        "n_instances": n_inst,
        "source_splits": {k: int(v) for k, v in pd.Series(source_splits).value_counts().items()},
        "hops": {str(k): int(v) for k, v in pd.Series(hops_list).value_counts().items()},
        "unclustered": eval_clustering("unclustered_instance", insts),
        "final_2_hop": eval_clustering("final_2_hop_tuple", final_2_hop),
        "final_1_hop": eval_clustering("final_1_hop_id", final_1_hop),
    }


def compute_section1(e4_runs: pd.DataFrame, e4_glmm_csv: Path, e9_content: pd.DataFrame,
                     msq_eligible: dict[str, dict]) -> dict[str, Any]:
    """Run Section 1 confirmatory E4, sensitivity, crossed GLMM, MSQ chain clustering, and ANOVA SS."""
    e4_med = e4_runs[(e4_runs["condition"] == "default") & (e4_runs["budget"] == "medium")].copy()

    # Build cubes
    cubes: dict[str, np.ndarray] = {}
    for t in TASKS:
        sub = e4_med[e4_med["task"] == t]
        if t == "longmemeval":
            sub_prim = exp_cells.primary_lme(sub)
            _, cubes["longmemeval"] = mx.cube(sub_prim, "success", M)
            _, cubes["longmemeval_all300"] = mx.cube(sub, "success", M)
        else:
            _, cubes[t] = mx.cube(sub, "success", M)
    cubes["pooled_primary"] = np.concatenate([cubes["alfworld"], cubes["musique"], cubes["longmemeval"]], axis=0)
    cubes["pooled_all1000"] = np.concatenate([cubes["alfworld"], cubes["musique"], cubes["longmemeval_all300"]], axis=0)

    matrix_summary = {k: summarize_matrix_cube(arr) for k, arr in cubes.items()}

    # LME _abs secondary accuracy in E4
    lme_abs = e4_med[(e4_med["task"] == "longmemeval") & (e4_med["instance_id"].str.endswith("_abs"))]
    lme_abs_summary = {
        "n_instances": int(lme_abs["instance_id"].nunique()),
        "n_rows": int(len(lme_abs)),
        "mean_success_pct": 100.0 * float(lme_abs["success"].mean()),
    }

    # Build isolated E9 glmm_input.csv for R verification of both glmm.R E4 and glmm.R E9
    g4 = pd.read_csv(e4_glmm_csv)
    g4_med = g4[(g4["condition"] == "default") & (g4["budget"] == "medium")].copy()
    e9_base = e9_content[
        (e9_content["condition"] == "default|-|S|words|t0.0") & (e9_content["budget"] == "medium")
    ][["task", "instance_id", "writer", "kfr", "hall"]]
    e9_glmm_df = g4_med.merge(e9_base, on=["task", "instance_id", "writer"], how="left")
    r_out = run_isolated_r_glmm(e4_glmm_csv, e9_glmm_df)

    # MSQ sub-question chain clustering
    msq_clust = compute_msq_chain_clustering(e4_med[e4_med["task"] == "musique"], msq_eligible)

    # 36-cell ANOVA SS decomposition & cross-task rank correlations
    anova = {
        t: anova_ss_decomposition(mx.cell_means(cubes[t]))
        for t in ["alfworld", "musique", "longmemeval", "pooled_primary", "longmemeval_all300"]
    }
    w_means = {t: np.array([matrix_summary[t]["writer_means_pct"][m] for m in M]) for t in TASKS}
    r_means = {t: np.array([matrix_summary[t]["reader_means_pct"][m] for m in M]) for t in TASKS}
    rank_corrs = {"writer": {}, "reader": {}}
    for t1, t2 in [("alfworld", "musique"), ("alfworld", "longmemeval"), ("musique", "longmemeval")]:
        rw, pw = stats.spearmanr(w_means[t1], w_means[t2])
        rr, pr = stats.spearmanr(r_means[t1], r_means[t2])
        rank_corrs["writer"][f"{t1}_vs_{t2}"] = {"spearman_rho": float(rw), "p_two_sided": float(pw)}
        rank_corrs["reader"][f"{t1}_vs_{t2}"] = {"spearman_rho": float(rr), "p_two_sided": float(pr)}

    return {
        "matrices": matrix_summary,
        "lme_abs_secondary": lme_abs_summary,
        "glmm_r": {
            "t09": r_out["t09_df"].to_dict(orient="records"),
            "t12": r_out["t12_df"].to_dict(orient="records"),
            "t18": r_out["t18_df"].to_dict(orient="records"),
            "equivalence": r_out["eq_df"].to_dict(orient="records"),
            "episode_sensitivity": r_out["ep_df"].to_dict(orient="records"),
            "crossed_effects_sensitivity": r_out["crossed_df"].to_dict(orient="records"),
            "lme300_glmm": r_out["lme300_df"].to_dict(orient="records"),
            "e9_kfr_hall_iw_sensitivity": r_out["e9_iw_df"].to_dict(orient="records"),
        },
        "r_frames": {
            "crossed_df": r_out["crossed_df"],
            "e9_iw_df": r_out["e9_iw_df"],
        },
        "msq_chain_clustering": msq_clust,
        "anova_ss": anova,
        "cross_task_rank_correlations": rank_corrs,
    }


# ---- Section 2: Authorship & Familiarity vs. Utility Dissociation -------------------------------
def _load_local_tokenizers() -> dict[str, Any]:
    """Load M1..M6 tokenizers cleanly via idiolects.tokenization.tokenizer pointing to local data/tokenizers."""
    runtime_map = {m: {"local_path": str(config.DATA / "tokenizers" / m)} for m in M}
    prev_env = os.environ.get("IDIOLECTS_MODEL_RUNTIME")
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(runtime_map, tf)
        tmp_path = tf.name
    try:
        os.environ["IDIOLECTS_MODEL_RUNTIME"] = tmp_path
        os.environ["HF_HUB_OFFLINE"] = "1"
        from idiolects import tokenization as tok_mod
        tok_mod._load.cache_clear()
        return {m: serving_tokenizer(m) for m in M}
    finally:
        if prev_env is None:
            os.environ.pop("IDIOLECTS_MODEL_RUNTIME", None)
        else:
            os.environ["IDIOLECTS_MODEL_RUNTIME"] = prev_env
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline
        Path(tmp_path).unlink(missing_ok=True)


def _count_scored_tokens(tok: Any, reader: str, summary: str) -> int:
    """Reproduce surprisal.py's exact chat-template span alignment and return scored token count."""
    if isinstance(tok, NativeMistral):
        body = tok.encode(WRAP + summary, add_special_tokens=False)
        prefix = tok.encode(WRAP, add_special_tokens=False)
        ids = tok.apply_chat_template([{"role": "user", "content": WRAP + summary}])
        offsets = [i for i in range(len(ids) - len(body) + 1) if ids[i:i + len(body)] == body]
        if len(offsets) != 1:
            raise ValueError(f"M3 native alignment failed ({len(offsets)} matches)")
        common = 0
        while common < min(len(prefix), len(body)) and prefix[common] == body[common]:
            common += 1
        first = common if common == len(prefix) else common + 1
        start_pos = offsets[0] + first
        end_pos = offsets[0] + len(body)
        # Position 0 is BOS (prompt_logprobs is None); everything >= start_pos > 0 has a valid logprob.
        return sum(1 for pos in range(start_pos, end_pos) if pos > 0)

    kwargs = config.models()[reader].get("chat_kwargs") or {}
    text = tok.apply_chat_template(
        [{"role": "user", "content": WRAP + summary}],
        tokenize=False,
        add_generation_prompt=False,
        **kwargs,
    )
    location = text.find(WRAP + summary)
    if location < 0:
        raise ValueError(f"{reader}: summary missing from rendered chat template")
    start = location + len(WRAP)
    end = start + len(summary)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    return sum(1 for pos, (a, b) in enumerate(offs) if pos > 0 and a >= start and b <= end and b > a)


def _xsur_matrix_metrics(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Within-reader z-score `col` (both pooled and per-task), compute 6x6 Z, cell_fit, double-centered diag, ranks, and perm_p(-Z)."""
    d = df.copy()
    zcol_pool = f"{col}_z_pool"
    zcol_task = f"{col}_z_task"
    d[zcol_pool] = d.groupby("reader")[col].transform(lambda v: (v - v.mean()) / v.std())
    d[zcol_task] = d.groupby(["task", "reader"])[col].transform(lambda v: (v - v.mean()) / v.std())

    def eval_subset(sub: pd.DataFrame, zcol: str) -> dict[str, Any]:
        Z = sub.groupby(["writer", "reader"])[zcol].mean().unstack().reindex(index=M, columns=M).to_numpy(dtype=float)
        fit = mx.cell_fit(Z, M)
        dc = mx.double_center(Z)
        ranks = [int(pd.Series(Z[:, j], index=M).rank().loc[m]) for j, m in enumerate(M)]
        return {
            "Z_matrix": [[float(Z[i, j]) for j in range(6)] for i in range(6)],
            "row_means": {m: float(v) for m, v in zip(M, Z.mean(axis=1))},
            "double_centered_diag": {m: float(v) for m, v in zip(M, np.diag(dc))},
            "cell_fit_dself": float(fit["dself"]),
            "cell_fit_dfam": float(fit["dfam"]),
            "cell_fit_per_reader": {m: float(v) for m, v in zip(M, fit["per_reader"])},
            "own_col_ranks": {m: r for m, r in zip(M, ranks)},
            "mean_own_col_rank": float(np.mean(ranks)),
            "perm_p_neg_Z": float(mx.perm_p(-Z)),
        }

    out: dict[str, Any] = {"pooled": eval_subset(d, zcol_pool), "per_task_z": {}}
    for t in TASKS:
        sub_t = d[d["task"] == t]
        out[t] = eval_subset(sub_t, zcol_pool)
        out["per_task_z"][t] = eval_subset(sub_t, zcol_task)
    out["raw_reader_means"] = {m: float(v) for m, v in d.groupby("reader")[col].mean().reindex(M).items()}
    out["raw_writer_means"] = {m: float(v) for m, v in d.groupby("writer")[col].mean().reindex(M).items()}
    return out


def compute_section2(xsur_rows: list[dict], e4_summs: pd.DataFrame, mediation_df: pd.DataFrame,
                     e11_attr: dict, e11_mbert_cv: dict, provenance: dict[str, dict]) -> dict[str, Any]:
    """Compute E11/E12 XSUR matrices, UTF-8 byte & word-normalized sensitivity, and T23 collinearity."""
    xdf = pd.DataFrame(xsur_rows)
    x_prim = exp_cells.primary_lme(xdf).copy()

    sm = e4_summs[(e4_summs["condition"] == "default|-|S|words|t0.0") & (e4_summs["budget"] == "medium")].copy()
    sm = exp_cells.primary_lme(sm)
    sm["n_bytes"] = sm["text"].apply(lambda t: len(t.encode("utf-8")))
    sm["n_words_check"] = sm["text"].apply(textutil.count_words)

    toks = _load_local_tokenizers()
    # Compute exact scored token counts for each unique (task, instance_id, writer) x reader
    # Vectorized over unique summaries (5,892) x 6 readers = 35,352
    tok_counts: dict[tuple[str, str, str, str], int] = {}
    for row in sm.itertuples():
        key_base = (row.task, row.instance_id, row.writer)
        txt = row.text
        for r in M:
            tok_counts[(*key_base, r)] = _count_scored_tokens(toks[r], r, txt)

    merged = x_prim.merge(sm[["task", "instance_id", "writer", "n_bytes", "n_words_check"]],
                          on=["task", "instance_id", "writer"], how="inner")
    assert len(merged) == len(x_prim) == 35352, f"Unexpected primary XSUR count: {len(merged)}"
    merged["n_scored_tokens"] = [
        tok_counts[(r.task, r.instance_id, r.writer, r.reader)] for r in merged.itertuples()
    ]
    merged["total_nll"] = merged["xsur"] * merged["n_scored_tokens"]
    merged["xsur_byte"] = merged["total_nll"] / merged["n_bytes"]
    merged["xsur_word"] = merged["total_nll"] / merged["n_words_check"]

    token_metrics = _xsur_matrix_metrics(merged, "xsur")
    byte_metrics = _xsur_matrix_metrics(merged, "xsur_byte")
    word_metrics = _xsur_matrix_metrics(merged, "xsur_word")

    # Also test per-task within-reader z-scoring for byte-normalized XSUR as extra robustness check
    merged_pt = merged.copy()
    merged_pt["xsur_byte_pt_z"] = merged_pt.groupby(["task", "reader"])["xsur_byte"].transform(
        lambda v: (v - v.mean()) / v.std()
    )
    per_task_byte_perm = {}
    for t in TASKS:
        Zt = merged_pt[merged_pt["task"] == t].groupby(["writer", "reader"])["xsur_byte_pt_z"].mean().unstack().reindex(index=M, columns=M).to_numpy(float)
        per_task_byte_perm[t] = {"dself": float(mx.cell_fit(Zt, M)["dself"]), "perm_p_neg_Z": float(mx.perm_p(-Zt))}

    # T23 Collinearity diagnostics
    med_prim = exp_cells.primary_lme(mediation_df).copy()
    corr_pooled = float(med_prim["self"].corr(med_prim["dist"]))
    vif_pooled = float(1.0 / (1.0 - corr_pooled ** 2))
    collinearity_by_task = {}
    for t in TASKS:
        sub = med_prim[med_prim["task"] == t]
        r_sd = float(sub["self"].corr(sub["dist"]))
        total, _, _ = mediation_effects(sub.dropna(subset=["xsur"]))
        collinearity_by_task[t] = {
            "n_rows": int(len(sub)),
            "corr_self_dist": r_sd,
            "vif_self_dist": float(1.0 / (1.0 - r_sd ** 2)),
            "corr_self_xsur": float(sub["self"].corr(sub["xsur"])),
            "corr_dist_xsur": float(sub["dist"].corr(sub["xsur"])),
            "diag_dist_unique": [float(v) for v in sorted(sub[sub["self"] == 1]["dist"].unique())],
            "off_diag_dist_min": float(sub[sub["self"] == 0]["dist"].min()),
            "off_diag_dist_max": float(sub[sub["self"] == 0]["dist"].max()),
            "total_self_effect_pp": 100.0 * float(total),
        }

    # Load T23 cells from live results/cells/T23.csv (read-only)
    t23_df = load_csv_snapshot(config.RESULTS / "cells" / "T23.csv", provenance)
    t23_records = t23_df.to_dict(orient="records")

    return {
        "n_xsur_total_rows": int(len(xdf)),
        "n_xsur_primary_rows": int(len(merged)),
        "mean_scored_tokens_by_reader": {m: float(v) for m, v in merged.groupby("reader")["n_scored_tokens"].mean().reindex(M).items()},
        "mean_bytes_by_writer": {m: float(v) for m, v in merged.groupby("writer")["n_bytes"].mean().reindex(M).items()},
        "token_nll": token_metrics,
        "utf8_byte_nll": byte_metrics,
        "word_nll": word_metrics,
        "utf8_byte_per_task_z_check": per_task_byte_perm,
        "e11_attribution": {
            "char_ngram_by_task": e11_attr,
            "modernbert_all_tasks": e11_mbert_cv.get("reports", {}).get("cv", {}),
        },
        "t23_collinearity": {
            "pooled_corr_self_dist": corr_pooled,
            "pooled_vif": vif_pooled,
            "by_task": collinearity_by_task,
            "t23_cells": t23_records,
        },
    }


# ---- Section 3: Mechanistic Forensics of Task-Specific Writer Failures --------------------------
EXPLICIT_ANSWER_RE = re.compile(
    r"(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is|would be|appears to be|:|=)"
    r"|\banswer\s*\["
    r"|(?:therefore|thus|hence|consequently),?\s+(?:the\s+)?(?:final\s+)?answer\b)",
    re.I,
)
SEARCH_ACTION_RE = re.compile(r"^search\[(.*)\]$", re.I | re.S)
CALENDAR_DATE_RE = re.compile(
    r"\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:,?\s+\d{4})?)\b",
    re.I,
)
DATE_OR_YEAR_RE = re.compile(
    CALENDAR_DATE_RE.pattern + r"|\b(?:19|20)\d{2}\b",
    re.I,
)


def _mcnemar_exact(a_vec: np.ndarray, b_vec: np.ndarray) -> dict[str, Any]:
    """Paired McNemar exact test and 2,000-rep paired bootstrap CI for binary outcomes."""
    both_1 = int(np.sum((a_vec == 1) & (b_vec == 1)))
    a_only = int(np.sum((a_vec == 1) & (b_vec == 0)))
    b_only = int(np.sum((a_vec == 0) & (b_vec == 1)))
    both_0 = int(np.sum((a_vec == 0) & (b_vec == 0)))
    n_disc = a_only + b_only
    p_two = float(stats.binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc else 1.0
    p_less = float(stats.binomtest(a_only, n_disc, 0.5, alternative="less").pvalue) if n_disc else 1.0
    boot = paired_bootstrap_stat(a_vec.astype(float), b_vec.astype(float))
    return {
        "n": int(len(a_vec)),
        "rate_a_pct": 100.0 * float(np.mean(a_vec)),
        "rate_b_pct": 100.0 * float(np.mean(b_vec)),
        "diff_pp": boot["estimate_pp"],
        "boot_ci95_pp": boot["ci95_pp"],
        "both_pass": both_1,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "both_fail": both_0,
        "mcnemar_exact_p_two_sided": p_two,
        "mcnemar_exact_p_a_lt_b": p_less,
    }


def _msq_forensics(e3_runs: pd.DataFrame, e4_runs: pd.DataFrame, e4_summs: pd.DataFrame,
                   e7_summs: pd.DataFrame, e14_summs: pd.DataFrame, e8_df: pd.DataFrame,
                   e9_content: pd.DataFrame, msq_eligible: dict[str, dict]) -> dict[str, Any]:
    msq4 = e4_runs[(e4_runs["task"] == "musique") & (e4_runs["condition"] == "default") & (e4_runs["budget"] == "medium")].copy()
    msq4["n_search"] = msq4["transcript"].apply(
        lambda tr: sum(bool(SEARCH_ACTION_RE.match((s.get("action") or "").strip())) for s in (tr or []))
    )
    msq4["zero_search"] = (msq4["n_search"] == 0).astype(float)
    zmat = msq4.groupby(["writer", "reader"])["zero_search"].mean().unstack().reindex(index=M, columns=M) * 100.0

    # Explicit answer phrase rates across E4, E7, E14
    def ans_rates(df_s: pd.DataFrame, cond: str, budget: str) -> dict[str, Any]:
        sub = df_s[(df_s["task"] == "musique") & (df_s["condition"] == cond) & (df_s["budget"] == budget)]
        return {
            "n_per_writer": int(sub.groupby("writer").size().iloc[0]) if len(sub) else 0,
            "by_writer_pct": {
                w: 100.0 * float(sub[sub["writer"] == w]["text"].apply(lambda x: bool(EXPLICIT_ANSWER_RE.search(x))).mean())
                for w in M
            },
        }

    exp_ans_rates = {
        "E4_default_medium": ans_rates(e4_summs, "default|-|S|words|t0.0", "medium"),
        "E7_default_tight": ans_rates(e7_summs, "default|-|S|words|t0.0", "tight"),
        "E7_default_loose": ans_rates(e7_summs, "default|-|S|words|t0.0", "loose"),
        "E14_stranger_medium": ans_rates(e14_summs, "stranger|-|S|words|t0.0", "medium"),
        "E14_schema_medium": ans_rates(e14_summs, "schema|-|S|words|t0.0", "medium"),
    }

    # M1->M1 vs M1 None paired McNemar
    m1m1 = msq4[(msq4["writer"] == "M1") & (msq4["reader"] == "M1")].set_index("instance_id").sort_index()
    m1_none = e3_runs[(e3_runs["task"] == "musique") & (e3_runs["condition"] == "none") & (e3_runs["reader"] == "M1")].set_index("instance_id").loc[m1m1.index]
    mcnemar = _mcnemar_exact(m1m1["success"].to_numpy(int), m1_none["success"].to_numpy(int))

    # M1->M1 wrong immediate answers traced to M1 summary vs source prefix
    m1_sum_map = {
        r["instance_id"]: r["text"]
        for r in e4_summs[(e4_summs["task"] == "musique") & (e4_summs["writer"] == "M1") & (e4_summs["condition"] == "default|-|S|words|t0.0") & (e4_summs["budget"] == "medium")].to_dict(orient="records")
    }
    imm_wrong = m1m1[(m1m1["n_search"] == 0) & (m1m1["success"] == 0)]
    imm_right = m1m1[(m1m1["n_search"] == 0) & (m1m1["success"] == 1)]
    n_non_empty = 0
    matches = {
        mode: {"in_summary": 0, "in_prefix": 0, "in_summary_and_absent_from_prefix": 0}
        for mode in ("whole_token", "character_substring")
    }
    for iid, row in imm_wrong.iterrows():
        na = textutil.normalize_answer(str(row["answer"] or ""))
        if not na:
            continue
        n_non_empty += 1
        ns = textutil.normalize_answer(m1_sum_map[iid])
        pref = textutil.render_prefix([Step(**s) for s in msq_eligible[iid]["prefix"]])
        npref = textutil.normalize_answer(pref)
        # normalize_answer collapses whitespace, so padding enforces complete token sequences.
        for mode, in_summary, in_prefix in [
            ("whole_token", f" {na} " in f" {ns} ", f" {na} " in f" {npref} "),
            ("character_substring", na in ns, na in npref),
        ]:
            counts = matches[mode]
            counts["in_summary"] += in_summary
            counts["in_prefix"] += in_prefix
            counts["in_summary_and_absent_from_prefix"] += in_summary and not in_prefix

    # E9 KFR vs HALL by writer on MSQ
    e9_msq = e9_content[(e9_content["task"] == "musique") & (e9_content["condition"] == "default|-|S|words|t0.0") & (e9_content["budget"] == "medium")]
    kfr_hall = {
        w: {
            "n": int(len(g)),
            "kfr_pct": 100.0 * float(g["kfr"].mean()),
            "hall_pct": 100.0 * float(g["hall"].mean()),
        }
        for w, g in e9_msq.groupby("writer")
    }

    # E8 error labels by writer on MSQ
    e8_msq = e8_df[e8_df["task"] == "musique"]
    e8_by_writer = (pd.crosstab(e8_msq["writer"], e8_msq["label"], normalize="index") * 100.0).reindex(index=M).to_dict(orient="index")

    return {
        "zero_search_matrix_pct": {w: {r: float(zmat.loc[w, r]) for r in M} for w in M},
        "zero_search_writer_means_pct": {w: float(zmat.loc[w].mean()) for w in M},
        "zero_search_reader_means_pct": {r: float(zmat[r].mean()) for r in M},
        "explicit_answer_phrase_rates": exp_ans_rates,
        "m1_m1_vs_m1_none": mcnemar,
        "m1_m1_immediate_wrong_poisoning": {
            "total_zero_search": int((m1m1["n_search"] == 0).sum()),
            "zero_search_correct": int(len(imm_right)),
            "zero_search_wrong": int(len(imm_wrong)),
            "wrong_non_empty_norm_answer": n_non_empty,
            "normalized_matches": matches,
        },
        "e9_kfr_hall_by_writer": {w: kfr_hall[w] for w in M},
        "e8_error_labels_by_writer_pct": e8_by_writer,
    }


def _lme_forensics(e3_runs: pd.DataFrame, e4_runs: pd.DataFrame, e4_summs: pd.DataFrame,
                   e14_summs: pd.DataFrame, e9_content: pd.DataFrame, lme_insts: list[dict]) -> dict[str, Any]:
    qtype_map = {it["instance_id"]: it["meta"]["question_type"] for it in lme_insts}
    group_map = {it["instance_id"]: it["meta"]["group"] for it in lme_insts}

    lme4 = e4_runs[(e4_runs["task"] == "longmemeval") & (e4_runs["condition"] == "default") & (e4_runs["budget"] == "medium")].copy()
    lme4["question_type"] = lme4["instance_id"].map(qtype_map)
    lme4["group"] = lme4["instance_id"].map(group_map)
    lme4_prim = exp_cells.primary_lme(lme4)

    qtypes = sorted(lme4_prim["question_type"].unique())
    qtype_n = {qt: int(lme4_prim[lme4_prim["question_type"] == qt]["instance_id"].nunique()) for qt in qtypes}
    qtype_writer_mat = {}
    for qt in qtypes:
        sub = lme4_prim[lme4_prim["question_type"] == qt]
        by_w = {w: 100.0 * float(sub[sub["writer"] == w]["success"].mean()) for w in M}
        by_w["all_writers_mean"] = 100.0 * float(sub["success"].mean())
        by_w["m6_minus_m1_to_m5_pp"] = by_w["M6"] - float(np.mean([by_w[w] for w in M[:5]]))
        qtype_writer_mat[qt] = by_w

    # Date retention across E4 default, E14 stranger, E14 schema (primary non-_abs)
    e14_lme_prim_ids = {
        iid for iid in e14_summs[e14_summs["task"] == "longmemeval"]["instance_id"].unique()
        if not str(iid).endswith("_abs")
    }

    def date_stats(df_s: pd.DataFrame, cond: str, iids_filter: set[str] | None = None) -> dict[str, Any]:
        sub = exp_cells.primary_lme(df_s[(df_s["task"] == "longmemeval") & (df_s["condition"] == cond) & (df_s["budget"] == "medium")]).copy()
        if iids_filter is not None:
            sub = sub[sub["instance_id"].isin(iids_filter)].copy()
        sub["n_cal"] = sub["text"].apply(lambda x: len(CALENDAR_DATE_RE.findall(x)))
        sub["has_cal"] = (sub["n_cal"] > 0).astype(float)
        sub["n_any"] = sub["text"].apply(lambda x: len(DATE_OR_YEAR_RE.findall(x)))
        sub["has_any"] = (sub["n_any"] > 0).astype(float)
        return {
            "n_instances": int(sub["instance_id"].nunique()),
            "n_summaries": int(len(sub)),
            "calendar_date_mention_rate_pct": 100.0 * float(sub["has_cal"].mean()),
            "calendar_date_mean_count": float(sub["n_cal"].mean()),
            "date_or_year_mention_rate_pct": 100.0 * float(sub["has_any"].mean()),
            "date_or_year_mean_count": float(sub["n_any"].mean()),
            "by_writer": {
                w: {
                    "calendar_date_pct": 100.0 * float(sub[sub["writer"] == w]["has_cal"].mean()),
                    "calendar_date_mean": float(sub[sub["writer"] == w]["n_cal"].mean()),
                    "date_or_year_pct": 100.0 * float(sub[sub["writer"] == w]["has_any"].mean()),
                    "date_or_year_mean": float(sub[sub["writer"] == w]["n_any"].mean()),
                }
                for w in M
            },
        }

    date_retention = {
        "E4_default_all282": date_stats(e4_summs, "default|-|S|words|t0.0"),
        "E4_default_paired143": date_stats(e4_summs, "default|-|S|words|t0.0", e14_lme_prim_ids),
        "E14_stranger_paired143": date_stats(e14_summs, "stranger|-|S|words|t0.0", e14_lme_prim_ids),
        "E14_schema_paired143": date_stats(e14_summs, "schema|-|S|words|t0.0", e14_lme_prim_ids),
    }

    # M6 writer (55.44%) vs mean Full (58.92%) paired bootstrap 95% CI on primary n=282
    m6_inst = lme4_prim[lme4_prim["writer"] == "M6"].groupby("instance_id")["success"].mean().sort_index()
    full_lme = exp_cells.primary_lme(e3_runs[(e3_runs["task"] == "longmemeval") & (e3_runs["condition"] == "full")])
    full_inst = full_lme.groupby("instance_id")["success"].mean().reindex(m6_inst.index)
    m6_vs_full = paired_bootstrap_stat(m6_inst.to_numpy(float), full_inst.to_numpy(float))
    m6_vs_full["m6_writer_mean_pct"] = 100.0 * float(m6_inst.mean())
    m6_vs_full["full_mean_pct"] = 100.0 * float(full_inst.mean())
    m6_vs_full["n_instances"] = int(len(m6_inst))
    m6_vs_full["by_reader"] = {
        r: {
            "m6_writer_pct": 100.0 * float(lme4_prim[(lme4_prim["writer"] == "M6") & (lme4_prim["reader"] == r)]["success"].mean()),
            "full_pct": 100.0 * float(full_lme[full_lme["reader"] == r]["success"].mean()),
        }
        for r in M
    }

    # E9 LME KFR primary (n=282) vs raw (n=300) T17 fix verification
    e9_lme_raw = e9_content[(e9_content["task"] == "longmemeval") & (e9_content["condition"] == "default|-|S|words|t0.0") & (e9_content["budget"] == "medium")].copy()
    e9_lme_prim = exp_cells.primary_lme(e9_lme_raw)
    e9_lme_abs = e9_lme_raw[e9_lme_raw["instance_id"].str.endswith("_abs")]
    t17_comp = {}
    for w in M:
        gp = e9_lme_prim[e9_lme_prim["writer"] == w]
        gr = e9_lme_raw[e9_lme_raw["writer"] == w]
        t17_comp[w] = {
            "n_primary_rows": int(len(gp)),
            "n_primary_kfr_valid": int(gp["kfr"].notna().sum()),
            "n_primary_hall_valid": int(gp["hall"].notna().sum()),
            "primary_kfr_pct": 100.0 * float(gp["kfr"].mean()),
            "primary_hall_pct": 100.0 * float(gp["hall"].mean()),
            "n_raw_rows": int(len(gr)),
            "n_raw_kfr_valid": int(gr["kfr"].notna().sum()),
            "raw_kfr_pct": 100.0 * float(gr["kfr"].mean()),
            "raw_hall_pct": 100.0 * float(gr["hall"].mean()),
            "kfr_shift_pp": 100.0 * float(gp["kfr"].mean() - gr["kfr"].mean()),
        }

    return {
        "question_type_n": qtype_n,
        "question_type_writer_success_pct": qtype_writer_mat,
        "date_retention": date_retention,
        "m6_writer_vs_full": m6_vs_full,
        "e9_lme_t17_primary_vs_raw": {
            "by_writer": t17_comp,
            "n_abs_rows_in_e9": int(len(e9_lme_abs)),
            "n_abs_rows_with_nonnull_kfr_zero": int(e9_lme_abs["kfr"].notna().sum()),
            "n_primary_hall_na_rows": int(e9_lme_prim["hall"].isna().sum()),
        },
    }


# ---- Relaxed ALFWorld q3 parser sensitivity -----------------------------------------------------
_PLURAL_MAP = {
    "cabinets": "cabinet", "drawers": "drawer", "countertops": "countertop",
    "shelves": "shelf", "shelfs": "shelf", "desks": "desk", "tables": "table",
    "sidetables": "sidetable", "coffeetables": "coffeetable", "diningtables": "diningtable",
    "fridges": "fridge", "microwaves": "microwave", "stoves": "stove", "stoveburners": "stoveburner",
    "garbagecans": "garbagecan", "sinks": "sink", "sinkbasins": "sinkbasin",
    "dressers": "dresser", "sofas": "sofa", "armchairs": "armchair", "beds": "bed",
    "carts": "cart", "ottomans": "ottoman", "safes": "safe", "toasters": "toaster",
    "laundryhampers": "laundryhamper", "bathtubs": "bathtub", "bathtubbasins": "bathtubbasin",
    "toilets": "toilet", "tvstands": "tvstand",
}
_RANGE_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s*\(?\s*(\d+)\s*(?:-|–|—|to|through|thru)\s*(\d+)\s*\)?", re.I)
_ENUM_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s*\(?\s*((?:\d+\s*,\s*)+(?:and\s+)?\d+|\d+\s+and\s+\d+)\s*\)?", re.I)


def _singular_recep(word: str) -> str:
    w = word.lower().strip()
    if w in _PLURAL_MAP:
        return _PLURAL_MAP[w]
    if w.endswith("shelves"):
        return w[:-3] + "f"
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return w


def expand_q3_relaxed(text: str) -> list[str]:
    """Expand plural/range expressions like 'cabinets 1 through 6' or 'drawers (1-4)' into individual items."""
    s = re.sub(r"\(\s*(\d+(?:\s*[-–—,]\s*\d+|\s*(?:to|through|thru|and)\s*\d+)*)\s*\)", r" \1 ", text or "")

    def rep_range(m: re.Match) -> str:
        noun = _singular_recep(m.group(1))
        a, b = int(m.group(2)), int(m.group(3))
        if 0 <= a <= b and (b - a) <= 40:
            return ", ".join(f"{noun} {i}" for i in range(a, b + 1))
        return m.group(0)

    def rep_enum(m: re.Match) -> str:
        noun = _singular_recep(m.group(1))
        nums = re.findall(r"\d+", m.group(2))
        if nums and len(nums) <= 40:
            return ", ".join(f"{noun} {n}" for n in nums)
        return m.group(0)

    s = _RANGE_RE.sub(rep_range, s)
    s = _ENUM_RE.sub(rep_enum, s)
    out = []
    for item in textutil.split_list(s):
        m = re.match(r"^([a-z]+)\s+(\d+)$", item.strip(), re.I)
        out.append(f"{_singular_recep(m.group(1))} {m.group(2)}" if m else item.strip())
    return out


def _alf_forensics(e3_runs: pd.DataFrame, e4_runs: pd.DataFrame, e5_runs: pd.DataFrame,
                   e9_content: pd.DataFrame, alf_episodes: list[dict]) -> dict[str, Any]:
    alf4 = e4_runs[(e4_runs["task"] == "alfworld") & (e4_runs["condition"] == "default") & (e4_runs["budget"] == "medium")].copy()
    e5_alf = e5_runs[(e5_runs["task"] == "alfworld") & (e5_runs["condition"] == "probe") & (e5_runs["budget"] == "medium")].copy()
    for qi in range(4):
        e5_alf[f"q{qi+1}"] = e5_alf["probe_correct"].apply(lambda v: int(v[qi]))

    # A game can have episodes from several source protocols with different searched receptacles.
    ep_by_gid = {}
    for ep in alf_episodes:
        if ep["protocol_hash"] != ALF_SOURCE_PROTOCOL:
            continue
        gf = ep["instance_id"]
        if "json_2.1.1" in gf:
            gid = gf[gf.index("json_2.1.1"):].replace("/game.tw-pddl", "").replace("/", "__")
            if gid in ep_by_gid:
                raise ValueError(f"Duplicate ALFWorld episode for {gid} in protocol {ALF_SOURCE_PROTOCOL}")
            ep_by_gid[gid] = ep

    gold_searched = {}
    for iid in e5_alf["instance_id"].unique():
        gid, cut_s = iid.rsplit("-c", 1)
        gid = gid.replace("alf-", "", 1)
        ep = ep_by_gid[gid]
        frac = 0.3333 if cut_s == "1" else 0.6667
        cut = int(len(ep["steps"]) * Fraction(frac).limit_denominator(3))
        st = parse_state([Step(**s) for s in ep["steps"][:cut]], "")
        gold_searched[iid] = st["searched"]

    # Verify 100% exact reproduction of original q3 first
    repro = [
        score_probe("set", r.meta["answers"][2], gold_searched[r.instance_id]) == r.probe_correct[2]
        for r in e5_alf.itertuples()
    ]
    n_exact = sum(repro)
    if not (n_exact == len(repro) == 10_800):
        raise AssertionError(f"ALFWorld q3 matched {n_exact:,}/{len(repro):,} stored flags, expected 10,800/10,800")

    e5_alf["q3_relaxed"] = [
        int(textutil.set_f1(expand_q3_relaxed(r.meta["answers"][2]), gold_searched[r.instance_id]) >= 0.5)
        for r in e5_alf.itertuples()
    ]
    e5_alf["pacc_relaxed"] = (e5_alf["q1"] + e5_alf["q2"] + e5_alf["q3_relaxed"] + e5_alf["q4"]) / 4.0

    # Execution vs PACC by writer
    e9_alf = e9_content[(e9_content["task"] == "alfworld") & (e9_content["condition"] == "default|-|S|words|t0.0") & (e9_content["budget"] == "medium")]
    by_writer = {}
    exec_vec, pacc_vec, pacc_rel_vec = [], [], []
    for w in M:
        ex_w = 100.0 * float(alf4[alf4["writer"] == w]["success"].mean())
        p_sub = e5_alf[e5_alf["writer"] == w]
        k_sub = e9_alf[e9_alf["writer"] == w]
        p_w = 100.0 * float(p_sub["success"].mean())
        pr_w = 100.0 * float(p_sub["pacc_relaxed"].mean())
        exec_vec.append(ex_w)
        pacc_vec.append(p_w)
        pacc_rel_vec.append(pr_w)
        by_writer[w] = {
            "exec_success_pct": ex_w,
            "pacc_pct": p_w,
            "pacc_relaxed_q3_pct": pr_w,
            "q1_held_pct": 100.0 * float(p_sub["q1"].mean()),
            "q2_last_seen_pct": 100.0 * float(p_sub["q2"].mean()),
            "q3_searched_orig_pct": 100.0 * float(p_sub["q3"].mean()),
            "q3_searched_relaxed_pct": 100.0 * float(p_sub["q3_relaxed"].mean()),
            "q4_xform_yesno_pct": 100.0 * float(p_sub["q4"].mean()),
            "kfr_pct": 100.0 * float(k_sub["kfr"].mean()),
            "hall_pct": 100.0 * float(k_sub["hall"].mean()),
        }

    rho_orig, p_orig = stats.spearmanr(exec_vec, pacc_vec)
    rho_rel, p_rel = stats.spearmanr(exec_vec, pacc_rel_vec)

    _, arr_pacc_orig = mx.cube(e5_alf, "success", M)
    _, arr_pacc_rel = mx.cube(e5_alf, "pacc_relaxed", M)
    st_orig = summarize_matrix_cube(arr_pacc_orig, M)
    st_rel = summarize_matrix_cube(arr_pacc_rel, M)

    # Full - None headroom & non-floor diagnostic Delta_self
    e3_alf = e3_runs[e3_runs["task"] == "alfworld"]
    none_r = e3_alf[e3_alf["condition"] == "none"].groupby("reader")["success"].mean().reindex(M) * 100.0
    full_r = e3_alf[e3_alf["condition"] == "full"].groupby("reader")["success"].mean().reindex(M) * 100.0
    headroom_by_reader = {
        r: {"none_pct": float(none_r[r]), "full_pct": float(full_r[r]), "headroom_pp": float(full_r[r] - none_r[r])}
        for r in M
    }

    # Submatrix & non-floor instance diagnostics
    m126 = ["M1", "M2", "M6"]
    _, arr_m126 = mx.cube(alf4[alf4["writer"].isin(m126) & alf4["reader"].isin(m126)], "success", m126)
    no_m5 = [m for m in M if m != "M5"]
    _, arr_nom5 = mx.cube(alf4[alf4["writer"].isin(no_m5) & alf4["reader"].isin(no_m5)], "success", no_m5)

    # Instances where mean(Full across readers) != mean(None across readers) and where Full > None
    none_inst = e3_alf[e3_alf["condition"] == "none"].groupby("instance_id")["success"].mean()
    full_inst = e3_alf[e3_alf["condition"] == "full"].groupby("instance_id")["success"].mean()
    diff_inst_ids = sorted(none_inst.index[full_inst.reindex(none_inst.index) != none_inst].tolist())
    gt_inst_ids = sorted(none_inst.index[full_inst.reindex(none_inst.index) > none_inst].tolist())
    _, arr_full_ne_none = mx.cube(alf4[alf4["instance_id"].isin(diff_inst_ids)], "success", M)
    _, arr_full_gt_none = mx.cube(alf4[alf4["instance_id"].isin(gt_inst_ids)], "success", M)

    # Per-cell Full != None on (instance_id, reader)
    none_ir = e3_alf[e3_alf["condition"] == "none"].set_index(["instance_id", "reader"])["success"]
    full_ir = e3_alf[e3_alf["condition"] == "full"].set_index(["instance_id", "reader"])["success"]
    alf4_ir = alf4.set_index(["instance_id", "reader"], drop=False)
    alf4_ir["full_ne_none"] = (full_ir.reindex(alf4_ir.index).to_numpy() != none_ir.reindex(alf4_ir.index).to_numpy())
    alf4_ir["full_gt_none"] = (full_ir.reindex(alf4_ir.index).to_numpy() > none_ir.reindex(alf4_ir.index).to_numpy())

    return {
        "by_writer": by_writer,
        "exec_vs_pacc_spearman": {
            "original": {"rho": float(rho_orig), "p_two_sided": float(p_orig)},
            "relaxed_q3": {"rho": float(rho_rel), "p_two_sided": float(p_rel)},
        },
        "q3_source_protocol_hash": ALF_SOURCE_PROTOCOL,
        "q3_exact_reproduced_runs": int(n_exact),
        "q3_total_runs": int(len(repro)),
        "q3_orig_pct": 100.0 * float(e5_alf["q3"].mean()),
        "q3_relaxed_pct": 100.0 * float(e5_alf["q3_relaxed"].mean()),
        "pacc_orig_matrix": st_orig,
        "pacc_relaxed_matrix": st_rel,
        "headroom_by_reader": headroom_by_reader,
        "non_floor_diagnostics": {
            "submatrix_M1_M2_M6": summarize_matrix_cube(arr_m126, m126),
            "submatrix_excl_M5": summarize_matrix_cube(arr_nom5, no_m5),
            "instances_full_ne_none": summarize_matrix_cube(arr_full_ne_none, M),
            "instances_full_gt_none": summarize_matrix_cube(arr_full_gt_none, M),
            "cell_level_full_ne_none_share_pct": 100.0 * float(alf4_ir["full_ne_none"].mean()),
            "cell_level_full_ne_none_self_vs_off_pp": 100.0 * float(
                alf4_ir[alf4_ir["full_ne_none"] & (alf4_ir["writer"] == alf4_ir["reader"])]["success"].mean()
                - alf4_ir[alf4_ir["full_ne_none"] & (alf4_ir["writer"] != alf4_ir["reader"])]["success"].mean()
            ),
            "cell_level_full_gt_none_share_pct": 100.0 * float(alf4_ir["full_gt_none"].mean()),
        },
    }


# ---- Section 4: Version Drift 2x2 DiD (E15) -----------------------------------------------------
def _did_from_arr(arr: np.ndarray) -> dict[str, Any]:
    """Estimate both signed version contrasts on the same paired instance bootstrap draws."""
    def stats_fn(S: np.ndarray) -> np.ndarray:
        oo, on = S[0, 0], S[0, 1]
        no, nn = S[1, 0], S[1, 1]
        naive = on - nn
        writer_eff = 0.5 * ((no - oo) + (nn - on))
        reader_eff = 0.5 * ((on - oo) + (nn - no))
        compat = 0.5 * ((oo + nn) - (on + no))
        upgrade_penalty = -2.0 * compat  # (on - nn) - (oo - no)
        return np.array([oo, no, on, nn, naive, writer_eff, reader_eff, compat, upgrade_penalty], dtype=float)

    S0 = mx.cell_means(arr)
    obs = stats_fn(S0)
    rng = np.random.default_rng(SEED)
    n = arr.shape[0]
    boots = np.empty((N_BOOT, len(obs)), dtype=float)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        boots[b] = stats_fn(np.nanmean(arr[idx], axis=0))
    lo = np.quantile(boots, 0.025, axis=0)
    hi = np.quantile(boots, 0.975, axis=0)
    names = ["OO", "NO", "ON", "NN", "naive_ON_minus_NN", "writer_new_minus_old",
             "reader_new_minus_old", "compat_delta_self_pp", "upgrade_penalty_did_pp"]
    out = {"n_instances": int(n)}
    for i, nm in enumerate(names):
        out[nm] = {
            "estimate_pct_or_pp": 100.0 * float(obs[i]),
            "ci95": [100.0 * float(lo[i]), 100.0 * float(hi[i])],
        }
    return out


def compute_section4(e15_runs: pd.DataFrame) -> dict[str, Any]:
    """Compute full 2x2 DiD decomposition for Qwen (X2->M1) and Mistral (X3->M3) across tasks + pooled."""
    e15_med = e15_runs[(e15_runs["condition"] == "default") & (e15_runs["budget"] == "medium")].copy()
    pairs = [("Qwen", ["X2", "M1"]), ("Mistral", ["X3", "M3"])]
    out: dict[str, Any] = {
        "sign_conventions": {
            "compat_delta_self_pp": "0.5 * (OO + NN - ON - NO)",
            "upgrade_penalty_did_pp": "(ON - NN) - (OO - NO) = -2 * compat_delta_self_pp",
        },
        "primary": {},
        "all_150_sensitivity": {},
    }
    for fam, ids in pairs:
        out["primary"][fam] = {}
        out["all_150_sensitivity"][fam] = {}
        arrs_prim = []
        arrs_all = []
        for t in TASKS:
            d_all = e15_med[e15_med["task"] == t]
            d_prim = exp_cells.primary_lme(d_all)
            _, a_prim = mx.cube(d_prim, "success", ids)
            _, a_all = mx.cube(d_all, "success", ids)
            arrs_prim.append(a_prim)
            arrs_all.append(a_all)
            out["primary"][fam][t] = _did_from_arr(a_prim)
            out["all_150_sensitivity"][fam][t] = _did_from_arr(a_all)
        out["primary"][fam]["pooled"] = _did_from_arr(np.concatenate(arrs_prim, axis=0))
        out["all_150_sensitivity"][fam]["pooled"] = _did_from_arr(np.concatenate(arrs_all, axis=0))
    return out


# ---- Section 5: Paraphrase Content Gate (E9/E10) & Live Interim Progress ------------------------
def compute_section5(e9_content: pd.DataFrame, e10_runs: pd.DataFrame, e10_summs: pd.DataFrame,
                     e7_runs: pd.DataFrame, e7_summs: pd.DataFrame, e14_summs: pd.DataFrame) -> dict[str, Any]:
    """Compute paired E9/E10 paraphrase KFR/HALL gates plus explicit PRELIMINARY live progress snapshot."""
    e9_prim = exp_cells.primary_lme(e9_content).copy()
    gate_rows = []
    for t in TASKS:
        d0 = e9_prim[(e9_prim["task"] == t) & (e9_prim["condition"] == "default|-|S|words|t0.0") & (e9_prim["budget"] == "medium")]
        for para, scond in [("P1", "default|P1|S|words|t0.0"), ("P2", "default|P2|S|words|t0.0")]:
            dp = e9_prim[(e9_prim["task"] == t) & (e9_prim["condition"] == scond) & (e9_prim["budget"] == "medium")]
            m = d0.merge(dp, on=["task", "instance_id", "writer", "budget"], suffixes=("_orig", "_para"),
                         validate="one_to_one")
            n_inst = int(m["instance_id"].nunique())
            expected_inst = 143 if t == "longmemeval" else 150
            kfr = m[["kfr_orig", "kfr_para"]].dropna()
            hall = m[["hall_orig", "hall_para"]].dropna()
            kfr_delta = 100.0 * float((kfr["kfr_para"] - kfr["kfr_orig"]).mean())
            complete = (n_inst == expected_inst) and (len(m) == expected_inst * 6)
            gate_rows.append({
                "task": t,
                "paraphraser": para,
                "complete_n150": bool(complete),
                "paired_instances": n_inst,
                "expected_primary_instances": expected_inst,
                "paired_summaries": int(len(m)),
                "n_kfr_pairs": int(len(kfr)),
                "kfr_orig_pct": 100.0 * float(kfr["kfr_orig"].mean()),
                "kfr_para_pct": 100.0 * float(kfr["kfr_para"].mean()),
                "kfr_delta_pp": kfr_delta,
                "kfr_gate_pass_pm3pp": bool(abs(kfr_delta) <= 3.0 + 1e-9),
                "n_hall_pairs": int(len(hall)),
                "hall_orig_pct": 100.0 * float(hall["hall_orig"].mean()),
                "hall_para_pct": 100.0 * float(hall["hall_para"].mean()),
                "hall_delta_pp": 100.0 * float((hall["hall_para"] - hall["hall_orig"]).mean()),
            })

    # Live preliminary / incomplete progress snapshot
    def _progress_status(n_rows: int, n_judged: int, target_rows: int) -> str:
        if n_judged == target_rows:
            return "COMPLETE_JUDGED"
        if n_rows == target_rows and n_judged == 0:
            return "AWAITING_JUDGE"
        return "PRELIMINARY_INCOMPLETE"

    e10_prog = []
    if len(e10_runs):
        e10_prim = exp_cells.primary_lme(e10_runs)
        for (cond, t, r), g in e10_prim.groupby(["condition", "task", "reader"]):
            target_inst = 143 if t == "longmemeval" else 150
            target_rows = target_inst * 6
            n_judged = int(g["success"].notna().sum())
            e10_prog.append({
                "exp": "E10",
                "status": _progress_status(len(g), n_judged, target_rows),
                "condition": cond,
                "task": t,
                "budget": "medium",
                "reader": r,
                "n_rows": int(len(g)),
                "n_judged": n_judged,
                "target_primary_rows": int(target_rows),
                "n_writers_present": int(g["writer"].nunique()),
                "mean_success_pct": (100.0 * float(g["success"].mean())) if n_judged > 0 else None,
            })
    e7_prog = []
    if len(e7_runs):
        e7_prim = exp_cells.primary_lme(e7_runs)
        for (cond, t, b, r), g in e7_prim.groupby(["condition", "task", "budget", "reader"]):
            target_inst = 282 if t == "longmemeval" else (400 if t == "musique" else 300)
            target_rows = target_inst * 6
            n_judged = int(g["success"].notna().sum())
            e7_prog.append({
                "exp": "E7",
                "status": _progress_status(len(g), n_judged, target_rows),
                "condition": cond,
                "task": t,
                "budget": b,
                "reader": r,
                "n_rows": int(len(g)),
                "n_judged": n_judged,
                "target_primary_rows": int(target_rows),
                "n_writers_present": int(g["writer"].nunique()),
                "mean_success_pct": (100.0 * float(g["success"].mean())) if n_judged > 0 else None,
            })

    summaries_cov = {
        "E7": e7_summs.groupby(["task", "budget"]).size().to_dict() if len(e7_summs) else {},
        "E10": e10_summs.groupby(["condition", "task"]).size().to_dict() if len(e10_summs) else {},
        "E14": e14_summs.groupby(["condition", "task"]).size().to_dict() if len(e14_summs) else {},
    }
    # Convert tuple keys to str for JSON
    summaries_cov_clean = {
        exp: {"|".join(map(str, k)): int(v) for k, v in d.items()} for exp, d in summaries_cov.items()
    }

    return {
        "paraphrase_content_gate": gate_rows,
        "preliminary_note": "Any E7 / E10 / E9 LME counts below target_primary_rows are LIVE PRELIMINARY / INCOMPLETE snapshots.",
        "e10_runs_by_reader": e10_prog,
        "e7_runs_by_reader": e7_prog,
        "summaries_coverage": summaries_cov_clean,
    }


# ---- Export Clean CSVs & Markdown Report --------------------------------------------------------
def export_csvs(diag: dict[str, Any]) -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Confirmatory & sensitivity table
    conf_rows = []
    for k, v in diag["section1"]["matrices"].items():
        t20 = v["paired_t_tost"]["tost"]["pm_2.0pp"]
        t15 = v["paired_t_tost"]["tost"]["pm_1.5pp"]
        conf_rows.append({
            "cohort": k,
            "n_instances": v["n_instances"],
            "diagonal_pct": v["diagonal_mean_pct"],
            "same_family_pct": v["same_family_mean_pct"],
            "cross_family_pct": v["cross_family_mean_pct"],
            "delta_self_pp": v["delta_self_pp"],
            "boot_ci95_low_pp": v["delta_self_boot_ci95_pp"][0],
            "boot_ci95_high_pp": v["delta_self_boot_ci95_pp"][1],
            "delta_fam_pp": v["delta_family_pp"],
            "fam_boot_ci95_low_pp": v["delta_family_boot_ci95_pp"][0],
            "fam_boot_ci95_high_pp": v["delta_family_boot_ci95_pp"][1],
            "perm_p": v["perm_p"],
            "t_se_pp": v["paired_t_tost"]["se_pp"],
            "t_ci90_low_pp": v["paired_t_tost"]["ci90_pp"][0],
            "t_ci90_high_pp_upper95": v["paired_t_tost"]["one_sided_95_upper_bound_pp"],
            "p_tost_2_0pp": t20["p_tost"],
            "equiv_2_0pp": t20["equivalent"],
            "p_tost_1_5pp": t15["p_tost"],
            "equiv_1_5pp": t15["equivalent"],
        })
    pd.DataFrame(conf_rows).to_csv(DIAG_DIR / "e4_confirmatory_sensitivity.csv", index=False)

    diag["section1"]["r_frames"]["crossed_df"].to_csv(DIAG_DIR / "e4_crossed_effects_sensitivity.csv", index=False)
    diag["section1"]["r_frames"]["e9_iw_df"].to_csv(DIAG_DIR / "e9_kfr_hall_iw_sensitivity.csv", index=False)

    mc = diag["section1"]["msq_chain_clustering"]
    pd.DataFrame([mc["unclustered"], mc["final_2_hop"], mc["final_1_hop"]]).to_csv(
        DIAG_DIR / "e4_msq_chain_clustering.csv", index=False
    )

    anova_rows = [{"cohort": k, **v} for k, v in diag["section1"]["anova_ss"].items()]
    pd.DataFrame(anova_rows).to_csv(DIAG_DIR / "e4_matrix_anova_variance.csv", index=False)

    # 2. XSUR token vs byte vs word summary
    xsur_rows = []
    for norm_name, key in [("per_token_nll", "token_nll"), ("utf8_byte_nll", "utf8_byte_nll"), ("per_word_nll", "word_nll")]:
        blk = diag["section2"][key]
        for scope in ["pooled", *TASKS]:
            sc = blk[scope]
            xsur_rows.append({
                "normalization": norm_name,
                "z_mode": "pooled_within_reader",
                "scope": scope,
                "dself_z": sc["cell_fit_dself"],
                "dfam_z": sc["cell_fit_dfam"],
                "mean_own_col_rank": sc["mean_own_col_rank"],
                "perm_p_neg_Z": sc["perm_p_neg_Z"],
                **{f"dc_diag_{m}": sc["double_centered_diag"][m] for m in M},
            })
        for t in TASKS:
            sc = blk["per_task_z"][t]
            xsur_rows.append({
                "normalization": norm_name,
                "z_mode": "per_task_within_reader",
                "scope": t,
                "dself_z": sc["cell_fit_dself"],
                "dfam_z": sc["cell_fit_dfam"],
                "mean_own_col_rank": sc["mean_own_col_rank"],
                "perm_p_neg_Z": sc["perm_p_neg_Z"],
                **{f"dc_diag_{m}": sc["double_centered_diag"][m] for m in M},
            })
    pd.DataFrame(xsur_rows).to_csv(DIAG_DIR / "e12_xsur_byte_summary.csv", index=False)

    # 3. MSQ zero search & LME qtype & ALF probes
    zmat_df = pd.DataFrame(diag["section3"]["msq"]["zero_search_matrix_pct"]).T.reindex(index=M, columns=M)
    zmat_df.to_csv(DIAG_DIR / "e4_msq_zero_search_matrix.csv")
    pd.DataFrame(diag["section3"]["lme"]["question_type_writer_success_pct"]).T.to_csv(
        DIAG_DIR / "e4_lme_qtype_writer_matrix.csv"
    )
    pd.DataFrame(diag["section3"]["alf"]["by_writer"]).T.to_csv(DIAG_DIR / "e5_alf_probes_vs_exec.csv")

    # 4. E15 Version drift DiD
    did_rows = []
    contrasts = diag["section4"]["sign_conventions"]
    for scope_key in ["primary", "all_150_sensitivity"]:
        for fam, tasks_dict in diag["section4"][scope_key].items():
            for t, d in tasks_dict.items():
                row = {"scope": scope_key, "pair": fam, "task": t, "n_instances": d["n_instances"]}
                for k in ["OO", "NO", "ON", "NN", "naive_ON_minus_NN", "writer_new_minus_old",
                          "reader_new_minus_old", *contrasts]:
                    row[k] = d[k]["estimate_pct_or_pp"]
                    row[f"{k}_ci95_low"] = d[k]["ci95"][0]
                    row[f"{k}_ci95_high"] = d[k]["ci95"][1]
                for k, formula in contrasts.items():
                    row[f"{k}_formula"] = formula
                did_rows.append(row)
    pd.DataFrame(did_rows).to_csv(DIAG_DIR / "e15_version_drift_did.csv", index=False)

    # 5. Paraphrase gate & live interim
    pd.DataFrame(diag["section5"]["paraphrase_content_gate"]).to_csv(
        DIAG_DIR / "e9_e10_paraphrase_gate.csv", index=False
    )
    prog_all = diag["section5"]["e10_runs_by_reader"] + diag["section5"]["e7_runs_by_reader"]
    pd.DataFrame(prog_all).to_csv(DIAG_DIR / "interim_progress_snapshot.csv", index=False)


def _fmt_ci(est: float, ci: list[float], dec: int = 2, signed: bool = True) -> str:
    s = "+" if signed else ""
    return f"{est:{s}.{dec}f} [{ci[0]:{s}.{dec}f}, {ci[1]:{s}.{dec}f}]"


def _fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.4f}"


def render_markdown(diag: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Machine Idiolects — Comprehensive Paper & Reviewer-Defense Diagnostics")
    add("")
    add(f"Generated: `{diag['generated_utc']}` | Script: `idiolects/scripts/compute_paper_diagnostics.py`")
    add("")

    # Section 1
    add("## Section 1 — Confirmatory E4 & Sensitivity Suite")
    add("")
    add("### 1.1 Primary matrices, registered equivalence fallback, and sensitivity analyses")
    add("")
    add("The sole registered equivalence rule is the task-level ±2.0 pp paired-instance TOST on primary Δ_self "
        "after the one-sided Holm-adjusted GLMM p ≥ 0.05. Equivalence requires TOST p < 0.05. "
        "All ±1.5 pp TOSTs, all pooled TOSTs, and TOSTs including LME abstentions are **exploratory / sensitivity**.")
    add("")
    add("| Cohort | n | Diag (%) | Same-fam (%) | Cross-fam (%) | Δ_self (pp) [95% Boot CI] | Δ_fam (pp) [95% Boot CI] | Perm p (k/720) | 90% t-CI / 95% UB (pp) | TOST ±2.0 pp (p) | TOST ±1.5 pp (p), exploratory / sensitivity |")
    add("| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | --- | --- |")
    label_map = {
        "alfworld": "T1 ALF (primary)",
        "musique": "T2 MSQ (primary)",
        "longmemeval": "T3 LME (primary, excl. _abs)",
        "pooled_primary": "Pooled (primary)",
        "longmemeval_all300": "T3 LME (all 300, incl. _abs)",
        "pooled_all1000": "Pooled (all 1000, incl. _abs)",
    }
    post_holm = {r["task"]: r for r in diag["section1"]["glmm_r"]["equivalence"]}
    for k in ["alfworld", "musique", "longmemeval", "pooled_primary", "longmemeval_all300", "pooled_all1000"]:
        v = diag["section1"]["matrices"][k]
        pt = v["paired_t_tost"]
        t20 = post_holm.get(k) if k in TASKS else pt["tost"]["pm_2.0pp"]
        result20 = "— (Holm gate closed)" if t20 is None else f"{'PASS' if t20['equivalent'] else 'FAIL'} ({t20['p_tost']:.4f})"
        if k not in TASKS:
            result20 += " exploratory / sensitivity"
        t15 = pt["tost"]["pm_1.5pp"]
        add(
            f"| {label_map[k]} | {v['n_instances']} | {v['diagonal_mean_pct']:.2f} | {v['same_family_mean_pct']:.2f} | "
            f"{v['cross_family_mean_pct']:.2f} | {_fmt_ci(v['delta_self_pp'], v['delta_self_boot_ci95_pp'])} | "
            f"{_fmt_ci(v['delta_family_pp'], v['delta_family_boot_ci95_pp'])} | {v['perm_p']:.4f} ({v['perm_ge_count']}/720) | "
            f"[{pt['ci90_pp'][0]:+.2f}, {pt['ci90_pp'][1]:+.2f}] (UB {pt['one_sided_95_upper_bound_pp']:+.2f}) | "
            f"{result20} | "
            f"{'PASS' if t15['equivalent'] else 'FAIL'} ({t15['p_tost']:.4f}) |"
        )
    add("")
    lme_abs = diag["section1"]["lme_abs_secondary"]
    add(f"- **Secondary LME `_abs` (`n={lme_abs['n_instances']}`, `{lme_abs['n_rows']}` rows):** mean success = `{lme_abs['mean_success_pct']:.2f}%` (excluded from primary confirmatory analyses per C4).")
    add("")

    add("### 1.2 Crossed Random-Effects GLMM Sensitivity (`(1 | instance_id) + (1 | iw) + (1 | ir)`)")
    add("")
    add("| Task | β_self (logit) | SE | OR [95% CI] | One-sided p | Two-sided p | SD(instance) | SD(iw) | SD(ir) |")
    add("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in diag["section1"]["glmm_r"]["crossed_effects_sensitivity"]:
        add(f"| {LBL.get(r['task'], r['task'])} | {r['beta_self']:+.4f} | {r['se_self']:.4f} | {r['or_ci']} | {r['p_one_sided']:.4f} | {r['p_two_sided']:.4f} | {r['sd_instance']:.3f} | {r['sd_iw']:.3f} | {r['sd_ir']:.3f} |")
    l3 = diag["section1"]["glmm_r"]["lme300_glmm"]
    add("")
    add("- **LME n=300 (incl. `_abs`) GLMM check:** " + "; ".join(
        f"`{r['model']}` β_self={r['beta_self']:+.4f} (SE={r['se_self']:.4f}, OR={np.exp(r['beta_self']):.3f}, one-sided p={r['p_one_sided']:.4f}, singular={r['singular']}, conv_msgs={r['conv_msgs']})"
        for r in l3
    ))
    add("")

    add("### 1.3 MuSiQue Sub-Question Chain Clustering Sensitivity")
    add("")
    mc = diag["section1"]["msq_chain_clustering"]
    add(f"- Parsed all `{mc['n_instances']}` MSQ IDs (`source_splits`: {mc['source_splits']}, `hops`: {mc['hops']}): `{mc['final_2_hop']['n_clusters']}` unique final-2-hop tuples (max cluster size {mc['final_2_hop']['max_cluster_size']}, {mc['final_2_hop']['multi_item_clusters']} multi-item clusters) and `{mc['final_1_hop']['n_clusters']}` unique final-1-hop IDs (max cluster size {mc['final_1_hop']['max_cluster_size']}, {mc['final_1_hop']['multi_item_clusters']} multi-item clusters).")
    add("")
    add(f"Both bootstraps draw whole clusters uniformly with replacement ({N_BOOT:,} draws). "
        "The instance-weighted estimate weights every sampled instance equally. The equal-cluster-weighted estimate "
        "weights each sampled cluster mean equally. CR1 intervals use the instance-weighted estimate. "
        f"The full-row CR1 correction uses model rank {mc['unclustered']['full_row_rank']}.")
    add("")
    add("| Clustering scheme | Clusters | df | CR1 SE, instance / full-row (pp) | 90% t-CI (pp) | 95% t-CI (pp) | Instance-weighted Δ_self [95% bootstrap CI] (pp) | Equal-cluster-weighted Δ_self [95% bootstrap CI] (pp) | TOST ±2.0 pp (p), sensitivity | TOST ±1.5 pp (p), sensitivity |")
    add("| --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |")
    for key in ["unclustered", "final_2_hop", "final_1_hop"]:
        c = mc[key]
        add(
            f"| {c['scheme']} | {c['n_clusters']} | {c['df']} | {c['se_cr1_pp']:.6f} / {c['se_cr1_full_row_pp']:.6f} | "
            f"[{c['t_ci90_pp'][0]:+.2f}, {c['t_ci90_pp'][1]:+.2f}] | [{c['t_ci95_pp'][0]:+.2f}, {c['t_ci95_pp'][1]:+.2f}] | "
            f"{_fmt_ci(c['instance_weighted_estimate_pp'], c['instance_weighted_boot_ci95_pp'], dec=3)} | "
            f"{_fmt_ci(c['equal_cluster_weighted_estimate_pp'], c['equal_cluster_weighted_boot_ci95_pp'], dec=3)} | "
            f"{'PASS' if c['equiv_2_0pp'] else 'FAIL'} ({c['p_tost_2_0pp']:.4f}) | "
            f"{'PASS' if c['equiv_1_5pp'] else 'FAIL'} ({c['p_tost_1_5pp']:.4f}) |"
        )
    add("")

    add("### 1.4 36-Cell Matrix Variance (ANOVA SS) Decomposition & Cross-Task Rank Correlations")
    add("")
    add("| Cohort | Writer (%) | Reader (%) | Self+Family (%) | (Self % / Fam %) | Other Interaction (%) | Additive W+R R² (%) |")
    add("| --- | ---: | ---: | ---: | --- | ---: | ---: |")
    for k in ["alfworld", "musique", "longmemeval", "pooled_primary"]:
        a = diag["section1"]["anova_ss"][k]
        add(
            f"| {label_map[k]} | {a['writer_pct']:.2f} | {a['reader_pct']:.2f} | {a['self_plus_family_pct']:.2f} | "
            f"{a['self_pct']:.2f} / {a['family_given_self_pct']:.2f} | {a['other_interaction_pct']:.2f} | {a['additive_wr_r2_pct']:.2f} |"
        )
    add("")
    rc = diag["section1"]["cross_task_rank_correlations"]
    add("- **Cross-task Writer rank Spearman correlations:** " + ", ".join(
        f"{k}: ρ = {v['spearman_rho']:+.3f} (p = {v['p_two_sided']:.3f})" for k, v in rc["writer"].items()
    ))
    add("- **Cross-task Reader rank Spearman correlations:** " + ", ".join(
        f"{k}: ρ = {v['spearman_rho']:+.3f} (p = {v['p_two_sided']:.3f})" for k, v in rc["reader"].items()
    ))
    add("")

    # Section 2
    add("## Section 2 — Authorship & Familiarity vs. Utility Dissociation (E11 + E12)")
    add("")
    s2 = diag["section2"]
    add(f"- E12 `xsur.jsonl`: `{s2['n_xsur_total_rows']}` total rows -> `{s2['n_xsur_primary_rows']}` primary rows (`_abs` excluded before within-reader z-scoring).")
    add("- **Tokenizer-invariant XSUR comparison (within-reader z-scored NLL across 35,352 primary rows):**")
    add("")
    add("| Normalization | Z-Scope | Task Scope | Δ_self (z) | Δ_fam (z) | Mean Own Col Rank | Exact Perm p (-Z) | M1..M6 Double-Centered Diagonals (z) |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for norm_lbl, key in [("Per-token NLL (original)", "token_nll"), ("NLL per UTF-8 byte", "utf8_byte_nll"), ("NLL per word", "word_nll")]:
        blk = s2[key]
        for scope in ["pooled", *TASKS]:
            sc = blk[scope]
            dc_str = ", ".join(f"{m}:{sc['double_centered_diag'][m]:+.3f}" for m in M)
            add(f"| {norm_lbl} | pooled z | {LBL.get(scope, 'Pooled')} | {sc['cell_fit_dself']:+.4f} | {sc['cell_fit_dfam']:+.4f} | {sc['mean_own_col_rank']:.2f} | {sc['perm_p_neg_Z']:.5f} | {dc_str} |")
        for t in TASKS:
            sc = blk["per_task_z"][t]
            dc_str = ", ".join(f"{m}:{sc['double_centered_diag'][m]:+.3f}" for m in M)
            add(f"| {norm_lbl} | per-task z | {LBL[t]} | {sc['cell_fit_dself']:+.4f} | {sc['cell_fit_dfam']:+.4f} | {sc['mean_own_col_rank']:.2f} | {sc['perm_p_neg_Z']:.5f} | {dc_str} |")
    add("")
    add(f"- **E11 ModernBERT 6-way attribution:** accuracy = `{100*s2['e11_attribution']['modernbert_all_tasks']['accuracy']:.2f}%` (char n-gram LR: ALF `{100*s2['e11_attribution']['char_ngram_by_task'].get('alfworld|default|-|S|words|t0.0', 0):.2f}%`, MSQ `{100*s2['e11_attribution']['char_ngram_by_task'].get('musique|default|-|S|words|t0.0', 0):.2f}%`, LME `{100*s2['e11_attribution']['char_ngram_by_task'].get('longmemeval|default|-|S|words|t0.0', 0):.2f}%`).")
    col = s2["t23_collinearity"]
    t23 = pd.DataFrame(col["t23_cells"]).pivot(index="row", columns="col", values="value")
    add("")
    add("**T23 style distance and mediation**")
    add("")
    add(f"In the pooled primary data, the correlation between self and style distance is "
        f"{col['pooled_corr_self_dist']:.4f} (VIF {col['pooled_vif']:.1f}). Their collinearity leaves wide "
        "confidence intervals for the self odds ratios after adjustment for distance.")
    add("")
    add("| Task | Diagonal distance | Off-diagonal distance range | Self OR with distance [95% CI] | Total self effect (pp) | Indirect via XSUR (pp) [95% CI] | Direct (pp) [95% CI] | Mediated (%) |")
    add("| --- | --- | --- | --- | ---: | --- | --- | ---: |")
    for t in TASKS:
        ct = col["by_task"][t]
        cells = t23.loc[LBL[t]]
        diag_dist = ", ".join(f"{v:g}" for v in ct["diag_dist_unique"])
        add(f"| {LBL[t]} | {diag_dist} | [{ct['off_diag_dist_min']:.4f}, {ct['off_diag_dist_max']:.4f}] | "
            f"{cells['β_self OR after adding d(w, r) [95% CI]']} | {ct['total_self_effect_pp']:+.4f} | "
            f"{cells['Indirect effect via XSUR (pp) [95% CI]']} | {cells['Direct effect (pp) [95% CI]']} | "
            f"{cells['Proportion mediated (%)']} |")
    add("")
    add(f"The ALF mediated proportion ({t23.at[LBL['alfworld'], 'Proportion mediated (%)']}%) is unstable "
        f"because its total-effect denominator is near zero ({col['by_task']['alfworld']['total_self_effect_pp']:+.4f} pp). "
        "Total effects and distances use `results/E12/mediation_input.csv`. The odds ratios, indirect and direct "
        "effects with intervals, and mediated proportions come from `results/cells/T23.csv`.")
    add("")

    # Section 3
    add("## Section 3 — Mechanistic Forensics of Task-Specific Writer Failures")
    add("")
    msq3 = diag["section3"]["msq"]
    add("### 3.1 T2 MSQ Premature Conjecture & Self-Poisoning")
    add("")
    add("**6×6 Zero-Search (`0 search[...]`) Rate Matrix (%):**")
    add("")
    add("| Writer \\ Reader | " + " | ".join(M) + " | Writer mean (%) |")
    add("| --- | " + " --- |" * 7)
    for w in M:
        vals = " | ".join(f"{msq3['zero_search_matrix_pct'][w][r]:.2f}" for r in M)
        add(f"| {w} | {vals} | {msq3['zero_search_writer_means_pct'][w]:.2f} |")
    add("| **Reader mean (%)** | " + " | ".join(f"{msq3['zero_search_reader_means_pct'][r]:.2f}" for r in M) + " | — |")
    add("")

    add("**Explicit Answer Phrase Rate in MSQ Summaries by Writer (%):**")
    add("")
    add("| Condition | n/writer | " + " | ".join(M) + " |")
    add("| --- | ---: | " + " --- |" * 6)
    for cond_k, d in msq3["explicit_answer_phrase_rates"].items():
        add(f"| {cond_k} | {d['n_per_writer']} | " + " | ".join(f"{d['by_writer_pct'][w]:.2f}" for w in M) + " |")
    add("")

    mc_m1 = msq3["m1_m1_vs_m1_none"]
    pois = msq3["m1_m1_immediate_wrong_poisoning"]
    add(f"- **Paired `M1→M1` vs `M1 None` (`n={mc_m1['n']}`):** `{mc_m1['rate_a_pct']:.2f}%` vs `{mc_m1['rate_b_pct']:.2f}%` (`{_fmt_ci(mc_m1['diff_pp'], mc_m1['boot_ci95_pp'])} pp`; `M1→M1` only pass = `{mc_m1['a_only_pass']}`, `None` only pass = `{mc_m1['b_only_pass']}`; McNemar exact two-sided `p = {_fmt_p(mc_m1['mcnemar_exact_p_two_sided'])}`, one-sided `p = {_fmt_p(mc_m1['mcnemar_exact_p_a_lt_b'])}`).")
    n_answers = pois["wrong_non_empty_norm_answer"]
    add(f"- Of {pois['total_zero_search']} zero-search `M1→M1` runs, {pois['zero_search_correct']} were correct "
        f"and {pois['zero_search_wrong']} were wrong. The trace below uses all {n_answers} non-empty normalized "
        "wrong answers and applies the same matching rule to the summary and source prefix.")
    add("")
    add("| Normalized matching rule | Answer in M1 summary | Answer in summary and absent from source prefix |")
    add("| --- | ---: | ---: |")
    for mode, label in [("whole_token", "Whole-token boundary"), ("character_substring", "Character-substring")]:
        counts = pois["normalized_matches"][mode]
        add(f"| {label} | {counts['in_summary']}/{n_answers} | {counts['in_summary_and_absent_from_prefix']}/{n_answers} |")
    add("")
    add("- **MSQ E9 KFR vs HALL by writer:** " + "; ".join(
        f"{w}: KFR={v['kfr_pct']:.2f}%, HALL={v['hall_pct']:.2f}%" for w, v in msq3["e9_kfr_hall_by_writer"].items()
    ))
    add("")

    lme3 = diag["section3"]["lme"]
    add("### 3.2 T3 LME Temporal & Detail Retention")
    add("")
    add("**Per-`question_type` Writer Success Matrix (Primary n=282, %):**")
    add("")
    add("| Question Type | n | " + " | ".join(M) + " | Mean (%) | M6 − mean(M1..M5) (pp) |")
    add("| --- | ---: | " + " --- |" * 8)
    for qt, row in lme3["question_type_writer_success_pct"].items():
        add(
            f"| {qt} | {lme3['question_type_n'][qt]} | "
            + " | ".join(f"{row[w]:.2f}" for w in M)
            + f" | {row['all_writers_mean']:.2f} | {row['m6_minus_m1_to_m5_pp']:+.2f} |"
        )
    add("")

    add("**Summary Date-Mention Rate & Mean Count (Calendar Date / Any Date-or-Year):**")
    add("")
    add("| Cohort | n_inst | Cal-Date Rate (%) | Cal-Date Mean | Date/Year Rate (%) | Date/Year Mean | M6 Cal-Date (%) | M1–M5 Cal-Date Mean (%) |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ck in ["E4_default_all282", "E4_default_paired143", "E14_stranger_paired143", "E14_schema_paired143"]:
        d = lme3["date_retention"][ck]
        m15 = np.mean([d["by_writer"][w]["calendar_date_pct"] for w in M[:5]])
        add(
            f"| {ck} | {d['n_instances']} | {d['calendar_date_mention_rate_pct']:.2f} | {d['calendar_date_mean_count']:.2f} | "
            f"{d['date_or_year_mention_rate_pct']:.2f} | {d['date_or_year_mean_count']:.2f} | "
            f"{d['by_writer']['M6']['calendar_date_pct']:.2f} | {m15:.2f} |"
        )
    add("")

    m6f = lme3["m6_writer_vs_full"]
    add(f"- **`M6` writer vs mean `Full` (`n={m6f['n_instances']}`):** `M6` = `{m6f['m6_writer_mean_pct']:.2f}%` vs `Full` = `{m6f['full_mean_pct']:.2f}%` -> diff = `{_fmt_ci(m6f['estimate_pp'], m6f['ci95_pp'])} pp`.")
    t17v = lme3["e9_lme_t17_primary_vs_raw"]
    add(f"- **`T17` primary (`n=282`) vs raw (`n=300`) E9 LME KFR check:** E9 `content.jsonl` has `{t17v['n_abs_rows_in_e9']}` `_abs` rows of which `{t17v['n_abs_rows_with_nonnull_kfr_zero']}` (`6` instances × `6` writers) carry non-null `kfr = 0.0` (while `primary` excludes all `_abs` and has `{t17v['n_primary_hall_na_rows']}` `hall=NA` rows on M1 C23b fallback):")
    add("  - " + "; ".join(
        f"{w}: primary KFR={v['primary_kfr_pct']:.2f}% (n={v['n_primary_kfr_valid']}) vs raw KFR={v['raw_kfr_pct']:.2f}% (n={v['n_raw_kfr_valid']}, shift {v['kfr_shift_pp']:+.2f} pp)"
        for w, v in t17v["by_writer"].items()
    ))
    add("")
    add("**E9 KFR and HALL coefficients on complete cases**")
    add("")
    add("Both models include an instance random intercept and use the same rows with observed KFR and HALL. "
        "The summary-clustered model adds `(1|iw)`, a random intercept shared by readers of the same instance–writer summary.")
    add("")
    add("| Task | Model | `beta_kfr` | `se_kfr` | `beta_hall` | `se_hall` |")
    add("| --- | --- | ---: | ---: | ---: | ---: |")
    iw_models = diag["section1"]["glmm_r"]["e9_kfr_hall_iw_sensitivity"]
    for r in iw_models:
        for model, prefix in [("Naive", "naive_"), (r"With `(1\|iw)`", "")]:
            add(f"| {LBL[r['task']]} | {model} | {r[prefix + 'beta_kfr']:+.4f} | {r[prefix + 'se_kfr']:.4f} | "
                f"{r[prefix + 'beta_hall']:+.4f} | {r[prefix + 'se_hall']:.4f} |")
    lme_iw = next(r for r in iw_models if r["task"] == "longmemeval")
    add("")
    add(f"**LME SE inflation** is {lme_iw['se_kfr'] / lme_iw['naive_se_kfr']:.1f}× for KFR and "
        f"{lme_iw['se_hall'] / lme_iw['naive_se_hall']:.1f}× for HALL when the model includes the summary intercept.")
    add("")
    for r in iw_models:
        add(f"- {LBL[r['task']]} has {r['n_rows']:,} rows and {r['n_summaries']:,} summaries. With `(1|iw)`, "
            f"β_self = {r['beta_self']:+.4f} (SE {r['se_self']:.4f}, OR {r['or_ci']}, one-sided p {r['p_one_sided']:.4f}, "
            f"SD(iw) {r['sd_iw']:.3f}).")
    add("")

    alf3 = diag["section3"]["alf"]
    add("### 3.3 T1 ALF Probe-vs-Execution Reversal, `q3` Parser Sensitivity, and Headroom")
    add("")
    add("| Writer | Exec (%) | PACC Orig (%) | PACC Relaxed q3 (%) | q1 held (%) | q2 loc (%) | q3 Orig (%) | q3 Relaxed (%) | q4 xform (%) | KFR (%) | HALL (%) |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for w in M:
        bw = alf3["by_writer"][w]
        add(
            f"| {w} | {bw['exec_success_pct']:.2f} | {bw['pacc_pct']:.2f} | {bw['pacc_relaxed_q3_pct']:.2f} | "
            f"{bw['q1_held_pct']:.2f} | {bw['q2_last_seen_pct']:.2f} | {bw['q3_searched_orig_pct']:.2f} | "
            f"{bw['q3_searched_relaxed_pct']:.2f} | {bw['q4_xform_yesno_pct']:.2f} | {bw['kfr_pct']:.2f} | {bw['hall_pct']:.2f} |"
        )
    add("")
    sp = alf3["exec_vs_pacc_spearman"]
    add(f"- **Execution vs PACC writer-rank reversal:** Spearman `ρ = {sp['original']['rho']:+.3f}` (`p = {sp['original']['p_two_sided']:.3f}`) on original PACC; `ρ = {sp['relaxed_q3']['rho']:+.3f}` (`p = {sp['relaxed_q3']['p_two_sided']:.3f}`) with relaxed `q3` plural/range parser.")
    add(f"- Frozen ALFWorld source protocol `{alf3['q3_source_protocol_hash']}` reproduced "
        f"**{alf3['q3_exact_reproduced_runs']:,}/{alf3['q3_total_runs']:,}** stored E5 `q3` flags. "
        f"Relaxing the parser raises `q3` from {alf3['q3_orig_pct']:.2f}% to {alf3['q3_relaxed_pct']:.2f}% "
        f"({alf3['q3_relaxed_pct'] - alf3['q3_orig_pct']:+.2f} pp). PACC Δ_self changes from "
        f"{alf3['pacc_orig_matrix']['delta_self_pp']:+.2f} pp (permutation p {alf3['pacc_orig_matrix']['perm_p']:.4f}) "
        f"to {alf3['pacc_relaxed_matrix']['delta_self_pp']:+.2f} pp (p {alf3['pacc_relaxed_matrix']['perm_p']:.4f}).")
    add("- **ALFWorld `Full - None` headroom by reader:** " + ", ".join(
        f"{r}: {v['none_pct']:.1f}%→{v['full_pct']:.1f}% ({v['headroom_pp']:+.1f} pp)"
        for r, v in alf3["headroom_by_reader"].items()
    ))
    nfd = alf3["non_floor_diagnostics"]
    add("- **ALFWorld non-floor diagnostic `Δ_self`:**")
    add(f"  - `{ '{M1,M2,M6}' }` 3×3 submatrix: `Δ_self = {_fmt_ci(nfd['submatrix_M1_M2_M6']['delta_self_pp'], nfd['submatrix_M1_M2_M6']['delta_self_boot_ci95_pp'])} pp`, `perm_p = {nfd['submatrix_M1_M2_M6']['perm_p']:.4f}`")
    add(f"  - Excl. floor reader `M5` (5×5 submatrix): `Δ_self = {_fmt_ci(nfd['submatrix_excl_M5']['delta_self_pp'], nfd['submatrix_excl_M5']['delta_self_boot_ci95_pp'])} pp`, `perm_p = {nfd['submatrix_excl_M5']['perm_p']:.4f}`")
    add(f"  - Instances where `mean(Full) != mean(None)` (`n={nfd['instances_full_ne_none']['n_instances']}`): `Δ_self = {_fmt_ci(nfd['instances_full_ne_none']['delta_self_pp'], nfd['instances_full_ne_none']['delta_self_boot_ci95_pp'])} pp`, `perm_p = {nfd['instances_full_ne_none']['perm_p']:.4f}`; instances where `mean(Full) > mean(None)` (`n={nfd['instances_full_gt_none']['n_instances']}`): `Δ_self = {_fmt_ci(nfd['instances_full_gt_none']['delta_self_pp'], nfd['instances_full_gt_none']['delta_self_boot_ci95_pp'])} pp`; cell-level `(instance, reader)` `Full != None` share = `{nfd['cell_level_full_ne_none_share_pct']:.2f}%` (self − off-diag = `{nfd['cell_level_full_ne_none_self_vs_off_pp']:+.2f} pp`).")
    add("")

    # Section 4
    add("## Section 4 — Version Drift 2×2 Difference-in-Differences (E15)")
    add("")
    conventions = diag["section4"]["sign_conventions"]
    add("The first letter gives the writer version and the second gives the reader version (O = old, N = new). "
        "All contrasts use percentage points and paired-instance bootstrap 95% intervals.")
    add("")
    add(f"- `compat_delta_self_pp = {conventions['compat_delta_self_pp']}`. Positive values favor matched versions.")
    add(f"- `upgrade_penalty_did_pp = {conventions['upgrade_penalty_did_pp']}`. Positive values mean the "
        "old-minus-new writer gap is larger with the new reader.")
    add("")
    add("| Cohort | Pair | Task | n | OO (%) | NO (%) | ON (%) | NN (%) | Naive (ON − NN) [95% CI] | Writer (New−Old) [95% CI] | Reader (New−Old) [95% CI] | `compat_delta_self_pp` [95% CI] | `upgrade_penalty_did_pp` [95% CI] |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |")
    for scope, label in [("primary", "Primary"), ("all_150_sensitivity", "All (sensitivity)")]:
        for fam in ["Qwen", "Mistral"]:
            for t in [*TASKS, "pooled"]:
                d = diag["section4"][scope][fam][t]
                cell_means = " | ".join(f"{d[k]['estimate_pct_or_pp']:.2f}" for k in ("OO", "NO", "ON", "NN"))
                effects = " | ".join(
                    _fmt_ci(d[k]["estimate_pct_or_pp"], d[k]["ci95"])
                    for k in ("naive_ON_minus_NN", "writer_new_minus_old", "reader_new_minus_old", *conventions)
                )
                add(f"| {label} | {fam} | {LBL.get(t, 'Pooled')} | {d['n_instances']} | {cell_means} | {effects} |")
    add("")

    # Section 5
    add("## Section 5 — Paraphrase Content Gate (E9/E10) & Live Interim Progress")
    add("")
    add("### 5.1 Paired Primary KFR & HALL Deltas (`P1` / `P2` vs E4 Default)")
    add("")
    add("For each metric, the original mean, paraphrase mean, and paired difference (paraphrase minus original) "
        "use the summary pairs with both scores observed for that metric.")
    add("")
    add("| Task | Paraphraser | Paired insts / expected | Joined summaries | `n_kfr_pairs` | KFR orig (%) | KFR para (%) | ΔKFR (pp) | Gate (±3 pp) | `n_hall_pairs` | HALL orig (%) | HALL para (%) | ΔHALL (pp) |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
    for g in diag["section5"]["paraphrase_content_gate"]:
        status = ("PASS" if g["kfr_gate_pass_pm3pp"] else "FAIL") + ("" if g["complete_n150"] else " (PRELIMINARY)")
        add(
            f"| {LBL[g['task']]} | {g['paraphraser']} | {g['paired_instances']}/{g['expected_primary_instances']} | "
            f"{g['paired_summaries']} | {g['n_kfr_pairs']} | {g['kfr_orig_pct']:.2f} | {g['kfr_para_pct']:.2f} | "
            f"{g['kfr_delta_pp']:+.2f} | {status} | {g['n_hall_pairs']} | {g['hall_orig_pct']:.2f} | "
            f"{g['hall_para_pct']:.2f} | {g['hall_delta_pp']:+.2f} |"
        )
    add("")

    add("### 5.2 Live Interim Run Snapshot (Explicitly Flagged `PRELIMINARY / INCOMPLETE` Where Partial)")
    add("")
    add("| Exp | Condition | Task | Budget | Reader | Primary Rows (Judged) / Target | Writers | Mean Success (%) | Status |")
    add("| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |")
    for row in diag["section5"]["e10_runs_by_reader"] + diag["section5"]["e7_runs_by_reader"]:
        ms = "— (awaiting J)" if row["mean_success_pct"] is None else f"{row['mean_success_pct']:.2f}"
        add(
            f"| {row['exp']} | {row['condition']} | {LBL[row['task']]} | {row['budget']} | {row['reader']} | "
            f"{row['n_rows']} ({row['n_judged']} judged)/{row['target_primary_rows']} | {row['n_writers_present']} | {ms} | `{row['status']}` |"
        )
    add("")

    add("## Appendix — Input File Provenance (Exact SHA-256 & Row Counts)")
    add("")
    add("| File | Rows | Bytes | SHA-256 |")
    add("| --- | ---: | ---: | --- |")
    for rel, meta in sorted(diag["provenance"].items()):
        add(f"| `{rel}` | {meta['n_rows']} | {meta['bytes']} | `{meta['sha256']}` |")
    add("")
    return "\n".join(lines)


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict] = {}

    # Load all input snapshots with exact SHA-256 hashes & row counts
    e3_runs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E3" / "runs.jsonl", provenance))
    e4_runs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E4" / "runs.jsonl", provenance))
    e4_summs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E4" / "summaries.jsonl", provenance))
    e4_glmm_csv = config.RESULTS / "E4" / "glmm_input.csv"
    load_csv_snapshot(e4_glmm_csv, provenance)  # hashes exact file
    e5_runs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E5" / "runs.jsonl", provenance))
    e7_runs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E7" / "runs.jsonl", provenance))
    e7_summs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E7" / "summaries.jsonl", provenance))
    e8_df = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E8" / "errors.jsonl", provenance))
    e9_content = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E9" / "content.jsonl", provenance))
    e10_runs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E10" / "runs.jsonl", provenance))
    e10_summs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E10" / "summaries.jsonl", provenance))
    e11_attr = load_json_snapshot(config.RESULTS / "E11" / "attribution_by_condition.json", provenance)
    e11_mbert_cv = load_json_snapshot(config.RESULTS / "E11" / "modernbert_cv_all.json", provenance)
    xsur_rows = load_jsonl_snapshot(config.RESULTS / "E12" / "xsur.jsonl", provenance)
    mediation_df = load_csv_snapshot(config.RESULTS / "E12" / "mediation_input.csv", provenance)
    e14_summs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E14" / "summaries.jsonl", provenance))
    e15_runs = pd.DataFrame(load_jsonl_snapshot(config.RESULTS / "E15" / "runs.jsonl", provenance))

    lme_insts = load_jsonl_snapshot(config.DATA / "instances" / "longmemeval" / "test.jsonl", provenance)
    alf_episodes = load_jsonl_snapshot(config.RESULTS / "E1" / "source_episodes_alfworld_S.jsonl", provenance)
    msq_dev_el = load_jsonl_snapshot(config.RESULTS / "E1" / "musique_source_v2" / "eligible.jsonl", provenance)
    msq_tr_el = load_jsonl_snapshot(config.RESULTS / "E1" / "musique_source_train" / "eligible_train.jsonl", provenance)
    msq_eligible = {r["instance_id"]: r for r in msq_dev_el + msq_tr_el}

    sec1 = compute_section1(e4_runs, e4_glmm_csv, e9_content, msq_eligible)
    sec2 = compute_section2(xsur_rows, e4_summs, mediation_df, e11_attr, e11_mbert_cv, provenance)
    sec3 = {
        "msq": _msq_forensics(e3_runs, e4_runs, e4_summs, e7_summs, e14_summs, e8_df, e9_content, msq_eligible),
        "lme": _lme_forensics(e3_runs, e4_runs, e4_summs, e14_summs, e9_content, lme_insts),
        "alf": _alf_forensics(e3_runs, e4_runs, e5_runs, e9_content, alf_episodes),
    }
    sec4 = compute_section4(e15_runs)
    sec5 = compute_section5(e9_content, e10_runs, e10_summs, e7_runs, e7_summs, e14_summs)

    diag: dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": provenance,
        "section1": sec1,
        "section2": sec2,
        "section3": sec3,
        "section4": sec4,
        "section5": sec5,
    }

    export_csvs(diag)

    # Strip raw pandas DataFrames before JSON serialization
    diag_json = dict(diag)
    diag_json["section1"] = {k: v for k, v in sec1.items() if k != "r_frames"}
    (DIAG_DIR / "diagnostics.json").write_text(json.dumps(diag_json, indent=2, sort_keys=True) + "\n")
    (DIAG_DIR / "DIAGNOSTICS_SUMMARY.md").write_text(render_markdown(diag_json))
    print(f"[diagnostics] wrote {DIAG_DIR / 'DIAGNOSTICS_SUMMARY.md'} and {DIAG_DIR / 'diagnostics.json'}")


if __name__ == "__main__":
    main()
