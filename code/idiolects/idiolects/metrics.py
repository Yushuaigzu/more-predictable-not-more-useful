"""Matrix-level metrics (plan Section 3): cell means, double-centering, Delta_self, Delta_fam,
exact permutation test, instance bootstrap, handoff retention."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config


def cube(df: pd.DataFrame, value: str, ids: list[str], readers: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    """-> (instance ids, array [instance, writer, reader]); NaN where a run is missing.
    Multiple samples per cell (E16-R3) are averaged first."""
    readers = readers or ids
    d = df[df.writer.isin(ids) & df.reader.isin(readers)]
    g = d.groupby(["instance_id", "writer", "reader"])[value].mean()
    insts = sorted(d.instance_id.unique())
    full = pd.MultiIndex.from_product([insts, ids, readers], names=g.index.names)
    arr = g.reindex(full).to_numpy(dtype=float).reshape(len(insts), len(ids), len(readers))
    return insts, arr


def cell_means(arr: np.ndarray) -> np.ndarray:
    return np.nanmean(arr, axis=0)


def double_center(M: np.ndarray) -> np.ndarray:
    return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean()


def masks(ids: list[str]) -> dict[str, np.ndarray]:
    fam = np.array([config.family(m) for m in ids])
    eye = np.eye(len(ids), dtype=bool)
    same = (fam[:, None] == fam[None, :]) & ~eye
    return {"self": eye, "family": same, "cross": ~eye & ~same}


def cell_fit(S: np.ndarray, ids: list[str] | None = None) -> dict:
    """Least-squares fit of the additive cell model (plan Section 3):
        S(w, r) = mu + alpha_w + gamma_r + D_self * 1[w = r] + D_fam * 1[same family, w != r] + e
    The family term is included only when `ids` is given and the matrix has same-family pairs.
    Returns D_self, D_fam and the per-reader self-advantage D_self(r) = S(r, r) - additive prediction."""
    n = len(S)
    eye = np.eye(n, dtype=bool)
    fam = masks(ids)["family"] if ids is not None else np.zeros_like(eye)
    use_fam = bool(fam.any())
    rows, y = [], []
    for w in range(n):
        for r in range(n):
            x = [1.0] + [float(w == k) for k in range(1, n)] + [float(r == k) for k in range(1, n)] + [float(w == r)]
            if use_fam:
                x.append(float(fam[w, r]))
            rows.append(x)
            y.append(S[w, r])
    X, y = np.array(rows), np.array(y)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    k = 2 * n - 1  # index of the self coefficient
    additive = (X[:, :k] @ beta[:k]).reshape(n, n)
    return {"dself": float(beta[k]), "dfam": float(beta[k + 1]) if use_fam else float("nan"),
            "per_reader": np.diag(S) - np.diag(additive)}


def delta_self(M: np.ndarray, ids: list[str] | None = None) -> float:
    return cell_fit(M, ids)["dself"]


def delta_family(M: np.ndarray, ids: list[str]) -> float:
    return cell_fit(M, ids)["dfam"]


def per_reader_self(M: np.ndarray, ids: list[str] | None = None) -> np.ndarray:
    return cell_fit(M, ids)["per_reader"]


def group_means(M: np.ndarray, ids: list[str]) -> dict[str, float]:
    return {k: float(M[v].mean()) if v.any() else float("nan") for k, v in masks(ids).items()}


def perm_p(M: np.ndarray) -> float:
    """Exact one-sided permutation p: share of all N! reader permutations (identity included)
    whose matched-cell mean of E is >= the identity's (plan Section 3)."""
    E = double_center(M)
    n = len(E)
    obs = np.mean(np.diag(E))
    vals = [E[np.arange(n), list(p)].mean() for p in itertools.permutations(range(n))]
    return float(np.mean(np.array(vals) >= obs - 1e-12))


def bootstrap(arr: np.ndarray, stat, n_boot: int = 2000, seed: int = 13, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI, resampling whole instances (all cells move together)."""
    rng = np.random.default_rng(seed)
    I = arr.shape[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, I, I)
        vals[b] = stat(np.nanmean(arr[idx], axis=0))
    return float(np.nanquantile(vals, alpha / 2)), float(np.nanquantile(vals, 1 - alpha / 2))


def bootstrap_diff(arr_a: np.ndarray, arr_b: np.ndarray, stat, n_boot: int = 2000, seed: int = 13) -> tuple[float, float]:
    """CI of stat(A) - stat(B) for two cubes over the SAME instances (paired resampling)."""
    rng = np.random.default_rng(seed)
    I = arr_a.shape[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, I, I)
        vals[b] = stat(np.nanmean(arr_a[idx], axis=0)) - stat(np.nanmean(arr_b[idx], axis=0))
    return float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))


def handoff_retention(S: np.ndarray, none: np.ndarray, full: np.ndarray) -> np.ndarray:
    """HR(w, r) with per-reader floor/ceiling vectors (length R).

    Per C7, whenever a reader's ceiling does not strictly exceed its floor
    (full - none <= 0 or non-finite), HR is undefined (NaN) rather than
    returning a sign-inverted or blown-up ratio.
    """
    none = np.asarray(none, dtype=float)
    full = np.asarray(full, dtype=float)
    diff = full - none
    valid = np.isfinite(diff) & (diff > 1e-9)
    denom = np.where(valid, diff, np.nan)
    return (np.asarray(S, dtype=float) - none[None, :]) / denom[None, :]


def handoff_retention_summary(
    S: np.ndarray,
    none: np.ndarray,
    full: np.ndarray,
    readers: list[str] | None = None,
) -> dict:
    """Summarize HR per plan Section 2 & C7: median across readers, flagging Full <= None."""
    S_arr = np.asarray(S, dtype=float)
    none_arr = np.asarray(none, dtype=float)
    full_arr = np.asarray(full, dtype=float)
    hr = handoff_retention(S_arr, none_arr, full_arr)
    n_writers, n_readers = hr.shape
    labels = list(readers) if readers is not None else [str(i) for i in range(n_readers)]
    diff = full_arr - none_arr
    invalid_reader_mask = ~(np.isfinite(diff) & (diff > 1e-9))
    invalid_readers = [labels[i] for i, bad in enumerate(invalid_reader_mask) if bad]

    per_reader_hr = np.full(n_readers, np.nan, dtype=float)
    for j in range(n_readers):
        col = hr[:, j]
        finite = col[np.isfinite(col)]
        if finite.size:
            per_reader_hr[j] = float(np.mean(finite))

    valid_reader_vals = per_reader_hr[np.isfinite(per_reader_hr)]
    median_reader_hr = float(np.median(valid_reader_vals)) if valid_reader_vals.size else float("nan")
    valid_cells = hr[np.isfinite(hr)]
    mean_hr = float(np.mean(valid_cells)) if valid_cells.size else float("nan")
    n_invalid_cells = int(np.sum(invalid_reader_mask) * n_writers)
    n_undefined_cells = int(np.sum(~np.isfinite(hr)))
    return {
        "hr": hr,
        "per_reader_hr": {labels[j]: (None if not np.isfinite(per_reader_hr[j]) else float(per_reader_hr[j]))
                          for j in range(n_readers)},
        "median_reader_hr": median_reader_hr,
        "mean_hr": mean_hr,
        "invalid_readers": invalid_readers,
        "n_invalid_readers": len(invalid_readers),
        "n_invalid_cells": n_invalid_cells,
        "n_undefined_cells": n_undefined_cells,
        "n_valid_cells": int(valid_cells.size),
        "n_total_cells": int(hr.size),
    }


# ---- formatting helpers (plan Section 1, rule 3) --------------------------------------------
def pct(x: float) -> str:
    return "—" if x is None or np.isnan(x) else f"{100 * x:.1f}"


def pp(x: float) -> str:
    return "—" if x is None or np.isnan(x) else f"{100 * x:+.1f}"


def pct_ci(x: float, ci: tuple[float, float], signed: bool = False) -> str:
    f = pp if signed else pct
    return f"{f(x)} [{f(ci[0])}, {f(ci[1])}]"


def pval(p: float) -> str:
    return "—" if p is None or np.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def num(x: float, d: int = 2) -> str:
    return "—" if x is None or np.isnan(x) else f"{x:.{d}f}"
