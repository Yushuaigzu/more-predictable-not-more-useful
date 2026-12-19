"""E12 mediation (plan Section 4): does reader familiarity (XSUR) carry the self effect?
Product of coefficients on the linear-probability scale (effects in pp), with writer and reader
fixed effects; 2,000-resample bootstrap clustered by instance.

  python analysis/mediation.py        # fills the first four value columns of T23
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from idiolects import config  # noqa: E402
from idiolects.tables import write_cells  # noqa: E402

LBL = {"alfworld": "T1 ALF", "musique": "T2 MSQ", "longmemeval": "T3 LME"}


def _design(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    fe = pd.get_dummies(d[["writer", "reader"]], drop_first=True).to_numpy(float)
    return np.column_stack([np.ones(len(d)), d[cols].to_numpy(float), fe])


def _ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def effects(d: pd.DataFrame) -> tuple[float, float, float]:
    """-> total, indirect, direct (proportions; x100 = pp)."""
    y, x = d.success.to_numpy(float), d.xsur.to_numpy(float)
    c = _ols(_design(d, ["self"]), y)[1]
    a = _ols(_design(d, ["self"]), x)[1]
    bb = _ols(_design(d, ["self", "xsur"]), y)
    return c, a * bb[2], bb[1]


def main(n_boot: int = 2000, seed: int = 13):
    from idiolects.experiments.cells import primary_lme
    df = primary_lme(pd.read_csv(config.RESULTS / "E12" / "mediation_input.csv"))
    rng = np.random.default_rng(seed)
    cells = {}
    for t, L in LBL.items():
        d = df[df.task == t].dropna(subset=["xsur"]).reset_index(drop=True)
        tot, ind, dirc = effects(d)
        groups = d.groupby("instance_id").indices
        keys = list(groups)
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(len(keys), len(keys))
            idx = np.concatenate([groups[keys[i]] for i in pick])
            boots.append(effects(d.iloc[idx]))
        boots = np.array(boots)
        lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
        cells[(L, "Total self effect (pp)")] = f"{100 * tot:+.1f}"
        cells[(L, "Indirect effect via XSUR (pp) [95% CI]")] = f"{100 * ind:+.1f} [{100 * lo[1]:+.1f}, {100 * hi[1]:+.1f}]"
        cells[(L, "Direct effect (pp) [95% CI]")] = f"{100 * dirc:+.1f} [{100 * lo[2]:+.1f}, {100 * hi[2]:+.1f}]"
        cells[(L, "Proportion mediated (%)")] = f"{100 * ind / tot:.0f}" if abs(tot) > 1e-9 else "—"
        print(L, f"total {tot:+.3f} indirect {ind:+.3f} direct {dirc:+.3f}")
    write_cells("T23", cells)


if __name__ == "__main__":
    main()
