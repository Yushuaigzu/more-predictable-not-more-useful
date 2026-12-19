"""E13 - score filled annotation sheets into T24."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from .. import config
from .. import metrics as mx
from ..reader import score_probe
from ..schemas import io, load_instances
from ..tables import MNAMES, write_cells

M = config.model_group("matrix")
NAME = dict(zip(M, MNAMES))


def kripp_alpha_nominal(units: list[list[int]]) -> float:
    """Krippendorff's alpha, nominal, for units with >= 2 codes."""
    from collections import Counter
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    o = Counter()
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[(a, b)] += 1 / (m - 1)
    n_c = Counter()
    for (a, _), v in o.items():
        n_c[a] += v
    n = sum(n_c.values())
    do = sum(v for (a, b), v in o.items() if a != b)
    de = sum(n_c[a] * n_c[b] for a in n_c for b in n_c if a != b) / (n - 1)
    return 1 - do / de if de else float("nan")


def main():
    key = pd.read_csv(config.RESULTS / "E13" / "key.csv")
    files = glob.glob(str(config.RESULTS / "E13" / "filled" / "*.csv"))
    if not files:
        raise SystemExit("No filled sheets in results/E13/filled/")
    ans = pd.concat([pd.read_csv(f) for f in files]).merge(key, on="item_id")
    probes = {}
    for t in ["alfworld", "musique"]:
        for x in load_instances(config.instances_path(t, "test")):
            for p in x.probes:
                probes[p.qid] = p
    ans["correct"] = [score_probe(probes[q].kind, str(a), probes[q].gold) for q, a in zip(ans.qid, ans.answer.fillna(""))]
    per_item = ans.groupby(["item_id", "annotator", "task", "instance_id", "writer", "overlap"]).agg(
        pacc=("correct", "mean"), clarity=("clarity_1to5", "first"), seconds=("seconds", "first")).reset_index()
    main_items = per_item[~per_item.overlap]

    e5 = pd.DataFrame(list(io.read(config.Paths("E5").runs)))
    e5 = e5[(e5.budget == "medium") & e5.instance_id.isin(main_items.instance_id)]
    c = {}
    rng = np.random.default_rng(13)
    hum_rank, mod_rank = [], []
    for w in [*M, None]:
        h = main_items if w is None else main_items[main_items.writer == w]
        mm = e5 if w is None else e5[e5.writer == w]
        mm = mm.merge(h[["instance_id", "writer"]], on=["instance_id", "writer"])
        row = "All writers" if w is None else NAME[w]
        boots = [h.pacc.to_numpy()[rng.integers(0, len(h), len(h))].mean() for _ in range(2000)]
        c[(row, "Human PACC (%) [95% CI]")] = mx.pct_ci(h.pacc.mean(), (np.quantile(boots, .025), np.quantile(boots, .975)))
        c[(row, "Model readers' PACC, same items (%)")] = mx.pct(mm.success.mean())
        c[(row, "Best model reader's PACC (%)")] = mx.pct(mm.groupby("reader").success.mean().max())
        c[(row, "Human − model mean (pp)")] = mx.pp(h.pacc.mean() - mm.success.mean())
        c[(row, "Human time per summary (s)")] = mx.num(pd.to_numeric(h.seconds, errors="coerce").mean(), 0)
        c[(row, "Clarity, 1–5 (mean)")] = mx.num(pd.to_numeric(h.clarity, errors="coerce").mean(), 2)
        if w is not None:
            hum_rank.append(h.pacc.mean())
            mod_rank.append(mm.success.mean())
    # agreement on overlap items: same (instance, writer) read by two annotators
    both = per_item.groupby(["instance_id", "writer"])
    units = [[int(round(v * 4)) for v in g.pacc] for _, g in both if len(g) >= 2]
    clar = [[int(v) for v in pd.to_numeric(g.clarity, errors="coerce").dropna()] for _, g in both if len(g) >= 2]
    A = "Inter-annotator agreement (Krippendorff's α)"
    c[(A, "Human PACC (%) [95% CI]")] = f"α = {kripp_alpha_nominal(units):.2f}"
    c[(A, "Clarity, 1–5 (mean)")] = f"α = {kripp_alpha_nominal(clar):.2f}"
    from scipy.stats import spearmanr
    rho = spearmanr(hum_rank, mod_rank)
    R = "Spearman ρ of writer ranking, human vs models"
    c[(R, "Human PACC (%) [95% CI]")] = f"ρ = {rho.correlation:.2f} (p = {mx.pval(rho.pvalue)})"
    c[(R, "Clarity, 1–5 (mean)")] = f"ρ = {spearmanr(hum_rank, [main_items[main_items.writer == w].clarity.astype(float).mean() for w in M]).correlation:.2f} (clarity vs PACC)"
    write_cells("T24", c)
    print("T24 filled.")


if __name__ == "__main__":
    main()
