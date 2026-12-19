"""Standalone post-E10 safe runner for E11 (`ngram` & `style`), bypassing the `para.transform` crash.

ROOT CAUSE (BLOCKER 2 in `tier2_readiness.md`):
- In `idiolects/idiolects/experiments/analyses.py` at lines 273, 290, and 312:
      pc = para[(para.task == t) & (para.transform == tr) & (para.budget == "medium")]
      pc = para[(para.transform == tr) & (para.budget == "medium")]
      ... para[(para.transform == "P1") & (para.budget == "medium")].text
- On a pandas DataFrame, attribute lookup `para.transform` resolves to the bound method
  `DataFrame.transform`, NOT the `"transform"` column! Thus `para.transform == "P1"` evaluates to
  scalar `False`, making the boolean mask `(para.task == t) & False & ...` all-False:
  - `analyses.E11(stage="ngram")` silently drops ALL P1/P2 paraphrases (`attribution_by_condition.json`
    omits every `default|P1|...` / `default|P2|...` entry, leaving T19 attribution blank);
  - `analyses.E11(stage="modernbert")` passes empty `test_texts` into `modernbert_cv`;
  - `analyses.E11(stage="style")` builds an empty `pf = pd.DataFrame([])` and crashes with `KeyError`
    on `pf[col]` the moment `results/E10/summaries.jsonl` exists.

UPSTREAM FIX (apply to `idiolects/idiolects/experiments/analyses.py` once package edits are approved):
- Line 273: `para.transform == tr`  ->  `para["transform"] == tr`
- Line 290: `para.transform == tr`  ->  `para["transform"] == tr`
- Line 312: `para.transform == "P1"` -> `para["transform"] == "P1"`

WORKAROUND (this script, zero edits to frozen `idiolects/`):
- Runs E11 `ngram` and/or `style` cleanly after `E10/summaries.jsonl` exists, using
  `para["transform"] == tr` and `protocol.matches_versions()`, writing the exact same outputs:
  `results/E11/attribution_by_condition.json`, `results/cells/T20.csv`, `results/cells/T21.csv`,
  and `results/E11/glmm_style.csv` (note: `scripts/run_e11_modernbert.py` already uses
  `para["transform"]` safely, but when re-running ModernBERT post-E10 to populate the T20
  `paraphrased by P1/P2` rows, submit it under a fresh queue job name without reusing Tier-1's
  already-done `e11_modernbert` status/done_file).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import attribution, config, metrics as mx, protocol, stylometry
from idiolects.experiments.analyses import SC_DEFAULT, _fill_attr
from idiolects.experiments.cells import LBL, M, NAME, runs
from idiolects.schemas import io
from idiolects.tables import write_cells


def _versioned_summaries(exp: str) -> pd.DataFrame:
    path = config.Paths(exp).summaries
    if not path.exists():
        return pd.DataFrame()
    rows = [r for r in io.read(path) if protocol.matches_versions(r)]
    return pd.DataFrame(rows)


def run_e11_post_e10_safe(stage: str = "all") -> dict:
    """Execute E11 `ngram` and/or `style` using `para['transform']` instead of `para.transform`."""
    if stage not in ("all", "ngram", "style"):
        raise ValueError(f"Unsupported stage {stage!r}; expected 'all', 'ngram', or 'style'")

    sm = _versioned_summaries("E4")
    if sm.empty:
        raise RuntimeError("Missing versioned E4 summaries; complete E4 before running E11")
    sm = sm[(sm["budget"] == "medium") & (sm["condition"] == SC_DEFAULT) & sm["writer"].isin(M)]

    para = _versioned_summaries("E10")
    outdir = config.RESULTS / "E11"
    outdir.mkdir(parents=True, exist_ok=True)

    report: dict = {"stage": stage, "has_e10_summaries": not para.empty, "e10_transforms_found": []}
    if not para.empty and "transform" in para.columns:
        report["e10_transforms_found"] = sorted(str(x) for x in para["transform"].dropna().unique())

    if stage in ("all", "ngram"):
        c20: dict = {}
        attr_by_cond: dict[str, float] = {}
        for t in [*config.TASKS, None]:
            d = sm if t is None else sm[sm["task"] == t]
            if d.empty:
                continue
            extra = {}
            if t is not None and not para.empty and "transform" in para.columns:
                for tr in ("P1", "P2"):
                    pc = para[(para["task"] == t) & (para["transform"] == tr) & (para["budget"] == "medium")]
                    if len(pc):
                        extra[tr] = (list(pc["text"]), list(pc["writer"]), attribution.instance_groups(pc))
            rep, _ = attribution.char_ngram_cv(
                list(d["text"]),
                list(d["writer"]),
                attribution.instance_groups(d),
                test_texts=extra,
            )
            row = f"Char n-gram LR | {'All tasks' if t is None else LBL[t]} original"
            _fill_attr(c20, row, rep)
            if t is not None:
                attr_by_cond[f"{t}|{SC_DEFAULT}"] = float(rep["accuracy"])
                for tr, tr_rep in rep["extra"].items():
                    attr_by_cond[f"{t}|default|{tr}|S|words|t0.0"] = float(tr_rep["accuracy"])
        (outdir / "attribution_by_condition.json").write_text(json.dumps(attr_by_cond, indent=1) + "\n")
        if c20:
            write_cells("T20", c20)
        report["attribution_by_condition"] = attr_by_cond

    if stage in ("all", "style"):
        feats = pd.DataFrame([
            {**stylometry.features(x), "writer": w, "task": t, "instance_id": i}
            for x, w, t, i in zip(sm["text"], sm["writer"], sm["task"], sm["instance_id"])
        ])
        c21: dict = {}
        for m in M:
            f = feats[feats["writer"] == m]
            if f.empty:
                continue
            for col in stylometry.FEATURES:
                c21[(NAME[m], col)] = mx.num(f[col].mean(), 2)
        if not para.empty and "transform" in para.columns:
            p1_rows = para[(para["transform"] == "P1") & (para["budget"] == "medium")]
            if len(p1_rows):
                pf = pd.DataFrame([stylometry.features(x) for x in p1_rows["text"]])
                for col in stylometry.FEATURES:
                    c21[("P1 paraphrases (reference)", col)] = mx.num(pf[col].mean(), 2)
                report["p1_style_rows"] = int(len(p1_rows))
        write_cells("T21", c21)

        own = feats.groupby(["task", "writer"])[stylometry.FEATURES].mean()
        df = runs("E4")
        df = df[(df["condition"] == "default") & (df["budget"] == "medium")].merge(
            feats, on=["task", "instance_id", "writer"]
        )
        for i, col in enumerate(stylometry.FEATURES):
            ref = own[col].reindex(list(zip(df["task"], df["reader"]))).to_numpy()
            df[f"dist_f{i + 1}"] = np.abs(df[col].to_numpy() - ref)
        keep = ["task", "instance_id", "writer", "reader", "success"] + [
            f"dist_f{i + 1}" for i in range(len(stylometry.FEATURES))
        ]
        df[keep].to_csv(outdir / "glmm_style.csv", index=False)
        report["glmm_style_rows"] = int(len(df))

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Safe post-E10 E11 runner bypassing analyses.py para.transform bug.")
    ap.add_argument("--stage", choices=["all", "ngram", "style"], default="all")
    args = ap.parse_args()
    print(json.dumps(run_e11_post_e10_safe(stage=args.stage), indent=2))


if __name__ == "__main__":
    main()
