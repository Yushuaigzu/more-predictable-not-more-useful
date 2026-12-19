"""Standalone offline runner for E11 (ModernBERT attribution GPU + CPU ngram/style).

Uses the verified local ModernBERT-base snapshot (pinned to configs/analysis.yaml revision),
checkpoints each task's 5-fold CV result so interruptions resume without losing completed tasks,
and writes results/E11/modernbert_confusion.json + T20 cells cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

from idiolects import attribution, config, protocol
from idiolects.experiments import analyses
from idiolects.schemas import io
from idiolects.tables import write_cells


def verify_local_modernbert(model_dir: Path) -> dict:
    acfg = config.load("analysis")["attribution"]
    expected_id = acfg["model"]
    expected_rev = acfg["revision"]
    ver_path = model_dir / "VERIFIED.json"
    if not ver_path.is_file():
        raise RuntimeError(f"Missing {ver_path}; pre-download {expected_id}@{expected_rev} before running E11")
    ver = json.loads(ver_path.read_text())
    if (ver.get("hf_id"), ver.get("revision")) != (expected_id, expected_rev):
        raise RuntimeError(
            f"ModernBERT VERIFIED.json mismatch in {model_dir}: got {(ver.get('hf_id'), ver.get('revision'))}, "
            f"expected {(expected_id, expected_rev)}"
        )
    return ver


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=1, default=float) + "\n")
    tmp.replace(path)


def _corpus_fingerprint(df: pd.DataFrame, extra: dict) -> str:
    h = hashlib.sha256()
    for row in zip(df["task"], df["instance_id"], df["writer"], df["text"]):
        h.update(json.dumps(list(row), ensure_ascii=False).encode())
        h.update(b"\n")
    for name in sorted(extra):
        texts, writers, groups = extra[name]
        h.update(f"EXTRA:{name}\n".encode())
        for row in zip(groups, writers, texts):
            h.update(json.dumps(list(row), ensure_ascii=False).encode())
            h.update(b"\n")
    return h.hexdigest()


def run_modernbert(model_dir: Path, epochs: int = 3, seed: int = 13) -> dict:
    ver = verify_local_modernbert(model_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    M = config.model_group("matrix")
    srows = [r for r in io.read(config.Paths("E4").summaries) if protocol.matches_versions(r)]
    sm = pd.DataFrame(srows)
    if sm.empty:
        raise RuntimeError("No version-verified E4 summaries available for E11 ModernBERT")
    sm = sm[(sm["budget"] == "medium") & (sm["condition"] == analyses.SC_DEFAULT) & sm["writer"].isin(M)]
    para_path = config.Paths("E10").summaries
    para = pd.DataFrame([r for r in io.read(para_path) if protocol.matches_versions(r)]) if para_path.exists() else pd.DataFrame()

    outdir = config.RESULTS / "E11"
    outdir.mkdir(parents=True, exist_ok=True)
    c20: dict = {}
    summary: dict = {}
    all_cv_report: dict | None = None

    for t in [*config.TASKS, None]:
        tag = "all" if t is None else t
        ckpt = outdir / f"modernbert_cv_{tag}.json"
        d = sm if t is None else sm[sm["task"] == t]
        extra = {}
        if t is None and len(para) and "transform" in para.columns:
            for tr in ("P1", "P2"):
                pc = para[(para["transform"] == tr) & (para["budget"] == "medium")]
                if len(pc):
                    extra[f"para_{tr}"] = (list(pc["text"]), list(pc["writer"]), attribution.instance_groups(pc))
        expected_extras = sorted(extra)
        corpus_sha = _corpus_fingerprint(d, extra)
        ckpt_meta = {
            "n_texts": len(d),
            "extras": expected_extras,
            "corpus_sha": corpus_sha,
            "epochs": int(epochs),
            "seed": int(seed),
            "revision": ver["revision"],
        }
        if ckpt.is_file():
            cached = json.loads(ckpt.read_text())
            if all(cached.get(k) == v for k, v in ckpt_meta.items()):
                reps = cached["reports"]
                print(f"[E11 modernbert] loaded checkpoint {ckpt} (n={len(d)})", flush=True)
            else:
                reps = None
        else:
            reps = None

        if reps is None:
            print(f"[E11 modernbert] training 5-fold CV for {tag} (n={len(d)}) from {model_dir}", flush=True)
            reps = attribution.modernbert_cv(
                list(d["text"]),
                list(d["writer"]),
                attribution.instance_groups(d),
                model=str(model_dir),
                epochs=epochs,
                seed=seed,
                test_texts=extra or None,
                revision=None,
            )
            _atomic_write_json(ckpt, {**ckpt_meta, "reports": reps})

        analyses._fill_attr(c20, f"ModernBERT | {'All tasks' if t is None else analyses.LBL[t]} original", reps["cv"])
        for tr in ("P1", "P2"):
            if f"para_{tr}" in reps:
                analyses._fill_attr(c20, f"ModernBERT | All tasks, paraphrased by {tr}", reps[f"para_{tr}"])
        if t is None:
            all_cv_report = reps["cv"]
        summary[tag] = {"accuracy": float(reps["cv"]["accuracy"]), "macro_f1": float(reps["cv"]["macro_f1"])}

    # Write T20 BEFORE writing modernbert_confusion.json (the idle_pool done_file) so a T20 failure cannot mark done.
    if c20:
        write_cells("T20", c20)
    if all_cv_report is not None:
        _atomic_write_json(outdir / "modernbert_confusion.json", all_cv_report)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone E11 runner (offline local ModernBERT + CPU ngram/style).")
    ap.add_argument("--stage", choices=["cpu", "modernbert", "all"], default="modernbert")
    ap.add_argument("--model-dir", type=Path, default=PROJECT / "models/modernbert_base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    if args.stage in ("cpu", "all"):
        analyses.E11(stage="ngram")
        analyses.E11(stage="style")
    if args.stage in ("modernbert", "all"):
        res = run_modernbert(args.model_dir, epochs=args.epochs, seed=args.seed)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
