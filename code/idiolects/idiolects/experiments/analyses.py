"""Analysis experiments that reuse E4 (and E10/E14) outputs:
E6 family vs identity · E8 failure labels · E9 content control · E11 attribution + stylometry ·
E12 cross-surprisal. Usage: python -m idiolects.run --exp E9 --stage content|score
"""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd

from .. import config, judge
from .. import metrics as mx
from ..llm import LLM, pmap
from ..schemas import io, load_instances
from ..tables import MNAMES, write_cells
from .cells import LBL, M, NAME, export_glmm, inst_meta, matrix_stats, primary_lme, runs, sel, summaries

SC_DEFAULT = "default|-|S|words|t0.0"
T17_VAL_ROW = "Fact checker J vs human (KFR, 100 pairs, gate κ ≥ 0.70)"


def _check_pmap(outcomes: list, stage_name: str) -> None:
    """Fail fast when any worker raised in pmap so partial outputs are never published."""
    errs = [e for e in outcomes if isinstance(e, Exception)]
    if errs:
        raise RuntimeError(
            f"[{stage_name}] {len(errs)} worker job(s) failed; rerun to resume (first: {errs[0]!r})"
        ) from errs[0]


def _insts(task):
    return {x.instance_id: x for x in load_instances(config.instances_path(task, "test"))}


# ---- E6 ----------------------------------------------------------------------------------------
def E6(stage="all", workers=64):
    df = runs("E4")
    c = {}
    arrs = []
    for t in config.TASKS:
        st = matrix_stats(sel(df, t, "default", "medium", exclude_lme_abs=True), M)
        arrs.append(st["arr"])
        df_ = lambda S: mx.delta_family(S, M)  # noqa: E731
        c[(LBL[t], "Δ_fam from matrix (pp) [95% CI]")] = mx.pct_ci(st["dfam"], mx.bootstrap(st["arr"], df_), signed=True)
    pooled = np.concatenate(arrs)
    S = mx.cell_means(pooled)
    c[("Pooled", "Δ_fam from matrix (pp) [95% CI]")] = mx.pct_ci(mx.delta_family(S, M),
                                                                 mx.bootstrap(pooled, lambda S: mx.delta_family(S, M)), signed=True)
    write_cells("T12", c)
    print("[E6] now run: Rscript analysis/glmm.R E6   (fills the coefficient columns of T12)")


# ---- E8 ----------------------------------------------------------------------------------------
def E8(stage="all", workers=64):
    out = config.RESULTS / "E8" / "errors.jsonl"
    df = runs("E4")
    df = df[(df.condition == "default") & (df.budget == "medium")]
    if stage in ("all", "label"):
        llm = LLM()
        summ = {(d["task"], d["instance_id"], d["writer"]): d["text"] for d in io.read(config.Paths("E4").summaries)
                if d["budget"] == "medium" and d["condition"] == SC_DEFAULT}
        done = io.done_keys(out, ("task", "instance_id", "writer", "reader"))
        insts = {t: _insts(t) for t in config.TASKS}
        fails = df[(df.success == 0)]
        jobs = [r for r in fails.itertuples() if (r.task, r.instance_id, r.writer, r.reader) not in done]

        def do(r):
            inst = insts[r.task][r.instance_id]
            if r.task == "longmemeval":
                tr = f"Question: {inst.meta['question']}\nAnswer given: {r.answer}\nCorrect answer: {inst.gold_answer[0]}"
                ts = "Answer the user's question from memory notes."
            else:
                tr = "\n".join(f"Action: {s['action']} | Observation: {s['observation'][:200]}" for s in (r.transcript or []))
                ts = inst.task_statement
            lab = judge.error_label(llm, ts, inst.key_facts, summ[(r.task, r.instance_id, r.writer)], tr)
            io.append(out, {"task": r.task, "instance_id": r.instance_id, "writer": r.writer, "reader": r.reader,
                            "label": lab, "transcript": tr, "summary": summ[(r.task, r.instance_id, r.writer)]})

        _check_pmap(pmap(do, jobs, workers, "E8 labels"), "E8 labels")
        lab = pd.DataFrame(list(io.read(out)))
        todo = config.RESULTS / "E8" / "human_labels.csv"
        if not todo.exists() and len(lab):
            s = lab.sample(n=min(100, len(lab)), random_state=13)
            s.assign(human_label="").drop(columns=["label"]).to_csv(todo, index=False)
            print(f"[E8] two annotators: fill `human_label` (adjudicated) in {todo}")
    if stage in ("all", "score"):
        lab = pd.DataFrame(list(io.read(out)))
        fails = df[df.success == 0]
        expected_keys = set(zip(fails.task, fails.instance_id, fails.writer, fails.reader))
        actual_keys = set(zip(lab.task, lab.instance_id, lab.writer, lab.reader)) if len(lab) else set()
        missing = expected_keys - actual_keys
        if missing:
            raise RuntimeError(f"[E8] missing {len(missing)} failure labels in {out}; complete --stage label before scoring")
        c = {}
        for t in config.TASKS:
            d = sel(df, t)
            lt = lab[lab.task == t]
            for g, mask_fn in [("Self (6 cells)", lambda w, r: w == r),
                               ("Same family (4 cells)", lambda w, r: w != r and config.family(w) == config.family(r)),
                               ("Cross family (26 cells)", lambda w, r: config.family(w) != config.family(r))]:
                k = f"{LBL[t]} | {g}"
                dd = d[[mask_fn(w, r) for w, r in zip(d.writer, d.reader)]]
                ll = lt[[mask_fn(w, r) for w, r in zip(lt.writer, lt.reader)]]
                if t != "longmemeval":
                    c[(k, "Steps (mean)")] = mx.num(dd.steps.mean(), 1)
                    c[(k, "Repeated work (%)")] = mx.pct(dd.repeated_work.mean())
                for labname, col in [("missing-in-summary", "Missing-in-summary (% of failures)"),
                                     ("misread-summary", "Misread-summary (%)"), ("wrong-in-summary", "Wrong-in-summary (%)"),
                                     ("reader-planning", "Reader-planning (%)"), ("other", "Other (%)")]:
                    c[(k, col)] = mx.pct((ll.label == labname).mean()) if len(ll) else "—"
        hp = config.RESULTS / "E8" / "human_labels.csv"
        if hp.exists():
            h = pd.read_csv(hp).dropna(subset=["human_label"])
            if len(h):
                from sklearn.metrics import cohen_kappa_score
                j = h.merge(lab[["task", "instance_id", "writer", "reader", "label"]])
                kappa = cohen_kappa_score(j.label, j.human_label)
                c[("All | Label validation, J vs human (Cohen's κ)", "Missing-in-summary (% of failures)")] = f"κ = {kappa:.2f}"
                for col in ["Misread-summary (%)", "Wrong-in-summary (%)", "Reader-planning (%)", "Other (%)"]:
                    c[("All | Label validation, J vs human (Cohen's κ)", col)] = "—"
                print(f"[E8] κ = {kappa:.2f} (gate ≥ 0.6)")
        write_cells("T16", c)


# ---- E9 ----------------------------------------------------------------------------------------
def _session_bm25(inst):
    from ..tasks.longmemeval import render_session
    from ..tasks.musique import BM25
    docs = [render_session(s) for s in inst.history]
    return docs, BM25(docs)


def E9(stage="all", workers=64):
    out = config.RESULTS / "E9" / "content.jsonl"
    if stage in ("all", "content"):
        from .. import tasks
        llm = LLM()
        insts = {t: _insts(t) for t in config.TASKS}
        done = io.done_keys(out, ("condition", "task", "instance_id", "writer", "budget"))
        sm = []
        for e in ["E4", "E7", "E10", "E14"]:
            if config.Paths(e).summaries.exists():
                sm += list(io.read(config.Paths(e).summaries))
        jobs = [s for s in sm if (s["condition"], s["task"], s["instance_id"], s["writer"], s["budget"]) not in done
                and s["instance_id"] in insts[s["task"]]]
        jobs = list({(s["condition"], s["task"], s["instance_id"], s["writer"], s["budget"]): s for s in jobs}.values())
        print(f"[E9] content checks for {len(jobs)} summaries")

        def do(s):
            inst = insts[s["task"]][s["instance_id"]]
            hits = [judge.fact_in_text(llm, f, s["text"]) for f in inst.key_facts]
            cl = judge.claims(llm, s["text"])
            if s["task"] == "longmemeval":
                docs, bm = _session_bm25(inst)
                sup = [judge.supported(llm, c, "\n\n".join(docs[i] for i in bm.top(c, 3))) for c in cl]
            else:
                src = tasks.get(s["task"]).material(inst)
                sup = [judge.supported(llm, c, src) for c in cl]
            if s["text"].strip():
                hall = float(1 - np.mean(sup)) if sup else None
            else:
                hall = 0.0
            io.append(out, {"condition": s["condition"], "task": s["task"], "instance_id": s["instance_id"],
                            "writer": s["writer"], "budget": s["budget"], "fact_hits": hits,
                            "kfr": float(np.mean(hits)) if hits else None, "n_claims": len(cl),
                            "hall": hall})

        _check_pmap(pmap(do, jobs, workers, "E9 content"), "E9 content")
        todo = config.RESULTS / "E9" / "human_facts.csv"
        key_path = config.RESULTS / "E9" / "human_facts_key.csv"
        if not todo.exists():
            key_rows, sheet_rows = [], []
            rng = random.Random(13)
            cont = [d for d in io.read(out) if d["condition"] == SC_DEFAULT and d["budget"] == "medium"]
            sm_idx = {(s["task"], s["instance_id"], s["writer"]): s["text"] for s in sm
                      if s["condition"] == SC_DEFAULT and s["budget"] == "medium"}
            eligible = [d for d in cont if insts[d["task"]][d["instance_id"]].key_facts]
            for idx, d in enumerate(rng.sample(eligible, min(100, len(eligible)))):
                inst = insts[d["task"]][d["instance_id"]]
                i = rng.randrange(len(inst.key_facts))
                item_id = f"kfr-{idx:03d}"
                key_rows.append({"item_id": item_id, "task": d["task"], "instance_id": d["instance_id"],
                                 "writer": d["writer"], "fact_index": i, "judge": int(d["fact_hits"][i])})
                sheet_rows.append({"item_id": item_id, "fact": inst.key_facts[i],
                                   "summary": sm_idx[(d["task"], d["instance_id"], d["writer"])], "human": ""})
            if sheet_rows:
                todo.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(key_rows).to_csv(key_path, index=False)
                pd.DataFrame(sheet_rows).to_csv(todo, index=False)
                print(f"[E9] blinded fact-validation sheet prepared: {todo} (key: {key_path}); κ goes to T17")
    if stage in ("all", "score"):
        cont = pd.DataFrame(list(io.read(out)))
        if cont.empty:
            raise RuntimeError(f"[E9] no content checks in {out}; run --stage content first")
        base = cont[(cont.condition == SC_DEFAULT) & (cont.budget == "medium")]
        sm4 = summaries("E4")
        sm4 = sm4[(sm4.condition == SC_DEFAULT) & (sm4.budget == "medium") & sm4.writer.isin(M)]
        expected_e9 = set(zip(sm4.task, sm4.instance_id, sm4.writer))
        actual_e9 = set(zip(base.task, base.instance_id, base.writer))
        missing_e9 = expected_e9 - actual_e9
        if missing_e9:
            raise RuntimeError(f"[E9] missing {len(missing_e9)} content checks for E4 summaries; complete --stage content first")
        base_primary = primary_lme(base)
        c17 = {}
        for m in M:
            for t in config.TASKS:
                b = base_primary[(base_primary.writer == m) & (base_primary.task == t)]
                c17[(NAME[m], f"KFR {LBL[t]} (%)")] = mx.pct(b.kfr.mean())
                c17[(NAME[m], f"HALL {LBL[t]} (%)")] = mx.pct(b.hall.mean())
        df = runs("E4")
        c18 = {}
        for t in config.TASKS:
            d = sel(df, t, "default", "medium", exclude_lme_abs=True)
            st = matrix_stats(d, M)
            c18[(LBL[t], "Δ_self, raw (pp)")] = mx.pp(st["dself"])
            b = base_primary[(base_primary.task == t) & base_primary.writer.isin(M)]
            grp = b.dropna(subset=["kfr"]).groupby("instance_id")
            writer_counts = grp.writer.nunique()
            min_kfr = grp.kfr.min()
            full_ids = set(min_kfr[(writer_counts == len(M)) & (min_kfr >= 1.0)].index)
            c18[(LBL[t], "Instances where all 6 writers have KFR = 100%")] = str(len(full_ids))
            if len(full_ids) >= 20:
                s2 = matrix_stats(d[d.instance_id.isin(full_ids)], M)
                c18[(LBL[t], "Δ_self on that subset (pp) [95% CI]")] = mx.pct_ci(s2["dself"], s2["ci"], signed=True)
            else:
                c18[(LBL[t], "Δ_self on that subset (pp) [95% CI]")] = "—"
        write_cells("T18", c18)
        hp = config.RESULTS / "E9" / "human_facts.csv"
        key_path = config.RESULTS / "E9" / "human_facts_key.csv"
        if hp.exists():
            raw_sheet = pd.read_csv(hp)
            unblinded = sorted({"judge", "writer"} & set(raw_sheet.columns))
            if unblinded:
                raise ValueError(f"[E9] {hp} must be blinded; found unblinded column(s): {unblinded}")
            if not key_path.exists():
                raise RuntimeError(f"[E9] missing blinding key {key_path} for {hp}; regenerate blinded sheet before scoring")
            h = raw_sheet.merge(pd.read_csv(key_path), on="item_id", validate="one_to_one")
            h = h.dropna(subset=["human"])
            if len(h):
                if not all(set(h[col]) <= {0, 1} for col in ["judge", "human"]):
                    raise ValueError("KFR annotations must be 0 or 1")
                from sklearn.metrics import cohen_kappa_score
                k = float(cohen_kappa_score(h.judge.astype(int), h.human.astype(int)))
                passed = bool(len(h) == 100 and np.isfinite(k) and k >= 0.7)
                c17[(T17_VAL_ROW, "KFR T1 ALF (%)")] = f"κ = {k:.2f} (n={len(h)}/100, {'Y' if passed else 'N'})"
                (config.RESULTS / "E9" / "human_facts_kappa.json").write_text(
                    json.dumps({"n": int(len(h)), "required": 100, "kappa": k, "gate": 0.7, "passed": passed}, indent=2) + "\n"
                )
        write_cells("T17", c17)
        extra = base[["task", "instance_id", "writer", "kfr", "hall"]]
        export_glmm(df[(df.condition == "default") & (df.budget == "medium")], config.Paths("E9").dir / "glmm_input.csv",
                    extra.merge(pd.concat([inst_meta(t) for t in config.TASKS]), how="left"))
        print("[E9] now run: Rscript analysis/glmm.R E9")


# ---- E11 ---------------------------------------------------------------------------------------
def E11(stage="all", workers=64):
    from .. import attribution, stylometry
    sm = summaries("E4")
    sm = sm[(sm.budget == "medium") & (sm.condition == SC_DEFAULT) & sm.writer.isin(M)]
    order = ["task", "instance_id", "writer"]
    sm = sm.sort_values(order).reset_index(drop=True)
    para = summaries("E10") if config.Paths("E10").summaries.exists() else pd.DataFrame()
    if not para.empty:
        para = para[para.budget == "medium"]
        if len(para):
            para_order = ["task", "transform", "instance_id", "writer"] if "transform" in para.columns else order
            para = para.sort_values(para_order).reset_index(drop=True)
    outdir = config.RESULTS / "E11"
    outdir.mkdir(exist_ok=True)
    c20, attr_by_cond = {}, {}
    if stage in ("all", "ngram"):
        for t in [*config.TASKS, None]:
            d = sm if t is None else sm[sm.task == t]
            extra = {}
            if t is not None and len(para) and "transform" in para.columns:
                for tr in ["P1", "P2"]:
                    pc = para[(para.task == t) & (para["transform"] == tr)]
                    if len(pc):
                        extra[tr] = (list(pc.text), list(pc.writer), attribution.instance_groups(pc))
            rep, _ = attribution.char_ngram_cv(list(d.text), list(d.writer), attribution.instance_groups(d), test_texts=extra)
            row = f"Char n-gram LR | {'All tasks' if t is None else LBL[t]} original"
            _fill_attr(c20, row, rep)
            if t is not None:
                attr_by_cond[f"{t}|{SC_DEFAULT}"] = rep["accuracy"]
                for tr, report in rep["extra"].items():
                    attr_by_cond[f"{t}|default|{tr}|S|words|t0.0"] = float(report["accuracy"])
        (outdir / "attribution_by_condition.json").write_text(json.dumps(attr_by_cond, indent=1))
    if stage in ("all", "modernbert"):
        for t in [*config.TASKS, None]:
            d = sm if t is None else sm[sm.task == t]
            extra = {}
            if t is None and len(para) and "transform" in para.columns:
                for tr in ["P1", "P2"]:
                    pc = para[para["transform"] == tr]
                    if len(pc):
                        extra[f"para_{tr}"] = (list(pc.text), list(pc.writer), attribution.instance_groups(pc))
            acfg = config.load("analysis")["attribution"]
            reps = attribution.modernbert_cv(list(d.text), list(d.writer), attribution.instance_groups(d), test_texts=extra,
                                            model=acfg["model"], revision=acfg["revision"])
            _fill_attr(c20, f"ModernBERT | {'All tasks' if t is None else LBL[t]} original", reps["cv"])
            for tr in ["P1", "P2"]:
                if f"para_{tr}" in reps:
                    _fill_attr(c20, f"ModernBERT | All tasks, paraphrased by {tr}", reps[f"para_{tr}"])
            if t is None:
                (outdir / "modernbert_confusion.json").write_text(json.dumps(reps["cv"], indent=1, default=float))
    if c20:
        write_cells("T20", c20)
    if stage in ("all", "style"):
        feats = pd.DataFrame([{**stylometry.features(x), "writer": w, "task": t, "instance_id": i}
                              for x, w, t, i in zip(sm.text, sm.writer, sm.task, sm.instance_id)])
        c21 = {}
        for m in M:
            f = feats[feats.writer == m]
            for col in stylometry.FEATURES:
                c21[(NAME[m], col)] = mx.num(f[col].mean(), 2)
        if len(para) and "transform" in para.columns:
            p1 = para[para["transform"] == "P1"]
            if len(p1):
                pf = pd.DataFrame([stylometry.features(x) for x in p1.text])
                for col in stylometry.FEATURES:
                    c21[("P1 paraphrases (reference)", col)] = mx.num(pf[col].mean(), 2)
        write_cells("T21", c21)
        # per-run feature distances for the R model (last row of T21)
        own = feats.groupby(["task", "writer"])[stylometry.FEATURES].mean()
        df = runs("E4")
        df = df[(df.condition == "default") & (df.budget == "medium")].merge(feats, on=["task", "instance_id", "writer"])
        for i, col in enumerate(stylometry.FEATURES):
            ref = own[col].reindex(list(zip(df.task, df.reader))).to_numpy()
            df[f"dist_f{i + 1}"] = np.abs(df[col].to_numpy() - ref)
        keep = ["task", "instance_id", "writer", "reader", "success"] + [f"dist_f{i + 1}" for i in range(len(stylometry.FEATURES))]
        df[keep].to_csv(outdir / "glmm_style.csv", index=False)
        print("[E11] now run: Rscript analysis/glmm.R E11   (fills the last row of T21)")


def _fill_attr(c, row, rep):
    c[(row, "Accuracy (%)")] = mx.pct(rep["accuracy"])
    c[(row, "Macro-F1")] = mx.num(rep["macro_f1"])
    for m in M:
        c[(row, f"Recall {m}")] = mx.pct(rep["recall"].get(m, float("nan")))
    c[(row, "Most confused pair")] = rep["confused"]


# ---- E12 ---------------------------------------------------------------------------------------
def E12(stage="all", workers=32):
    from ..surprisal import xsur
    out = config.RESULTS / "E12" / "xsur.jsonl"
    sm = summaries("E4")
    sm = sm[(sm.budget == "medium") & (sm.condition == SC_DEFAULT) & sm.writer.isin(M)]
    if stage in ("all", "logprobs"):
        llm = LLM()
        done = io.done_keys(out, ("task", "instance_id", "writer", "reader"))
        jobs = [(s, r) for s in sm.itertuples() for r in M if (s.task, s.instance_id, s.writer, r) not in done]

        def do(j):
            s, r = j
            io.append(out, {"task": s.task, "instance_id": s.instance_id, "writer": s.writer, "reader": r,
                            "xsur": xsur(llm, r, s.text)})

        _check_pmap(pmap(do, jobs, workers, "E12 logprobs"), "E12 logprobs")
    if stage in ("all", "score"):
        x = pd.DataFrame(list(io.read(out)))
        if x.empty:
            raise RuntimeError(f"[E12] no xsur measurements in {out}; run --stage logprobs first")
        expected_e12 = {(s.task, s.instance_id, s.writer, r) for s in sm.itertuples() for r in M}
        actual_e12 = set(zip(x.task, x.instance_id, x.writer, x.reader))
        missing_e12 = expected_e12 - actual_e12
        if missing_e12:
            raise RuntimeError(f"[E12] missing {len(missing_e12)} xsur rows in {out}; complete --stage logprobs before scoring")
        # C4: exclude LME _abs items BEFORE z-scoring xsur within reader so primary mediation is unshifted.
        x = primary_lme(x).copy()
        x["xsur_z"] = x.groupby("reader").xsur.transform(lambda v: (v - v.mean()) / v.std())
        Z = x.groupby(["writer", "reader"]).xsur_z.mean().unstack().reindex(index=M, columns=M)
        c = {}
        for w in M:
            for r in M:
                c[(w, r)] = mx.num(Z.loc[w, r], 2)
            c[(w, "Row mean")] = mx.num(Z.loc[w].mean(), 2)
        ranks = [int(Z[r].rank().loc[r]) for r in M]
        for r, k in zip(M, ranks):
            c[("Rank of own text within column (1 = most familiar)", r)] = str(k)
        c[("Rank of own text within column (1 = most familiar)", "Row mean")] = f"Mean rank = {np.mean(ranks):.2f}"
        write_cells("T22", c)
        # mediation input: runs + xsur_z + style distance from the attribution confusion matrix
        df = runs("E4")
        df_base = primary_lme(df[(df.condition == "default") & (df.budget == "medium")])
        df = df_base.merge(
            x[["task", "instance_id", "writer", "reader", "xsur_z"]], on=["task", "instance_id", "writer", "reader"]
        )
        if len(df) != len(df_base):
            raise RuntimeError(f"[E12] xsur merge dropped {len(df_base) - len(df)} E4 runs; check missing keys")
        conf_p = config.RESULTS / "E11" / "modernbert_confusion.json"
        if conf_p.exists():
            rep = json.loads(conf_p.read_text())
            labs, cm = rep["labels"], np.array(rep["confusion"], dtype=float)
            rate = cm / cm.sum(axis=1, keepdims=True)
            sym = (rate + rate.T) / 2
            d = 1 - sym
            np.fill_diagonal(d, 0)
            idx = {l: i for i, l in enumerate(labs)}
            df["dist"] = [d[idx[w], idx[r]] for w, r in zip(df.writer, df.reader)]
        export_glmm(df.rename(columns={"xsur_z": "xsur"}), config.Paths("E12").dir / "mediation_input.csv")
        print("[E12] now run: python analysis/mediation.py  and  Rscript analysis/glmm.R E12")
