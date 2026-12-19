"""Advance ready Tier-2 stages once, or poll with --watch. Defaults to a read-only preview.

Run on the coordinator sharing the idle_pool filesystem. A write pass serializes
decisions with other coordinators. Job names, saved cohorts and actual table cells
determine readiness, so partial and split-condition submissions can resume.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stdout
import csv
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, protocol, run, tables
from idiolects.experiments import analyses, cells
from idiolects.schemas import RUN_KEY, io
from scripts import enqueue_e7 as e7, enqueue_e10 as e10, enqueue_e14 as e14
from scripts import enqueue_e16 as e16, enqueue_e17 as e17, enqueue_msq_intervention as eq18
from scripts.enqueue_e11_e12 import build_e11_specs
from scripts.run_e7_seed import score_e7_paired, validate_e7_complete
from scripts.run_e8_msq_sensitivity import (
    _output_paths as _e8_sens_paths, build_e8_msq_sens_spec, default_e8_dir, score_msq_sensitivity,
)
from scripts.run_e10_paraphrase import score_e10_paired, validate_e10_complete
from scripts.run_e11_post_e10_safe import run_e11_post_e10_safe
from scripts.run_e16_prep import (
    AGENT_TASKS, LME, VARIANTS, checked_rows, cohort, finalize_source, locked, matrix_keys, seed_e16_from_e4,
)
from scripts.run_msq_reserve_intervention import default_e18_dir, run_build_controlled, score_intervention
from scripts.tier2_common import (
    DEFAULT_TIER2_N_ITEMS as N, OPS_DIR, add_dry_run_flags, default_server_runtime, find_rscript,
    verify_e4_complete, verify_lme_run_keys, verify_model_det_passed, verify_release_gates, write_specs,
)

P1 = ("para_P1",)


def table_complete(tid, *, rows=None, cols=None):
    path = config.RESULTS / "cells" / f"{tid}.csv"
    if not path.is_file():
        return False
    spec = tables.SPECS[tid]
    with path.open(newline="") as stream:
        filled = {(x["row"], x["col"]) for x in csv.DictReader(stream) if (x["value"] or "").strip()}
    labels = [spec.row_key(r) for r in spec.rows] if rows is None else rows
    columns = spec.cols[spec.n_label_cols:] if cols is None else cols
    return all((r, c) in filled or (r, c) in spec.fixed for r in labels for c in columns)


def e9_content_complete():
    path = config.RESULTS / "E9/content.jsonl"
    if not path.is_file():
        return False
    matrix = config.model_group("matrix")
    expected = set()
    for t in config.TASKS:
        ids = [i["instance_id"] for i in io.read(config.DATA / "instances" / t / "test.jsonl")]
        if len(set(ids)) != config.task_cfg(t)["n_test"] or len(set(ids)) != len(ids):
            return False
        expected.update((t, iid, w) for iid in ids for w in matrix)
    seen = set()
    for row in io.read(path):
        if row.get("condition") != analyses.SC_DEFAULT or row.get("budget") != "medium":
            continue
        key = (row["task"], row["instance_id"], row["writer"])
        if key in seen or key not in expected or not protocol.matches_versions(row):
            return False
        seen.add(key)
    return seen == expected


def require_test_splits(selected):
    # Several native validators use config.instances_path(), which creates the
    # parent on lookup. Check existence first, including on an empty replica.
    for t in selected:
        path = config.DATA / "instances" / t / "test.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen test split {path}")


def _e7_n_items() -> int | None:
    root = config.RESULTS / "E7"
    for t in config.TASKS:
        path = root / f"protocol_{t}.json"
        if path.is_file():
            manifest = json.loads(path.read_text())
            if "smoke_limit" in manifest:
                return manifest["smoke_limit"]
    seed = root / "medium_seed_manifest.json"
    return json.loads(seed.read_text()).get("n_items") if seed.is_file() else None


def _e7_tables_complete(n_items):
    labels = list(config.TASK_LABEL.values())
    delta_cols = [f"Δ_self(r) {label} (pp)" for label in labels]
    aggregate = ["Small readers, mean", "Large readers, mean", "self × reader_size, logit [95% CI] (p)"]
    if not (table_complete("T13") and table_complete("T14", rows=tables.MNAMES)
            and table_complete("T14", rows=aggregate, cols=delta_cols)):
        return False
    # Empty subgroups have no T15 point estimate, even after a successful score.
    subgroups = set()
    for task in config.TASKS:
        for item in islice(io.read(config.DATA / "instances" / task / "test.jsonl"), n_items):
            meta = item["meta"]
            if task == "alfworld":
                subgroup = {"early": "Early cut (⅓)", "late": "Late cut (⅔)"}[meta["cut"]]
            elif task == "musique":
                subgroup = f"{meta['hops']}-hop"
            else:
                subgroup = meta["group"]
            subgroups.add(f"{config.TASK_LABEL[task]} | {subgroup}")
    return bool(subgroups) and table_complete("T15", rows=subgroups)


def _e14_tables_complete():
    spec = tables.SPECS["T25"]
    value_cols = [c for c in spec.cols[spec.n_label_cols:] if c != "KFR (%)"]
    if not table_complete("T25", cols=value_cols):
        return False
    if table_complete("T25", cols=["KFR (%)"]):
        return True
    arms = {analyses.SC_DEFAULT: "Default", e10.E10_COND_TO_SCOND["para_P1"]: "Neutral rewrite (P1)",
            e14.E14_COND_TO_SCOND["schema"]: "Schema", e14.E14_COND_TO_SCOND["stranger"]: "Stranger prompt"}
    keep = {t: {i["instance_id"] for i in islice(io.read(config.DATA / "instances" / t / "test.jsonl"), N)}
            for t in config.TASKS}
    available = set()
    for r in io.read(config.RESULTS / "E9/content.jsonl"):
        task, iid, arm = r["task"], r["instance_id"], arms.get(r["condition"])
        if (arm and r["budget"] == "medium" and r["writer"] in cells.M and iid in keep.get(task, ())
                and not (task == LME and iid.endswith("_abs")) and protocol.matches_versions(r)):
            available.add(f"{config.TASK_LABEL[task]} | {arm}")
    return table_complete("T25", rows=available, cols=["KFR (%)"])


def _external(cmd):
    env = dict(os.environ, IDIOLECTS_RESULTS=str(config.RESULTS.resolve()), IDIOLECTS_DATA=str(config.DATA.resolve()))
    subprocess.run(cmd, check=True, cwd=ROOT, env=env, stdout=sys.stderr)


def _find_rscript() -> Path:
    executable = find_rscript(ROOT)
    if executable is None:
        raise FileNotFoundError("Could not find Rscript. Set RSCRIPT_BIN to the executable path.")
    return executable


def glmm(exp):
    _external([str(_find_rscript()), "analysis/glmm.R", exp])


def make_tables():
    _external([sys.executable, "-m", "idiolects.make_tables"])


def _render_due():
    paths = list((config.RESULTS / "cells").glob("T*.csv"))
    target = config.RESULTS / "tables/ALL.md"
    return bool(paths) and (not target.is_file() or any(p.stat().st_mtime_ns > target.stat().st_mtime_ns for p in paths))


class Coordinator:
    def __init__(self, ops, queue, write):
        self.ops, self.queue, self.write = ops, queue, write
        self.actions, self.errors = [], []
        self.release_verified = False
        self.scored = False

    def done(self, specs):
        return bool(specs) and all(self.state(s["name"]) == "done" for s in specs)

    def still_running(self, specs):
        return any(self.known(s["name"]) and self.state(s["name"]) != "done" for s in specs)

    def matrix_finished(self, exp, cfg, reads):
        if self.done(reads):
            return True
        if self.still_running(reads):
            return False
        # Reader status directories can be archived. Only enter the full,
        # exact-key scorer once enough records exist to form the whole matrix.
        expected = (cfg["n_per_task"] * len(cfg["tasks"]) * len(cfg["budgets"]) * len(cfg["writers"])
                    * len(cfg["readers"]) * sum(c.n_samples for c in cfg["conditions"]))
        return sum(1 for _ in io.read(config.RESULTS / exp / "runs.jsonl")) >= expected

    def state(self, name):
        path = self.ops / name / "status.json"
        return json.loads(path.read_text())["state"] if path.is_file() else None

    def known(self, name):
        return (self.queue / (name + ".json")).exists() or (self.ops / name / "status.json").exists()

    def matching(self, prefix):
        return ({p.stem for p in self.queue.glob(prefix + "*.json")} |
                {p.parent.name for p in self.ops.glob(prefix + "*/status.json")})

    def verify_release(self):
        if self.write and not self.release_verified:
            verify_release_gates()
            verify_e4_complete(ops_dir=self.ops)
            self.release_verified = True

    def submit(self, specs, verify):
        missing = [s for s in specs if not self.known(s["name"])]
        if not missing:
            return
        verify()
        self.verify_release()
        if self.write:
            # A manual submission may arrive during verification. Publish complete
            # files without replacing its spec, priority, or disabled state.
            self.queue.mkdir(parents=True, exist_ok=True)
            added = []
            with tempfile.TemporaryDirectory(dir=self.queue, prefix=".advance-") as tmp:
                write_specs(missing, Path(tmp))
                for spec in missing:
                    filename = spec["name"] + ".json"
                    try:
                        os.link(Path(tmp) / filename, self.queue / filename)
                    except FileExistsError:
                        continue
                    added.append(spec)
            missing = added
        if missing:
            self.actions.append({"action": "enqueue", "jobs": [s["name"] for s in missing]})

    def judges(self, exp, reads, specs, conditions, budgets, *, n_items=N, **roster):
        if not self.done(reads):
            return

        def verify():
            require_test_splits((LME,))
            verify_lme_run_keys(exp=exp, conditions=conditions, budgets=budgets, n_items=n_items, **roster)
            if exp == "E10":
                verify_model_det_passed(("P1",))
            elif exp == "E16_R6":
                verify_model_det_passed(("X1",))

        self.submit(specs, verify)

    def score(self, label, complete, execute, *, preview=None, renders_tables=True):
        # Remember an interrupted Python/R sequence even if it wrote some cells.
        pending = self.ops / "advance_tier2" / (label + ".pending")
        if not pending.exists() and complete():
            return
        if self.write:
            pending.parent.mkdir(parents=True, exist_ok=True)
            pending.touch()
            execute()
            pending.unlink()
        elif preview:
            exp = "E10" if label == "E10_para_P1" else label
            path = config.RESULTS / exp / "runs.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"Missing reader runs {path}")
            require_test_splits(config.TASKS)
            preview()
        if renders_tables:
            self.scored = True
        self.actions.append({"action": "score", "stage": label})

    def e9(self):
        def complete():
            if not (table_complete("T17", rows=tables.MNAMES) and table_complete("T18")):
                return False
            human = config.RESULTS / "E9/human_facts.csv"
            if not human.is_file():
                return True
            with human.open(newline="") as stream:
                annotated = sum(bool((r.get("human") or "").strip()) for r in csv.DictReader(stream))
            if not annotated:
                return True
            kappa = human.with_name("human_facts_kappa.json")
            return (table_complete("T17", rows=[analyses.T17_VAL_ROW], cols=["KFR T1 ALF (%)"])
                    and kappa.is_file() and json.loads(kappa.read_text())["n"] == annotated)

        def execute():
            analyses.E9(stage="score")
            glmm("E9")

        if not complete() or (self.ops / "advance_tier2/E9.pending").exists():
            if e9_content_complete():
                self.score("E9", complete, execute)

    def e10(self):
        reads = e10.build_e10_read_specs(conditions=P1)
        judges = e10.build_e10_judge_specs(conditions=P1, priority=61)
        self.judges("E10", reads, judges, P1, ("medium",), n_items=N)
        if not self.done(judges):
            return
        # Either a P1-only or a combined P1/P2 shard evaluates this writer's P1 summaries.
        p1 = e10.build_e10_kfr_specs(conditions=P1)
        joint = e10.build_e10_kfr_specs(conditions=e10.E10_CONDITIONS)
        if not all(self.state(a["name"]) == "done" or self.state(b["name"]) == "done" for a, b in zip(p1, joint)):
            return
        if self.still_running(reads):
            return
        p1_rows = [f"{t} | {arm}" for t in config.TASK_LABEL.values() for arm in ("Original", "Paraphrased by P1")]
        ngram_rows = [tables.SPECS["T20"].row_key(r) for r in tables.SPECS["T20"].rows if r[0] == "Char n-gram LR"]

        def complete():
            return (table_complete("T19", rows=p1_rows) and table_complete("T20", rows=ngram_rows)
                    and table_complete("T21", rows=["P1 paraphrases (reference)"]))

        def execute():
            # T19 reads the attribution file produced by E11.
            validate_e10_complete(conditions=P1, n_items=N)
            attr = config.RESULTS / "E11/attribution_by_condition.json"
            values = json.loads(attr.read_text()) if attr.exists() else {}
            if (not table_complete("T20", rows=ngram_rows)
                    or not table_complete("T21", rows=["P1 paraphrases (reference)"])
                    or any(f"{t}|{sc}" not in values for t in config.TASKS
                           for sc in (analyses.SC_DEFAULT, e10.E10_COND_TO_SCOND["para_P1"]))):
                run_e11_post_e10_safe(stage="all")
            score_e10_paired(conditions=P1, n_items=N)

        self.score("E10_para_P1", complete, execute, preview=lambda: validate_e10_complete(conditions=P1, n_items=N))
        # The P1 row in T20 belongs to ModernBERT. Its earlier E11 done_file
        # covers the original corpus, so use a separate post-P1 queue identity.
        if not table_complete("T20", rows=["ModernBERT | All tasks, paraphrased by P1"]):
            spec, = build_e11_specs()
            if self.known(spec["name"]):
                state = self.state(spec["name"])
                prior = config.RESULTS / "E11/modernbert_confusion.json"
                original_done = prior.is_file() and json.loads(prior.read_text()).get("confusion")
                if state == "running" or (state != "done" and not original_done):
                    return
            spec["name"] = "e11_modernbert_post_e10_para_P1"
            spec.pop("done_file")
            spec.pop("done_key")
            self.submit([spec], lambda: None)

    def e14(self):
        conds = e14.E14_CONDITIONS
        judges = [e14.build_e14_judge_specs(conditions=(c,), priority=62)[0] for c in conds]
        self.judges("E14", e14.build_e14_read_specs(tasks=(LME,)), judges, conds, ("medium",), n_items=N)
        if not self.done(judges) or self.still_running(e14.build_e14_read_specs()):
            return
        kfr = self.matching("e14_kfr_")
        if any(self.state(n) != "done" for n in kfr):
            return
        if not (config.RESULTS / "E10/runs.jsonl").is_file():
            return

        # T25 requires the complete E10/P1 cohort and its judge labels.
        if self.still_running(e10.build_e10_read_specs(conditions=P1)):
            return
        if self.still_running(e10.build_e10_judge_specs(conditions=P1)):
            return
        self.score("E14", _e14_tables_complete, lambda: e14.score_e14_paired(n_items=N),
                   preview=lambda: e14.verify_e14_complete(n_items=N))

    def e7(self):
        e7_n = _e7_n_items()
        judges = e7.build_e7_judge_specs(priority=63)
        self.judges("E7", e7.build_e7_read_specs(tasks=(LME,), n_items=e7_n), judges,
                    ("default",), e7.E7_BUDGETS, n_items=e7_n)

        def execute():
            score_e7_paired(n_items=e7_n)
            glmm("E7")

        if self.done(judges) and not self.still_running(e7.build_e7_read_specs(n_items=e7_n)):
            self.score("E7", lambda: _e7_tables_complete(e7_n), execute,
                       preview=lambda: validate_e7_complete(n_items=e7_n))

    def e16(self, variant):
        exp = f"E16_{variant}"
        root = config.RESULTS / exp
        if not root.is_dir() and not self.matching(exp.lower() + "_"):
            return
        cfg = run.exp_cfg("E16", variant)
        cond, = cfg["conditions"]

        def complete():
            return table_complete("T27", rows=[e16.REFERENCE_ROW, cells.R_ROWS[variant]])

        # R3 and optional API arms can have independently submitted reader shards.
        # The full configured sample/key set is authoritative for those submissions.
        if variant not in VARIANTS:
            reads = [{"name": n} for n in self.matching(exp.lower() + "_read_")]
            judges = e16.build_e16_judge_specs(variant)
            if self.done(judges) and (complete() or self.matrix_finished(exp, cfg, reads)):
                self.score(exp, complete, lambda: e16.score_e16(variant, write=True),
                           preview=lambda: e16.score_e16(variant))
                return
            if not self.done(reads):
                return

            def verify_reads():
                arm = cohort(cfg, cfg["tasks"], cond.source)
                keys = matrix_keys(arm, cond.name, cfg["writers"], cfg["readers"], samples=cond.n_samples)
                checked_rows(root / "runs.jsonl", RUN_KEY, keys, strict_tasks=True, judged=False)

            self.submit(judges, verify_reads)
            return
        reuse = e16.reuse_r2_lme(variant, config.TASKS)
        judges = e16.build_e16_judge_specs(variant, reuse_lme=reuse)
        labeled = self.done(judges) or (reuse and all((root / f"protocol_{t}.json").is_file() for t in config.TASKS))
        if labeled and (complete() or self.matrix_finished(exp, cfg, e16.build_e16_read_specs(variant, reuse_lme=reuse))):
            self.score(exp, complete, lambda: e16.score_e16(variant, write=True),
                       preview=lambda: e16.score_e16(variant))
            return
        if variant == "R6":
            det_jobs = sorted(self.matching("e16_r6_det_"))
            det = config.RESULTS / "E0/model_X1_det.json"
            if det_jobs and det.is_file() and not any(self.state(n) in ("waiting", "running", None) for n in det_jobs):
                det_info = json.loads(det.read_text())
                if not det_info.get("passed") and int(det_info.get("max_num_seqs", 4)) > 1:
                    self.submit(e16.build_e16_det_specs(x1_max_seqs=1), lambda: None)
                    return
                if det_info.get("passed") is True:
                    r6_seqs = min(4, int(det_info["max_num_seqs"]))
                    r6_writers = e16.build_e16_write_specs("R6", x1_max_seqs=r6_seqs)

                    def prepare_r6_write(s=r6_seqs):
                        require_test_splits(config.TASKS)
                        verify_model_det_passed(("X1",), required_max_num_seqs={"X1": s})
                        if self.write:
                            seed_e16_from_e4("R6", config.TASKS, write=True)

                    self.submit(r6_writers, prepare_r6_write)
        elif variant == "R2":
            src_jobs = sorted(self.matching("e16_r2_source_"))
            has_alf = "e16_r2_source_alfworld" in src_jobs
            has_msq = any(n.startswith("e16_r2_source_musique_shard_") for n in src_jobs)
            if has_alf and has_msq and all(self.state(n) == "done" for n in src_jobs):
                r2_writers = e16.build_e16_write_specs("R2", reuse_lme=reuse)

                def prepare_r2_write():
                    finalize_source(AGENT_TASKS, write=self.write)
                    if self.write and reuse:
                        seed_e16_from_e4("R2", config.TASKS, write=True)

                self.submit(r2_writers, prepare_r2_write)
        for task in config.TASKS:
            seqs = 4
            if variant == "R6":
                spec = self.queue / f"e16_r6_write_{task}_X1.json"
                det = config.RESULTS / "E0/model_X1_det.json"
                if spec.is_file():
                    seqs = json.loads(spec.read_text())["max_num_seqs"]
                elif det.is_file():
                    seqs = min(seqs, json.loads(det.read_text())["max_num_seqs"])
            reads = e16.build_e16_read_specs(variant, (task,), reuse_lme=reuse, x1_max_seqs=seqs)
            writers = e16.build_e16_write_specs(variant, (task,), reuse_lme=reuse, x1_max_seqs=seqs)
            seeded = variant == "R5" and (root / f"protocol_{task}.json").is_file()
            if reads and (self.done(writers) or seeded):
                def verify_read(t=task, s=seqs):
                    e16.verify_read_inputs(variant, (t,))
                    if variant == "R6":
                        verify_model_det_passed(("X1",), required_max_num_seqs={"X1": s})

                self.submit(reads, verify_read)
        if judges:
            self.judges(exp, e16.build_e16_read_specs(variant, (LME,)), judges, (cond.name,), ("medium",),
                        n_items=N, writers=cfg["writers"], readers=cfg["readers"])

    def e18(self):
        edir = default_e18_dir()
        if not edir.is_dir() and not self.matching("e18_"):
            return
        writes = eq18.build_e18_write_specs()
        reads = eq18.build_e18_read_specs()
        if self.done(writes):
            def prepare_e18_read():
                eq18.verify_write_natural_summaries(e18_dir=edir)
                if self.write:
                    run_build_controlled(out_dir=edir)
                    eq18.verify_all_read_summaries(e18_dir=edir)

            self.submit(reads, prepare_e18_read)
        if self.done(reads):
            done_fn = lambda: (edir / "summary.json").is_file() and (edir / "INTERVENTION_REPORT.md").is_file()
            self.score("E18", done_fn, lambda: score_intervention(out_dir=edir), renders_tables=False)

    def e8_sens(self):
        if not self.matching("e8_msq_taxonomy_sens"):
            return
        for hold_fixed in (False, True):
            spec = build_e8_msq_sens_spec(hold_prompt_fixed=hold_fixed)
            if self.state(spec["name"]) == "done":
                _, out_json = _e8_sens_paths(default_e8_dir(), hold_prompt_fixed=hold_fixed)
                self.score(spec["name"], out_json.is_file,
                           lambda hf=hold_fixed: score_msq_sensitivity(hold_prompt_fixed=hf),
                           renders_tables=False)

    def e17(self):
        root = config.RESULTS / "E17"
        if not root.is_dir() and not self.matching("e17_"):
            return

        def execute():
            protocol.validate_complete("E17")
            cells.E17()
            glmm("E17")

        if self.done(e17.build_e17_judge_specs()) and (
            table_complete("T28") or self.matrix_finished("E17", run.exp_cfg("E17"), e17.build_e17_read_specs())
        ):
            self.score("E17", lambda: table_complete("T28"), execute, preview=lambda: protocol.validate_complete("E17"))
            return
        active = [c for c in e17.E17_CONDITIONS if self.matching("e17_read_" + c + "_")]
        for cond in active or e17.E17_CONDITIONS:
            for task in config.TASKS:
                if (root / f"protocol_{task}.json").is_file():
                    def verify_seed():
                        require_test_splits((task,))
                        e17.verify_e17_seeded(tasks=(task,))
                    self.submit(e17.build_e17_read_specs(conditions=(cond,), tasks=(task,)), verify_seed)
            self.judges("E17", e17.build_e17_read_specs(conditions=(cond,), tasks=(LME,)),
                        e17.build_e17_judge_specs(conditions=(cond,)), (cond,), ("medium",), n_items=N)

    def advance(self):
        stages = [("E9", self.e9), ("E10", self.e10), ("E14", self.e14), ("E7", self.e7), ("E18", self.e18)]
        stages.extend((f"E16_{v}", lambda v=v: self.e16(v)) for v in config.load("experiments")["E16"]["variants"])
        stages.extend([("E17", self.e17), ("E8_msq_sens", self.e8_sens)])
        for label, stage in stages:
            try:
                stage()
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError, SystemExit) as exc:
                self.errors.append({"stage": label, "error": str(exc)})
        render_pending = self.ops / "advance_tier2/make_tables.pending"
        if self.scored or _render_due() or render_pending.exists():
            try:
                if self.write:
                    render_pending.parent.mkdir(parents=True, exist_ok=True)
                    render_pending.touch()
                    make_tables()
                    render_pending.unlink()
                self.actions.append({"action": "make_tables"})
            except (OSError, subprocess.CalledProcessError) as exc:
                self.errors.append({"stage": "make_tables", "error": str(exc)})
        return {"mode": "write" if self.write else "dry-run", "actions": self.actions, "errors": self.errors}


def advance_tier2_stages(*, write=False, ops_dir=OPS_DIR, queue_dir=None, results_dir=None):
    prior = config.RESULTS
    try:
        if results_dir is not None:
            config.RESULTS = Path(results_dir)
        ops = Path(ops_dir)
        with default_server_runtime(), (locked(ops / "advance_tier2.lock") if write else nullcontext()):
            return Coordinator(ops, Path(queue_dir) if queue_dir else ops / "queue", write).advance()
    finally:
        config.RESULTS = prior


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_dry_run_flags(ap)
    ap.add_argument("--ops-dir", type=Path, default=OPS_DIR)
    ap.add_argument("--queue-dir", type=Path, help="Defaults to OPS_DIR/queue.")
    ap.add_argument("--watch", action="store_true", help="Poll until interrupted.")
    ap.add_argument("--interval", type=float, default=60, help="Seconds between watch passes.")
    args = ap.parse_args()
    if args.interval <= 0:
        ap.error("--interval must be positive")
    while True:
        with redirect_stdout(sys.stderr):
            report = advance_tier2_stages(write=args.write, ops_dir=args.ops_dir, queue_dir=args.queue_dir)
        print(json.dumps(report), flush=True)
        if not args.watch:
            return int(bool(report["errors"]))
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
