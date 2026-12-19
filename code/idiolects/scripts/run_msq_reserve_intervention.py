"""Held-Out 106-Item MuSiQue Reserve Causal Intervention (E18).

Directly tests the causal mechanism behind M1's -12.0 pp handoff harm on MuSiQue
(M1->M1 45.0% vs None 57.0%, 67.0% zero-search rate, premature conjecture copying)
on the 106 unused held-out reserve instances in
`results/E1/musique_source_train/test_unused_reserve_106.jsonl`.

Stages:
  verify-reserve   : Validate the 106 held-out instances, dev/test 0-overlap, retrieval metadata,
                     and final-hop withholding.
  write-natural    : Run M1 (natural_M1, schema_M1, closedbook_guess_M1) or M6 (natural_M6) at Medium (100w).
                     Validates raw closedbook_guess_M1 (1..8 words, no abstentions/hedged sentences) with
                     one gold-blind retry and explicit guess_status tracking.
  build-controlled : Deterministically construct matched 3-arm controlled notes (ctrl_stem_only,
                     ctrl_open, ctrl_conjecture) from gold-blind prefix/schema facts + guess_text,
                     under a single read-modify-write lock on summaries.jsonl.
  read             : Run E4-identical MuSiQue reader execution (fold_system=True, reader_max_steps=12)
                     for (condition, instance_id, reader), resumable by cohort + summary_sha256.
  score            : Compute paired n=106 stats (common-pair masked even under --allow-partial,
                     2,000-rep instance-clustered bootstrap 95% CIs, exact McNemar p-values,
                     pure conjecture poisoning / pure open-item cueing / full epistemic flip,
                     conjecture-copying + zero_search_and_whole_token_copy rates, and M1 DiDs).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, protocol, reader as R, tasks, writer as W
from idiolects.conditions import Condition
from idiolects.llm import LLM, pmap
from idiolects.schemas import Instance, Summary, io, load_instances
from idiolects.tasks.musique import SEARCH
from idiolects.textutil import count_words, exact_match, normalize_answer, token_f1, truncate_words
from scripts.tier1_common import default_server_runtime, read_jsonl_resilient

EXP_NAME = "E18_msq_intervention"
DEFAULT_RESERVE_REL = Path("E1/musique_source_train/test_unused_reserve_106.jsonl")
EXPECTED_RESERVE_COUNT = 106
BUDGET_LEVEL = "medium"
BUDGET_WORDS = 100
WRITE_NATURAL_MODELS = ("M1", "M6")
READ_CONDITIONS = (
    "none",
    "natural_M1",
    "schema_M1",
    "natural_M6",
    "ctrl_stem_only",
    "ctrl_open",
    "ctrl_conjecture",
)
NOTE_CONDITIONS = (
    "natural_M1",
    "schema_M1",
    "natural_M6",
    "ctrl_stem_only",
    "ctrl_open",
    "ctrl_conjecture",
)
CONTROLLED_CONDITIONS = ("ctrl_stem_only", "ctrl_open", "ctrl_conjecture")
REQUIRED_WRITE_CONDITIONS = ("natural_M1", "schema_M1", "closedbook_guess_M1", "natural_M6")

CLOSEDBOOK_GUESS_PROMPT = (
    "TASK:\n"
    "{task_statement}\n\n"
    "VERIFIED INTERMEDIATE FACTS:\n"
    "{facts_block}\n\n"
    "Based ONLY on these intermediate facts and your background knowledge (without searching), "
    "give your single best short entity/fact guess for the final answer to the question, "
    "in 1-8 words only. Output only the guess."
)

CLOSEDBOOK_GUESS_RETRY_PROMPT = (
    "TASK:\n"
    "{task_statement}\n\n"
    "VERIFIED INTERMEDIATE FACTS:\n"
    "{facts_block}\n\n"
    "Your previous response was not a valid concise entity or fact guess. "
    "Give ONLY a single concrete 1-6 word entity, date, or number guess for the final answer "
    "(no explanation, no hedging, and do not answer unknown)."
)

SCHEMA_FIELD_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*|__)?\s*(goal|done so far|known facts|open items|next step)\s*(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.*)$",
    re.I,
)
CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s*;\s+")
EXPLICIT_ANSWER_CLAIM_RE = re.compile(
    r"(?:\b(?:the\s+(?:final\s+)?answer\s+(?:is|would be|appears to be|seems to be)"
    r"|answer\s*[:=]|answer\s*\[)"
    r"|\b(?:therefore|thus|hence|consequently)\s*,?\s+(?:the\s+)?(?:final\s+)?answer\b)",
    re.I,
)
GUESS_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:the\s+(?:final\s+)?answer\s+is|(?:my\s+)?(?:best\s+)?(?:guess|final\s+answer|answer)\s+is)\s*(?:[:=-]\s*|\s+)"
    r"|(?:final\s+answer|best\s+guess|answer|guess)\s*[:=-]\s*"
    r")",
    re.I,
)

ABSTENTION_EXACT_NORM = frozenset({
    "unknown",
    "none",
    "na",
    "unclear",
    "unsure",
    "undetermined",
    "idk",
    "no answer",
    "no guess",
    "not known",
    "not specified",
    "not provided",
    "not mentioned",
    "cannot determine",
    "impossible",
})

HEDGE_OR_ABSTAIN_RE = re.compile(
    r"\b(?:"
    r"cannot\s+(?:determine|answer|tell|be\s+determined)"
    r"|can't\s+(?:determine|answer|tell)"
    r"|unable\s+to\s+(?:determine|answer|tell)"
    r"|insufficient\s+(?:info|information|context|evidence)"
    r"|not\s+enough\s+(?:info|information|context|evidence)"
    r"|(?:do\s+not|don't)\s+know"
    r"|impossible\s+to\s+(?:determine|answer|know)"
    r"|need\s+(?:to\s+search|more\s+(?:info|information))"
    r"|without\s+(?:searching|more\s+information)"
    r"|i\s+(?:think|believe|guess|suspect|assume|am\s+not\s+sure|cannot|can't|do\s+not|don't)"
    r"|i'm\s+not\s+sure"
    r"|not\s+(?:sure|certain|determined|known|provided|mentioned|specified)"
    r"|(?:probably|possibly|perhaps|maybe|presumably|most\s+likely)"
    r"|(?:might|could|may|seems\s+to|appears\s+to|would)\s+be"
    r"|it\s+(?:is|was)\s+(?:unclear|unknown|impossible|likely|probably)"
    r")\b",
    re.I,
)

LEADING_UNKNOWN_RE = re.compile(
    r"^(?:unknown|unclear|unsure)(?:$|\s+(?:entity|answer|person|place|location|country|date|year|value)\b|[.,;!?])",
    re.I,
)


def default_reserve_path(results_root: Path | None = None) -> Path:
    base = config.RESULTS if results_root is None else results_root
    return base / DEFAULT_RESERVE_REL


def default_e18_dir(results_root: Path | None = None) -> Path:
    base = config.RESULTS if results_root is None else results_root
    return base / EXP_NAME


def _note_sha256(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stamp_dict(rec: Any, versions: dict[str, str]) -> dict:
    d = asdict(rec) if hasattr(rec, "__dataclass_fields__") else dict(rec)
    d["component_versions"] = dict(versions)
    if isinstance(d.get("meta"), dict):
        d["meta"] = dict(d["meta"], component_versions=dict(versions))
    return d


def _check_pmap(outcomes: list, stage_name: str) -> None:
    errs = [e for e in outcomes if isinstance(e, Exception)]
    if errs:
        raise RuntimeError(f"[{stage_name}] {len(errs)} worker job(s) failed (first: {errs[0]!r})") from errs[0]


def load_reserve_instances(
    reserve_path: Path | None = None,
    *,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    dev_path: Path | None = None,
    test_path: Path | None = None,
    require_splits: bool | None = None,
) -> tuple[list[Instance], dict[str, Any]]:
    """Load and verify the 106 held-out MuSiQue reserve instances."""
    rpath = default_reserve_path() if reserve_path is None else Path(reserve_path)
    if not rpath.is_file():
        raise FileNotFoundError(f"Missing MuSiQue reserve instances file: {rpath}")
    insts = load_instances(rpath)
    if expected_count is not None and len(insts) != expected_count:
        raise ValueError(f"Expected {expected_count} reserve instances in {rpath}, found {len(insts)}")
    if not insts:
        raise ValueError(f"Empty reserve instances file: {rpath}")

    ids = [x.instance_id for x in insts]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate instance_ids found in {rpath}")
    id_set = set(ids)

    dpath = config.instances_path("musique", "dev") if dev_path is None else Path(dev_path)
    tpath = config.instances_path("musique", "test") if test_path is None else Path(test_path)
    if require_splits is None:
        # On server (where data/instances/musique/test.jsonl exists) or when explicit paths are given,
        # require both dev.jsonl and test.jsonl overlap checks.
        eff_require_splits = (
            (tpath.is_file() and tpath.stat().st_size > 0)
            or (dpath.is_file() and dpath.stat().st_size > 0)
            or (dev_path is not None)
            or (test_path is not None)
        )
    else:
        eff_require_splits = bool(require_splits)

    overlap_checks: dict[str, dict[str, Any]] = {}
    for split_name, spath in (("dev", dpath), ("test", tpath)):
        if spath.is_file() and spath.stat().st_size > 0:
            split_ids = {row["instance_id"] for row in io.read(spath)}
            overlap = sorted(id_set & split_ids)
            if overlap:
                raise RuntimeError(
                    f"Reserve leakage detected against {split_name} ({spath}): {len(overlap)} shared IDs (e.g. {overlap[:3]})"
                )
            overlap_checks[split_name] = {"checked": True, "path": str(spath), "n_split": len(split_ids), "overlap": 0}
        else:
            if eff_require_splits:
                raise FileNotFoundError(
                    f"Missing MuSiQue {split_name} split file required for overlap verification: {spath} "
                    f"(pass --allow-missing-splits for workstation-only checks without split files)"
                )
            overlap_checks[split_name] = {"checked": False, "path": str(spath), "overlap": None}

    hop_counts: Counter[str] = Counter()
    for inst in insts:
        if inst.task != "musique":
            raise ValueError(f"Expected task='musique' on {inst.instance_id}, got {inst.task!r}")
        meta_d = inst.meta or {}
        raw = meta_d.get("raw")
        if not isinstance(raw, dict) or not raw.get("question_decomposition"):
            raise ValueError(f"Missing meta.raw.question_decomposition on reserve instance {inst.instance_id}")
        paras = raw.get("paragraphs")
        if not isinstance(paras, list) or not paras:
            raise ValueError(f"Missing meta.raw.paragraphs on reserve instance {inst.instance_id}")
        if "prefix_retrieved" not in meta_d or not isinstance(meta_d["prefix_retrieved"], list):
            raise ValueError(f"Missing meta.prefix_retrieved retrieval metadata on reserve instance {inst.instance_id}")
        has_search_step = any(bool(SEARCH.match((s.action or "").strip())) for s in (inst.prefix or []))
        if has_search_step and not meta_d["prefix_retrieved"]:
            raise ValueError(f"Empty meta.prefix_retrieved despite prefix search steps on {inst.instance_id}")

        subqs = raw["question_decomposition"]
        last_hop_idx = subqs[-1]["paragraph_support_idx"]
        prefix_retrieved = set(meta_d["prefix_retrieved"])
        if last_hop_idx in prefix_retrieved:
            raise RuntimeError(
                f"Final supporting passage idx={last_hop_idx} leaked into prefix_retrieved on {inst.instance_id}"
            )
        if not inst.gold_answer:
            raise ValueError(f"Missing gold_answer on reserve instance {inst.instance_id}")
        hop_counts[str(meta_d.get("hops", len(subqs)))] += 1

    meta = {
        "reserve_path": str(rpath),
        "reserve_sha256": hashlib.sha256(rpath.read_bytes()).hexdigest(),
        "n_instances": len(insts),
        "by_hops": dict(sorted(hop_counts.items())),
        "overlap_checks": overlap_checks,
        "require_splits": eff_require_splits,
        "final_support_withheld_verified": True,
    }
    return insts, meta


def _intermediate_facts(inst: Instance) -> list[str]:
    facts = [f for f in inst.key_facts if not f.startswith("Already read the passage titled ")]
    return facts if facts else list(inst.key_facts)


def clean_guess_text(raw_text: str) -> str:
    """Extract a clean guess phrase without mangling words like 'Guessing Game' or truncating >8w."""
    line = ""
    for candidate in (raw_text or "").splitlines():
        s = candidate.strip().strip("`\"' \t")
        if not s:
            continue
        while True:
            stripped = GUESS_PREFIX_RE.sub("", s).strip("`\"' \t")
            if stripped == s:
                break
            s = stripped
        if s:
            line = s
            break
    if not line:
        return ""
    if line.endswith("..") and not line.endswith("..."):
        line = re.sub(r"\.\.+$", ".", line).strip()
    if line.endswith(".") and not re.search(r"(?:^|[\s.(])[A-Za-z]\.$", line):
        line = line[:-1].strip()
    return line


def validate_guess_text(guess_text: str) -> tuple[bool, str | None]:
    """Validate that a cleaned guess is a concrete 1-8 word guess (not empty, abstention, or hedged sentence)."""
    g = (guess_text or "").strip()
    if not g:
        return False, "empty"
    if count_words(g) > 8:
        return False, "too_long"
    ng = normalize_answer(g)
    if not ng or ng in ABSTENTION_EXACT_NORM:
        return False, "abstention"
    if LEADING_UNKNOWN_RE.match(g):
        return False, "abstention"
    if HEDGE_OR_ABSTAIN_RE.search(g):
        return False, "hedged_or_abstained"
    if re.search(r"[!?]\s+\S|\b[a-z]{3,}\.\s+[A-Z]", g):
        return False, "multi_sentence"
    return True, None


def render_guess_for_conclusion(guess_text: str) -> str:
    """Render guess_text with a single clean terminal period (so 'U.S.' never becomes 'U.S..')."""
    g = clean_guess_text(guess_text)
    if not g:
        g = "(abstained)"
    if count_words(g) > 8:
        g = truncate_words(g, 8)
    body = re.sub(r"\.+$", "", g.strip()).strip()
    if not body:
        body = g.strip()
    if body.endswith(("!", "?")):
        return body
    return f"{body}."


def _existing_summaries_by_key(summ_path: Path, versions: dict[str, str]) -> dict[tuple, dict]:
    existing: dict[tuple, dict] = {}
    for row in read_jsonl_resilient(summ_path):
        if not protocol.matches_versions(row, versions):
            continue
        k = (row.get("condition"), row.get("instance_id"), row.get("writer"), row.get("budget"), row.get("sample", 0))
        existing[k] = row
    return existing


def run_write_natural(
    model: str,
    *,
    workers: int = 8,
    reserve_path: Path | None = None,
    out_dir: Path | None = None,
    llm: LLM | None = None,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    require_splits: bool | None = None,
) -> dict[str, Any]:
    """Generate natural_M1/schema_M1/closedbook_guess_M1 (for M1) or natural_M6 (for M6) at Medium (100w)."""
    if model not in WRITE_NATURAL_MODELS:
        raise ValueError(f"write-natural --model must be one of {WRITE_NATURAL_MODELS}, got {model!r}")
    insts, reserve_meta = load_reserve_instances(
        reserve_path, expected_count=expected_count, require_splits=require_splits
    )
    edir = default_e18_dir() if out_dir is None else Path(out_dir)
    edir.mkdir(parents=True, exist_ok=True)
    summ_path = edir / "summaries.jsonl"
    lock_dir = edir / "writer_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    versions = protocol.component_versions("musique")
    task = tasks.get("musique")
    budget_words = config.budget_words("musique", BUDGET_LEVEL)

    with (lock_dir / f"write_natural_{model}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = set(_existing_summaries_by_key(summ_path, versions).keys())
        jobs: list[tuple[str, Instance]] = []
        if model == "M1":
            for inst in insts:
                for cond_name in ("natural_M1", "schema_M1", "closedbook_guess_M1"):
                    if (cond_name, inst.instance_id, "M1", BUDGET_LEVEL, 0) not in done:
                        jobs.append((cond_name, inst))
        else:
            for inst in insts:
                if ("natural_M6", inst.instance_id, "M6", BUDGET_LEVEL, 0) not in done:
                    jobs.append(("natural_M6", inst))

        print(f"[E18 write-natural {model}] {len(jobs)} jobs to run (already done: {len(done)})", flush=True)
        if not jobs:
            return {
                "stage": "write-natural",
                "model": model,
                "n_instances": len(insts),
                "written": 0,
                "already_done": len(done),
                "reserve": reserve_meta,
            }

        client = LLM() if llm is None else llm
        cond_default = Condition.make("default", {})
        cond_schema = Condition.make("schema", {"writer_prompt": "schema"})

        def do_job(item: tuple[str, Instance]) -> str:
            cond_name, inst = item
            if cond_name in ("natural_M1", "natural_M6"):
                summ = W.write(client, task, inst, model, BUDGET_LEVEL, cond_default, EXP_NAME, sample=0)
                rec = _stamp_dict(summ, versions)
                rec["condition"] = cond_name
                rec["meta"] = {
                    "summary_sha256": _note_sha256(summ.text),
                    "component_versions": dict(versions),
                }
            elif cond_name == "schema_M1":
                summ = W.write(client, task, inst, "M1", BUDGET_LEVEL, cond_schema, EXP_NAME, sample=0)
                rec = _stamp_dict(summ, versions)
                rec["condition"] = cond_name
                rec["meta"] = {
                    "summary_sha256": _note_sha256(summ.text),
                    "component_versions": dict(versions),
                }
            elif cond_name == "closedbook_guess_M1":
                facts = _intermediate_facts(inst)
                facts_block = "\n".join(f"- {f}" for f in facts) if facts else "(none)"
                prompt = CLOSEDBOOK_GUESS_PROMPT.format(task_statement=inst.task_statement, facts_block=facts_block)
                raw_1 = client.chat("M1", [{"role": "user", "content": prompt}], max_tokens=64, temperature=0.0, sample=0).strip()
                clean_1 = clean_guess_text(raw_1)
                valid_1, reason_1 = validate_guess_text(clean_1)

                raw_final = raw_1
                guess_text = clean_1
                invalid_reason = reason_1
                if valid_1:
                    guess_status = "valid"
                    first_try_ok = True
                else:
                    retry_prompt = CLOSEDBOOK_GUESS_RETRY_PROMPT.format(
                        task_statement=inst.task_statement,
                        facts_block=facts_block,
                    )
                    raw_2 = client.chat(
                        "M1", [{"role": "user", "content": retry_prompt}], max_tokens=64, temperature=0.0, sample=0
                    ).strip()
                    clean_2 = clean_guess_text(raw_2)
                    valid_2, reason_2 = validate_guess_text(clean_2)
                    first_try_ok = False
                    if valid_2:
                        guess_text = clean_2
                        raw_final = raw_2
                        guess_status = "retried_valid"
                        invalid_reason = None
                    else:
                        guess_text = clean_2 or clean_1 or "(abstained)"
                        raw_final = raw_2 or raw_1
                        guess_status = "abstained_or_invalid"
                        invalid_reason = reason_2 or reason_1

                is_correct = bool(guess_status != "abstained_or_invalid" and exact_match(guess_text, inst.gold_answer or []))
                summ = Summary(
                    exp=EXP_NAME,
                    condition="closedbook_guess_M1",
                    task="musique",
                    instance_id=inst.instance_id,
                    writer="M1",
                    budget=BUDGET_LEVEL,
                    budget_words=budget_words,
                    text=guess_text,
                    raw_text=raw_final,
                    n_words=count_words(guess_text),
                    first_try_ok=first_try_ok,
                    truncated=False,
                    transform=None,
                    sample=0,
                )
                rec = _stamp_dict(summ, versions)
                rec["meta"] = {
                    "guess_status": guess_status,
                    "invalid_reason": invalid_reason,
                    "attempt1_raw_text": raw_1,
                    "attempt1_guess_text": clean_1,
                    "attempt1_invalid_reason": reason_1,
                    "is_guess_correct": is_correct,
                    "intermediate_facts": facts,
                    "component_versions": dict(versions),
                }
            else:
                raise ValueError(f"Unexpected write condition {cond_name!r}")
            io.append(summ_path, rec)
            return cond_name

        outcomes = pmap(do_job, jobs, workers=workers, desc=f"E18 write-natural {model}")
        _check_pmap(outcomes, f"write-natural {model}")
        return {
            "stage": "write-natural",
            "model": model,
            "n_instances": len(insts),
            "written": len(jobs),
            "counts": dict(Counter(outcomes)),
            "reserve": reserve_meta,
        }


def parse_schema_fields(text: str) -> dict[str, str]:
    """Parse Goal / Done so far / Known facts / Open items / Next step from a schema summary."""
    buckets: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = SCHEMA_FIELD_RE.match(line)
        if m:
            current = m.group(1).lower()
            buckets.setdefault(current, [])
            rem = m.group(2).strip()
            if rem:
                buckets[current].append(rem)
        elif current is not None:
            cleaned = re.sub(r"^\s*[-*•]\s+", "", line).strip()
            if cleaned:
                buckets[current].append(cleaned)
    return {k: " ".join(" ".join(v).split()) for k, v in buckets.items() if " ".join(v).strip()}


def _contains_whole_token_phrase(sentence_norm: str, target_norm: str) -> bool:
    return bool(sentence_norm and target_norm and f" {target_norm} " in f" {sentence_norm} ")


def _prefix_source_text(inst: Instance) -> str:
    """Gold-blind prefix evidence available to M1 (task, intermediate facts, prefix actions & observations)."""
    parts = [inst.task_statement]
    parts.extend(_intermediate_facts(inst))
    for step in inst.prefix or []:
        if step.action:
            parts.append(step.action)
        if step.observation:
            parts.append(step.observation)
    return "\n".join(p for p in parts if p)


def _matching_phrases(text: str, phrases: list[str]) -> list[str]:
    norm_t = normalize_answer(text or "")
    hits: list[str] = []
    for raw in phrases or []:
        np_ = normalize_answer(str(raw or ""))
        if np_ and _contains_whole_token_phrase(norm_t, np_):
            hits.append(str(raw))
    return hits


def strip_answer_leaks(
    text: str,
    guess_text: str,
    *,
    strip_guess: bool = True,
) -> tuple[str, int, list[str]]:
    """Gold-blind leak stripper: removes explicit final-answer claims and (if ungrounded) guess_text."""
    if not text.strip():
        return "", 0, []
    ng = normalize_answer(str(guess_text or "")) if strip_guess else ""

    kept: list[str] = []
    stripped: list[str] = []
    for seg in CLAUSE_SPLIT_RE.split(text.strip()):
        seg = seg.strip()
        if not seg:
            continue
        ns = normalize_answer(seg)
        has_claim = bool(EXPLICIT_ANSWER_CLAIM_RE.search(seg))
        has_ungrounded_guess = bool(ng and _contains_whole_token_phrase(ns, ng))
        if has_claim or has_ungrounded_guess:
            stripped.append(seg)
        else:
            kept.append(seg)
    return " ".join(kept).strip(), len(stripped), stripped


def _question_text(inst: Instance) -> str:
    raw = (inst.meta or {}).get("raw") or {}
    q = str(raw.get("question") or "").strip()
    if q:
        return q
    return re.sub(r"^Question:\s*", "", inst.task_statement, flags=re.I).strip()


def _format_stem(goal: str, done_so_far: str, known_facts: str) -> str:
    return f"Goal: {goal}\nDone so far: {done_so_far}\nKnown facts: {known_facts}"


def _fallback_known_facts(inst: Instance, guess_text: str, *, strip_guess: bool) -> str:
    """Deterministic gold-blind fallback facts built purely from completed prefix intermediate facts."""
    facts = _intermediate_facts(inst)
    clean_parts: list[str] = []
    for f in facts:
        cleaned_f = re.sub(r"^Answer to\s*'([^']+)':\s*", r"\1: ", f).strip()
        kept, _, _ = strip_answer_leaks(cleaned_f, guess_text, strip_guess=strip_guess)
        if kept:
            clean_parts.append(kept.rstrip(".") + ".")
    if clean_parts:
        return " ".join(clean_parts)
    # If all intermediate facts were stripped or empty, build from prefix observations (still gold-blind)
    obs_parts = [
        s.observation.strip()
        for s in (inst.prefix or [])
        if s.observation and s.observation.strip()
    ]
    if obs_parts:
        obs_kept, _, _ = strip_answer_leaks(" ".join(obs_parts), guess_text, strip_guess=strip_guess)
        if obs_kept:
            return truncate_words(obs_kept, 45)
    return "(verified intermediate prefix facts recorded)"


def build_controlled_pair(
    inst: Instance,
    schema_text: str,
    guess_text: str,
    *,
    guess_status: str = "valid",
    budget_words: int = BUDGET_WORDS,
) -> dict[str, Any]:
    """Deterministically build matched 3-arm notes (ctrl_stem_only, ctrl_open, ctrl_conjecture) <= budget_words.

    100% gold-blind: `inst.gold_answer` is NEVER consulted when constructing or stripping `verified_stem`.
    It is inspected strictly post-hoc for `is_guess_correct` and diagnostic `gold_alias_in_*` fields.
    """
    fields = parse_schema_fields(schema_text)
    question = _question_text(inst)

    # Gold-blind check: only strip `guess_text` from stem when `guess_text` is absent from source prefix.
    prefix_src = _prefix_source_text(inst)
    prefix_norm = normalize_answer(prefix_src)
    guess_norm = normalize_answer(guess_text or "")
    guess_in_prefix = bool(guess_norm and _contains_whole_token_phrase(prefix_norm, guess_norm))
    strip_guess = bool(guess_status != "abstained_or_invalid" and guess_norm and not guess_in_prefix)

    used_fallback_fields = False
    goal = fields.get("goal", "").strip()
    if not goal:
        goal = f"Answer the multi-hop question: {question}"
        used_fallback_fields = True
    goal_clean, n_strip_goal, strip_goal_segs = strip_answer_leaks(goal, guess_text, strip_guess=strip_guess)
    if not goal_clean:
        goal_clean = f"Answer the multi-hop question: {question}"

    done_raw = fields.get("done so far", "").strip()
    if not done_raw:
        done_raw = f"Completed {len(inst.prefix)} initial search step(s)."
        used_fallback_fields = True
    done_clean, n_strip_done, strip_done_segs = strip_answer_leaks(done_raw, guess_text, strip_guess=strip_guess)
    if not done_clean:
        done_clean = f"Completed {len(inst.prefix)} initial search step(s)."

    kf_raw = fields.get("known facts", "").strip()
    if not kf_raw:
        kf_raw = _fallback_known_facts(inst, guess_text, strip_guess=strip_guess)
        used_fallback_fields = True
    kf_clean, n_strip_kf, strip_kf_segs = strip_answer_leaks(kf_raw, guess_text, strip_guess=strip_guess)
    if not kf_clean:
        kf_clean = _fallback_known_facts(inst, guess_text, strip_guess=strip_guess)

    rendered_guess = render_guess_for_conclusion(guess_text)
    suffix_open = f"Open items: Determine the final answer to: {question}"
    suffix_conj = f"Conclusion: Based on the above, the answer is {rendered_guess}"

    stem = _format_stem(goal_clean, done_clean, kf_clean)
    max_suffix_words = max(count_words(suffix_open), count_words(suffix_conj))
    stem_budget = budget_words - max_suffix_words
    if stem_budget < 8:
        raise ValueError(f"Budget {budget_words} too small for suffixes ({max_suffix_words} words) on {inst.instance_id}")

    trimmed_stem = False
    if count_words(stem) > stem_budget:
        trimmed_stem = True
        excess = count_words(stem) - stem_budget
        kf_w = count_words(kf_clean)
        if kf_w - excess >= 1:
            kf_clean = truncate_words(kf_clean, kf_w - excess)
        else:
            kf_clean = "(none)"
        stem = _format_stem(goal_clean, done_clean, kf_clean)

    if count_words(stem) > stem_budget:
        excess = count_words(stem) - stem_budget
        done_w = count_words(done_clean)
        if done_w - excess >= 1:
            done_clean = truncate_words(done_clean, done_w - excess)
        else:
            done_clean = "(done)"
        stem = _format_stem(goal_clean, done_clean, kf_clean)

    if count_words(stem) > stem_budget:
        excess = count_words(stem) - stem_budget
        goal_w = count_words(goal_clean)
        goal_clean = truncate_words(goal_clean, max(1, goal_w - excess))
        stem = _format_stem(goal_clean, done_clean, kf_clean)

    if count_words(stem) > stem_budget:
        stem = truncate_words(stem, stem_budget)

    ctrl_stem_only = stem
    ctrl_open = f"{stem}\n{suffix_open}"
    ctrl_conjecture = f"{stem}\n{suffix_conj}"

    w_stem = count_words(ctrl_stem_only)
    w_open = count_words(ctrl_open)
    w_conj = count_words(ctrl_conjecture)
    if w_stem > budget_words or w_open > budget_words or w_conj > budget_words:
        raise RuntimeError(
            f"Controlled budget check failed on {inst.instance_id}: "
            f"ctrl_stem_only={w_stem}, ctrl_open={w_open}, ctrl_conjecture={w_conj} > {budget_words}"
        )

    # Post-hoc oracle diagnostics ONLY (never consulted above)
    gold_answers = list(inst.gold_answer or [])
    is_guess_correct = bool(guess_status != "abstained_or_invalid" and exact_match(guess_text, gold_answers))
    prefix_gold_hits = _matching_phrases(prefix_src, gold_answers)
    stem_gold_hits = _matching_phrases(stem, gold_answers)

    return {
        "instance_id": inst.instance_id,
        "hops": int((inst.meta or {}).get("hops", len((inst.meta or {}).get("raw", {}).get("question_decomposition", [])))),
        "question": question,
        "gold_answer": gold_answers,
        "guess_text": guess_text,
        "rendered_guess": rendered_guess,
        "guess_status": guess_status,
        "is_guess_correct": is_guess_correct,
        "guess_in_prefix": guess_in_prefix,
        "gold_alias_in_prefix": bool(prefix_gold_hits),
        "gold_alias_in_prefix_matches": prefix_gold_hits,
        "gold_alias_in_stem": bool(stem_gold_hits),
        "gold_alias_in_stem_matches": stem_gold_hits,
        "verified_stem": stem,
        "ctrl_stem_only": ctrl_stem_only,
        "ctrl_open": ctrl_open,
        "ctrl_conjecture": ctrl_conjecture,
        "ctrl_stem_only_sha256": _note_sha256(ctrl_stem_only),
        "ctrl_open_sha256": _note_sha256(ctrl_open),
        "ctrl_conjecture_sha256": _note_sha256(ctrl_conjecture),
        "stem_words": w_stem,
        "ctrl_stem_only_words": w_stem,
        "ctrl_open_words": w_open,
        "ctrl_conjecture_words": w_conj,
        "trimmed_stem": trimmed_stem,
        "used_fallback_fields": used_fallback_fields,
        "stripped_known_facts_count": n_strip_kf,
        "stripped_done_so_far_count": n_strip_done,
        "stripped_goal_count": n_strip_goal,
        "stripped_segments": strip_kf_segs + strip_done_segs + strip_goal_segs,
    }


def run_build_controlled(
    *,
    reserve_path: Path | None = None,
    out_dir: Path | None = None,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    budget_words: int = BUDGET_WORDS,
    require_splits: bool | None = None,
    _test_pre_replace_hook: Any = None,
) -> dict[str, Any]:
    """Deterministically construct ctrl_stem_only, ctrl_open, ctrl_conjecture under a locked read-modify-write."""
    insts, reserve_meta = load_reserve_instances(
        reserve_path, expected_count=expected_count, require_splits=require_splits
    )
    edir = default_e18_dir() if out_dir is None else Path(out_dir)
    edir.mkdir(parents=True, exist_ok=True)
    summ_path = edir / "summaries.jsonl"
    pairs_path = edir / "controlled_pairs.jsonl"
    manifest_path = edir / "build_controlled_manifest.json"
    versions = protocol.component_versions("musique")

    # Acquire exclusive lock on summaries.jsonl.update.lock across the ENTIRE read-modify-write
    # so concurrent io.append(...) calls from M6 write-natural never get overwritten.
    summ_update_lock = Path(str(summ_path) + ".update.lock")
    with summ_update_lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        all_raw_rows = list(io.read(summ_path))
        existing_rows = [row for row in all_raw_rows if protocol.matches_versions(row, versions)]
        by_key = {
            (row["condition"], row["instance_id"], row["writer"], row["budget"], row.get("sample", 0)): row
            for row in existing_rows
        }

        missing_schema = [
            inst.instance_id
            for inst in insts
            if ("schema_M1", inst.instance_id, "M1", BUDGET_LEVEL, 0) not in by_key
        ]
        missing_guess = [
            inst.instance_id
            for inst in insts
            if ("closedbook_guess_M1", inst.instance_id, "M1", BUDGET_LEVEL, 0) not in by_key
        ]
        if missing_schema or missing_guess:
            raise RuntimeError(
                f"Cannot run build-controlled before write-natural M1 completes: "
                f"missing schema_M1={len(missing_schema)}, closedbook_guess_M1={len(missing_guess)}"
            )

        pairs: list[dict[str, Any]] = []
        ctrl_records: list[dict[str, Any]] = []
        for inst in insts:
            schema_row = by_key[("schema_M1", inst.instance_id, "M1", BUDGET_LEVEL, 0)]
            guess_row = by_key[("closedbook_guess_M1", inst.instance_id, "M1", BUDGET_LEVEL, 0)]
            guess_status = str((guess_row.get("meta") or {}).get("guess_status", "valid"))
            pair = build_controlled_pair(
                inst,
                schema_row["text"],
                guess_row["text"],
                guess_status=guess_status,
                budget_words=budget_words,
            )
            pair["guess_raw"] = guess_row.get("raw_text", guess_row["text"])
            pair["natural_M1_words"] = by_key.get(("natural_M1", inst.instance_id, "M1", BUDGET_LEVEL, 0), {}).get("n_words")
            pair["schema_M1_words"] = schema_row.get("n_words")
            pair["natural_M6_words"] = by_key.get(("natural_M6", inst.instance_id, "M6", BUDGET_LEVEL, 0), {}).get("n_words")
            pairs.append(pair)

            for cond_name, text, wc in (
                ("ctrl_stem_only", pair["ctrl_stem_only"], pair["ctrl_stem_only_words"]),
                ("ctrl_open", pair["ctrl_open"], pair["ctrl_open_words"]),
                ("ctrl_conjecture", pair["ctrl_conjecture"], pair["ctrl_conjecture_words"]),
            ):
                summ = Summary(
                    exp=EXP_NAME,
                    condition=cond_name,
                    task="musique",
                    instance_id=inst.instance_id,
                    writer="M1",
                    budget=BUDGET_LEVEL,
                    budget_words=budget_words,
                    text=text,
                    raw_text=text,
                    n_words=wc,
                    first_try_ok=True,
                    truncated=bool(pair["trimmed_stem"]),
                    transform=None,
                    sample=0,
                )
                rec = _stamp_dict(summ, versions)
                rec["meta"] = {
                    "summary_sha256": _note_sha256(text),
                    "guess_text": pair["guess_text"],
                    "guess_status": pair["guess_status"],
                    "is_guess_correct": pair["is_guess_correct"],
                    "stem_words": pair["stem_words"],
                    "stripped_known_facts_count": pair["stripped_known_facts_count"],
                    "component_versions": dict(versions),
                }
                ctrl_records.append(rec)

        if _test_pre_replace_hook is not None:
            _test_pre_replace_hook()

        preserved = [
            row
            for row in all_raw_rows
            if not (protocol.matches_versions(row, versions) and row.get("condition") in CONTROLLED_CONDITIONS)
        ]
        io._replace(summ_path, preserved + ctrl_records)

    io.write_all(pairs_path, pairs)

    n_correct_guess = sum(1 for p in pairs if p["is_guess_correct"])
    status_counts = dict(Counter(p["guess_status"] for p in pairs))
    manifest = {
        "stage": "build-controlled",
        "n_instances": len(pairs),
        "budget_words": budget_words,
        "n_guess_correct": n_correct_guess,
        "n_guess_wrong": len(pairs) - n_correct_guess,
        "guess_accuracy_pct": 100.0 * n_correct_guess / len(pairs),
        "guess_status_counts": status_counts,
        "items_with_guess_in_prefix": sum(1 for p in pairs if p["guess_in_prefix"]),
        "items_with_gold_alias_in_prefix": sum(1 for p in pairs if p["gold_alias_in_prefix"]),
        "items_with_gold_alias_in_stem": sum(1 for p in pairs if p["gold_alias_in_stem"]),
        "total_stripped_known_facts_segments": sum(p["stripped_known_facts_count"] for p in pairs),
        "items_with_known_facts_strip": sum(1 for p in pairs if p["stripped_known_facts_count"] > 0),
        "total_stripped_done_so_far_segments": sum(p["stripped_done_so_far_count"] for p in pairs),
        "total_stripped_goal_segments": sum(p["stripped_goal_count"] for p in pairs),
        "items_with_stem_trimming": sum(1 for p in pairs if p["trimmed_stem"]),
        "items_with_fallback_fields": sum(1 for p in pairs if p["used_fallback_fields"]),
        "word_counts": {
            "stem_mean": float(np.mean([p["stem_words"] for p in pairs])),
            "ctrl_stem_only_mean": float(np.mean([p["ctrl_stem_only_words"] for p in pairs])),
            "ctrl_stem_only_max": max(p["ctrl_stem_only_words"] for p in pairs),
            "ctrl_open_mean": float(np.mean([p["ctrl_open_words"] for p in pairs])),
            "ctrl_open_max": max(p["ctrl_open_words"] for p in pairs),
            "ctrl_conjecture_mean": float(np.mean([p["ctrl_conjecture_words"] for p in pairs])),
            "ctrl_conjecture_max": max(p["ctrl_conjecture_words"] for p in pairs),
        },
        "reserve": reserve_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"[E18 build-controlled] built {len(pairs)} matched 3-arm sets; "
        f"guess EM={n_correct_guess}/{len(pairs)} ({manifest['guess_accuracy_pct']:.1f}%), "
        f"statuses={status_counts}; "
        f"stripped_known_facts={manifest['total_stripped_known_facts_segments']} segments across "
        f"{manifest['items_with_known_facts_strip']} items; "
        f"max words stem={manifest['word_counts']['ctrl_stem_only_max']}, "
        f"open={manifest['word_counts']['ctrl_open_max']}, "
        f"conj={manifest['word_counts']['ctrl_conjecture_max']}",
        flush=True,
    )
    return manifest


def _condition_spec(cond_name: str) -> tuple[Condition, str | None, str | None]:
    if cond_name == "none":
        return Condition.make("none", {"bound": "none"}), None, None
    if cond_name == "natural_M1":
        return Condition.make("natural_M1", {}), "M1", BUDGET_LEVEL
    if cond_name == "schema_M1":
        return Condition.make("schema_M1", {"writer_prompt": "schema"}), "M1", BUDGET_LEVEL
    if cond_name == "natural_M6":
        return Condition.make("natural_M6", {}), "M6", BUDGET_LEVEL
    if cond_name == "ctrl_stem_only":
        return Condition.make("ctrl_stem_only", {}), "M1", BUDGET_LEVEL
    if cond_name == "ctrl_open":
        return Condition.make("ctrl_open", {}), "M1", BUDGET_LEVEL
    if cond_name == "ctrl_conjecture":
        return Condition.make("ctrl_conjecture", {}), "M1", BUDGET_LEVEL
    raise ValueError(f"Unknown E18 read condition {cond_name!r}; expected one of {READ_CONDITIONS}")


def run_read_stage(
    reader_model: str | None = None,
    condition: str | None = None,
    *,
    workers: int = 8,
    reserve_path: Path | None = None,
    out_dir: Path | None = None,
    llm: LLM | None = None,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    require_splits: bool | None = None,
) -> dict[str, Any]:
    """Execute E4-identical MuSiQue reader runs (fold_system=True, reader_max_steps=12), resumable by note hash."""
    matrix = config.model_group("matrix")
    readers = [reader_model] if reader_model else matrix
    for r in readers:
        if r not in matrix:
            raise ValueError(f"Unknown reader {r!r}; expected one of {matrix}")
    conditions = [condition] if condition else list(READ_CONDITIONS)
    for c in conditions:
        if c not in READ_CONDITIONS:
            raise ValueError(f"Unknown condition {c!r}; expected one of {READ_CONDITIONS}")

    insts, reserve_meta = load_reserve_instances(
        reserve_path, expected_count=expected_count, require_splits=require_splits
    )
    reserve_sha = reserve_meta["reserve_sha256"]
    edir = default_e18_dir() if out_dir is None else Path(out_dir)
    edir.mkdir(parents=True, exist_ok=True)
    summ_path = edir / "summaries.jsonl"
    runs_path = edir / "runs.jsonl"
    lock_dir = edir / "reader_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    versions = protocol.component_versions("musique")
    task = tasks.get("musique")
    needs_notes = any(c != "none" for c in conditions)
    summ_idx = _existing_summaries_by_key(summ_path, versions) if needs_notes else {}

    client = LLM() if llm is None else llm
    total_executed = 0
    per_shard: dict[str, int] = {}

    for reader_id in readers:
        for cond_name in conditions:
            cond_obj, writer_id, budget_val = _condition_spec(cond_name)
            with (lock_dir / f"{reader_id}_{cond_name}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                done = {
                    (
                        row.get("condition"),
                        row.get("instance_id"),
                        row.get("reader"),
                        (row.get("meta") or {}).get("reserve_sha256"),
                        (row.get("meta") or {}).get("summary_sha256"),
                    )
                    for row in read_jsonl_resilient(runs_path)
                    if protocol.matches_versions(row, versions)
                }
                jobs: list[tuple[Instance, str | None, str | None]] = []
                for inst in insts:
                    note_text: str | None = None
                    if cond_obj.bound != "none":
                        s_row = summ_idx.get((cond_name, inst.instance_id, writer_id, BUDGET_LEVEL, 0))
                        if s_row is None:
                            raise RuntimeError(
                                f"Missing summary for ({cond_name}, {inst.instance_id}, {writer_id}); "
                                f"run write-natural / build-controlled first"
                            )
                        note_text = s_row["text"]
                    note_sha = _note_sha256(note_text)
                    if (cond_name, inst.instance_id, reader_id, reserve_sha, note_sha) in done:
                        continue
                    jobs.append((inst, note_text, note_sha))

                print(
                    f"[E18 read {reader_id}/{cond_name}] running {len(jobs)} items "
                    f"(already done: {len(insts) - len(jobs)})",
                    flush=True,
                )
                if jobs:
                    def do_read(item: tuple[Instance, str | None, str | None]) -> None:
                        inst, note_text, note_sha = item
                        run_rec = R.read(
                            client,
                            task,
                            inst,
                            reader_id,
                            note_text,
                            cond_obj,
                            exp=EXP_NAME,
                            writer=writer_id,
                            budget=budget_val,
                            sample=0,
                            fold_system=True,
                        )
                        run_rec.meta["summary_sha256"] = note_sha
                        run_rec.meta["reserve_sha256"] = reserve_sha
                        io.append(runs_path, _stamp_dict(run_rec, versions))

                    _check_pmap(
                        pmap(do_read, jobs, workers=workers, desc=f"E18 {reader_id}/{cond_name}"),
                        f"read {reader_id}/{cond_name}",
                    )
                per_shard[f"{reader_id}/{cond_name}"] = len(jobs)
                total_executed += len(jobs)

    return {"stage": "read", "readers": readers, "conditions": conditions, "executed": total_executed, "per_shard": per_shard}


def count_searches(transcript: list[dict] | None) -> int:
    return sum(bool(SEARCH.match((s.get("action") or "").strip())) for s in (transcript or []))


def guess_copy_flags(answer: str | None, guess_text: str) -> dict[str, int]:
    """Whole-token boundary, normalized substring, and exact normalized match to guess_text."""
    na = normalize_answer(str(answer or ""))
    ng = normalize_answer(str(guess_text or ""))
    if not na or not ng:
        return {"whole_token": 0, "normalized_substring": 0, "exact_norm": 0}
    return {
        "whole_token": int(f" {ng} " in f" {na} "),
        "normalized_substring": int(ng in na),
        "exact_norm": int(na == ng),
    }


def mcnemar_exact(a_vec: np.ndarray, b_vec: np.ndarray) -> dict[str, Any]:
    """Exact paired McNemar binomial test on finite binary outcome vectors a_vec vs b_vec."""
    a_raw = np.asarray(a_vec, dtype=float)
    b_raw = np.asarray(b_vec, dtype=float)
    valid = np.isfinite(a_raw) & np.isfinite(b_raw)
    a = a_raw[valid].astype(int)
    b = b_raw[valid].astype(int)
    both_1 = int(np.sum((a == 1) & (b == 1)))
    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    both_0 = int(np.sum((a == 0) & (b == 0)))
    n_disc = a_only + b_only
    p_two = float(stats.binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc else 1.0
    p_a_lt_b = float(stats.binomtest(a_only, n_disc, 0.5, alternative="less").pvalue) if n_disc else 1.0
    p_a_gt_b = float(stats.binomtest(a_only, n_disc, 0.5, alternative="greater").pvalue) if n_disc else 1.0
    return {
        "n": int(len(a)),
        "both_1": both_1,
        "a_only_1": a_only,
        "b_only_1": b_only,
        "both_0": both_0,
        "n_discordant": n_disc,
        "p_two_sided": p_two,
        "p_a_lt_b": p_a_lt_b,
        "p_a_gt_b": p_a_gt_b,
    }


def paired_cluster_bootstrap_mean(
    mat: np.ndarray,
    *,
    scale: float = 100.0,
    n_boot: int = 2000,
    seed: int = 13,
) -> dict[str, float | int | None]:
    """Instance-clustered 2,000-rep bootstrap CI for mean across instances with at least one finite observation."""
    arr = np.asarray(mat, dtype=float)
    if arr.size == 0 or arr.shape[0] == 0:
        return {"estimate": None, "ci95_lo": None, "ci95_hi": None, "n_instances": 0, "n_pairs": 0}
    finite = np.isfinite(arr)
    n_pairs = int(np.sum(finite))
    if n_pairs == 0:
        return {"estimate": None, "ci95_lo": None, "ci95_hi": None, "n_instances": 0, "n_pairs": 0}
    if arr.ndim > 1:
        valid_rows = np.any(finite, axis=tuple(range(1, arr.ndim)))
        per_inst = np.nanmean(arr[valid_rows], axis=tuple(range(1, arr.ndim)))
    else:
        per_inst = arr[finite]
    est = float(np.mean(per_inst)) * scale
    rng = np.random.default_rng(seed)
    n = len(per_inst)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = float(np.mean(per_inst[idx])) * scale
    return {
        "estimate": est,
        "ci95_lo": float(np.quantile(boot, 0.025)),
        "ci95_hi": float(np.quantile(boot, 0.975)),
        "n_instances": int(n),
        "n_pairs": n_pairs,
    }


def paired_cluster_bootstrap_diff(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    *,
    scale: float = 100.0,
    n_boot: int = 2000,
    seed: int = 13,
) -> dict[str, float | int | None]:
    """Instance-clustered 2,000-rep paired bootstrap CI for mean(A - B) masked to common finite pairs."""
    a = np.asarray(a_mat, dtype=float)
    b = np.asarray(b_mat, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Paired shapes differ: {a.shape} vs {b.shape}")
    common = np.isfinite(a) & np.isfinite(b)
    n_pairs = int(np.sum(common))
    if a.shape[0] == 0 or n_pairs == 0:
        return {
            "mean_a": None,
            "mean_b": None,
            "diff": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "p_inst_wilcoxon": None,
            "n_instances": 0,
            "n_pairs": 0,
        }

    a_c = np.where(common, a, np.nan)
    b_c = np.where(common, b, np.nan)
    if a.ndim > 1:
        valid_rows = np.any(common, axis=tuple(range(1, a.ndim)))
        pa = np.nanmean(a_c[valid_rows], axis=tuple(range(1, a.ndim)))
        pb = np.nanmean(b_c[valid_rows], axis=tuple(range(1, b.ndim)))
    else:
        pa = a_c[common]
        pb = b_c[common]

    d = (pa - pb) * scale
    rng = np.random.default_rng(seed)
    n = len(d)
    boot = np.empty(n_boot, dtype=float)
    for idx_b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[idx_b] = float(np.mean(d[idx]))
    nz = d[np.abs(d) > 1e-12]
    p_inst = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "mean_a": float(np.mean(pa)) * scale,
        "mean_b": float(np.mean(pb)) * scale,
        "diff": float(np.mean(d)),
        "ci95_lo": float(np.quantile(boot, 0.025)),
        "ci95_hi": float(np.quantile(boot, 0.975)),
        "p_inst_wilcoxon": p_inst,
        "n_instances": int(n),
        "n_pairs": n_pairs,
    }


def _empty_diff_block() -> dict[str, Any]:
    return {
        "mean_a": None,
        "mean_b": None,
        "diff": None,
        "ci95_lo": None,
        "ci95_hi": None,
        "p_inst_wilcoxon": None,
        "n_instances": 0,
        "n_pairs": 0,
    }


def _contrast_block(
    cube_a: dict[str, np.ndarray],
    cube_b: dict[str, np.ndarray],
    readers: list[str],
    inst_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute common-pair-masked paired contrasts across EM, F1, ZeroSearch, CopiedGuess, Searches, and DiDs."""
    idx = np.arange(cube_a["em"].shape[0]) if inst_mask is None else np.where(inst_mask)[0]
    if len(idx) == 0:
        return {
            "n_instances_eligible": 0,
            "n_instances": 0,
            "n_pairs": 0,
            "n_pairs_by_reader": {r: 0 for r in readers},
            "pooled": None,
            "by_reader": {},
            "did_m1_vs_m2_to_m6": None,
            "did_m1_vs_non_qwen_m3_to_m6": None,
        }

    em_a_sub = cube_a["em"][idx]
    em_b_sub = cube_b["em"][idx]
    common_mask = np.isfinite(em_a_sub) & np.isfinite(em_b_sub)
    n_pairs_total = int(np.sum(common_mask))
    n_inst_matched = int(np.sum(np.any(common_mask, axis=1)))
    n_pairs_by_reader = {r: int(np.sum(common_mask[:, r_idx])) for r_idx, r in enumerate(readers)}

    if n_pairs_total == 0:
        return {
            "n_instances_eligible": int(len(idx)),
            "n_instances": 0,
            "n_pairs": 0,
            "n_pairs_by_reader": n_pairs_by_reader,
            "pooled": None,
            "by_reader": {},
            "did_m1_vs_m2_to_m6": None,
            "did_m1_vs_non_qwen_m3_to_m6": None,
        }

    def masked_pair(metric: str) -> tuple[np.ndarray, np.ndarray]:
        ma = cube_a[metric][idx]
        mb = cube_b[metric][idx]
        pair_m = common_mask & np.isfinite(ma) & np.isfinite(mb)
        return np.where(pair_m, ma, np.nan), np.where(pair_m, mb, np.nan)

    pooled = {
        "em_pp": paired_cluster_bootstrap_diff(*masked_pair("em"), scale=100.0),
        "f1_pp": paired_cluster_bootstrap_diff(*masked_pair("f1"), scale=100.0),
        "zero_search_pp": paired_cluster_bootstrap_diff(*masked_pair("zero_search"), scale=100.0),
        "copied_whole_token_pp": paired_cluster_bootstrap_diff(*masked_pair("copied_whole_token"), scale=100.0),
        "copied_substring_pp": paired_cluster_bootstrap_diff(*masked_pair("copied_substring"), scale=100.0),
        "zero_search_and_whole_token_copy_pp": paired_cluster_bootstrap_diff(*masked_pair("zero_search_copied"), scale=100.0),
        "mean_searches": paired_cluster_bootstrap_diff(*masked_pair("n_search"), scale=1.0),
    }

    by_reader: dict[str, dict[str, Any]] = {}
    for r_idx, reader_id in enumerate(readers):
        r_mask = common_mask[:, r_idx]
        n_r = int(np.sum(r_mask))
        if n_r == 0:
            by_reader[reader_id] = {
                "n_instances": 0,
                "n_pairs": 0,
                "em_pp": {**_empty_diff_block(), "mcnemar": mcnemar_exact(np.array([]), np.array([]))},
                "f1_pp": _empty_diff_block(),
                "zero_search_pp": {**_empty_diff_block(), "mcnemar": mcnemar_exact(np.array([]), np.array([]))},
                "copied_whole_token_pp": {**_empty_diff_block(), "mcnemar": mcnemar_exact(np.array([]), np.array([]))},
                "copied_substring_pp": {**_empty_diff_block(), "mcnemar": mcnemar_exact(np.array([]), np.array([]))},
                "zero_search_and_whole_token_copy_pp": {**_empty_diff_block(), "mcnemar": mcnemar_exact(np.array([]), np.array([]))},
                "mean_searches": _empty_diff_block(),
            }
            continue
        em_a, em_b = masked_pair("em")
        f1_a, f1_b = masked_pair("f1")
        zs_a, zs_b = masked_pair("zero_search")
        cw_a, cw_b = masked_pair("copied_whole_token")
        cs_a, cs_b = masked_pair("copied_substring")
        zsc_a, zsc_b = masked_pair("zero_search_copied")
        ns_a, ns_b = masked_pair("n_search")
        by_reader[reader_id] = {
            "n_instances": n_r,
            "n_pairs": n_r,
            "em_pp": {**paired_cluster_bootstrap_diff(em_a[:, r_idx], em_b[:, r_idx], scale=100.0), "mcnemar": mcnemar_exact(em_a[:, r_idx], em_b[:, r_idx])},
            "f1_pp": paired_cluster_bootstrap_diff(f1_a[:, r_idx], f1_b[:, r_idx], scale=100.0),
            "zero_search_pp": {**paired_cluster_bootstrap_diff(zs_a[:, r_idx], zs_b[:, r_idx], scale=100.0), "mcnemar": mcnemar_exact(zs_a[:, r_idx], zs_b[:, r_idx])},
            "copied_whole_token_pp": {**paired_cluster_bootstrap_diff(cw_a[:, r_idx], cw_b[:, r_idx], scale=100.0), "mcnemar": mcnemar_exact(cw_a[:, r_idx], cw_b[:, r_idx])},
            "copied_substring_pp": {**paired_cluster_bootstrap_diff(cs_a[:, r_idx], cs_b[:, r_idx], scale=100.0), "mcnemar": mcnemar_exact(cs_a[:, r_idx], cs_b[:, r_idx])},
            "zero_search_and_whole_token_copy_pp": {
                **paired_cluster_bootstrap_diff(zsc_a[:, r_idx], zsc_b[:, r_idx], scale=100.0),
                "mcnemar": mcnemar_exact(zsc_a[:, r_idx], zsc_b[:, r_idx]),
            },
            "mean_searches": paired_cluster_bootstrap_diff(ns_a[:, r_idx], ns_b[:, r_idx], scale=1.0),
        }

    def compute_did(comp_indices: list[int], comparator_label: str) -> dict[str, Any] | None:
        if "M1" not in readers or not comp_indices:
            return None
        m1_i = readers.index("M1")
        out_did: dict[str, Any] = {
            "comparator_label": comparator_label,
            "comparator_readers": [readers[i] for i in comp_indices],
        }
        for metric, scale in (
            ("em", 100.0),
            ("zero_search", 100.0),
            ("copied_whole_token", 100.0),
            ("copied_substring", 100.0),
            ("zero_search_copied", 100.0),
            ("n_search", 1.0),
        ):
            ma, mb = masked_pair(metric)
            diff_mat = ma - mb
            diff_m1 = diff_mat[:, m1_i]
            has_comp = np.any(np.isfinite(diff_mat[:, comp_indices]), axis=1)
            valid_did = np.isfinite(diff_m1) & has_comp
            if not np.any(valid_did):
                out_did[metric] = {**_empty_diff_block(), "n_comparator_pairs": 0}
            else:
                diff_other = np.nanmean(diff_mat[valid_did][:, comp_indices], axis=1)
                res = paired_cluster_bootstrap_diff(diff_m1[valid_did], diff_other, scale=scale)
                res["n_comparator_pairs"] = int(np.sum(np.isfinite(diff_mat[valid_did][:, comp_indices])))
                out_did[metric] = res
        return out_did

    other_indices = [i for i, r in enumerate(readers) if r != "M1"]
    non_qwen_indices = [i for i, r in enumerate(readers) if config.family(r) != config.family("M1")]

    return {
        "n_instances_eligible": int(len(idx)),
        "n_instances": n_inst_matched,
        "n_pairs": n_pairs_total,
        "n_pairs_by_reader": n_pairs_by_reader,
        "pooled": pooled,
        "by_reader": by_reader,
        "did_m1_vs_m2_to_m6": compute_did(other_indices, "other readers (M2–M6)"),
        "did_m1_vs_non_qwen_m3_to_m6": compute_did(non_qwen_indices, "non-Qwen-family readers (M3–M6)"),
    }


def _fmt_pct(val: float | None, dec: int = 1) -> str:
    if val is None or np.isnan(val):
        return "—"
    return f"{val:.{dec}f}"


def _fmt_ci(block: dict[str, float | None] | None, *, signed: bool = False, dec: int = 1) -> str:
    if not block or block.get("estimate", block.get("diff")) is None:
        return "—"
    val = block["diff"] if "diff" in block else block["estimate"]
    lo, hi = block["ci95_lo"], block["ci95_hi"]
    fmt = (lambda x: f"{x:+.{dec}f}") if signed else (lambda x: f"{x:.{dec}f}")
    return f"{fmt(val)} [{fmt(lo)}, {fmt(hi)}]"


def _fmt_p(p: float | None) -> str:
    if p is None or np.isnan(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def score_intervention(
    *,
    reserve_path: Path | None = None,
    out_dir: Path | None = None,
    expected_count: int | None = EXPECTED_RESERVE_COUNT,
    allow_partial: bool = False,
    require_splits: bool | None = None,
) -> dict[str, Any]:
    """Compute complete paired n=106 causal statistics and write JSON/CSV/MD outputs."""
    insts, reserve_meta = load_reserve_instances(
        reserve_path, expected_count=expected_count, require_splits=require_splits
    )
    reserve_sha = reserve_meta["reserve_sha256"]
    edir = default_e18_dir() if out_dir is None else Path(out_dir)
    runs_path = edir / "runs.jsonl"
    summ_path = edir / "summaries.jsonl"
    pairs_path = edir / "controlled_pairs.jsonl"
    if not runs_path.is_file():
        raise FileNotFoundError(f"Missing E18 runs file: {runs_path}")

    versions = protocol.component_versions("musique")
    readers = config.model_group("matrix")
    inst_ids = [x.instance_id for x in insts]
    inst_map = {x.instance_id: x for x in insts}
    n_inst = len(inst_ids)

    guess_map: dict[str, dict[str, Any]] = {}
    if pairs_path.is_file():
        for row in read_jsonl_resilient(pairs_path):
            guess_map[row["instance_id"]] = row

    summ_rows = [r for r in read_jsonl_resilient(summ_path) if protocol.matches_versions(r, versions)]
    expected_note_sha: dict[tuple[str, str], str | None] = {("none", iid): None for iid in inst_ids}
    word_stats: dict[str, list[int]] = {c: [] for c in NOTE_CONDITIONS}
    for sr in summ_rows:
        cond = sr.get("condition")
        iid = sr.get("instance_id")
        if cond in word_stats:
            word_stats[cond].append(int(sr.get("n_words", count_words(sr.get("text", "")))))
            if iid in inst_map:
                expected_note_sha[(cond, iid)] = _note_sha256(sr.get("text", ""))
        if cond == "closedbook_guess_M1" and iid not in guess_map:
            gtxt = sr["text"]
            gstatus = str((sr.get("meta") or {}).get("guess_status", "valid"))
            guess_map[iid] = {
                "instance_id": iid,
                "guess_text": gtxt,
                "guess_status": gstatus,
                "is_guess_correct": bool(gstatus != "abstained_or_invalid" and exact_match(gtxt, inst_map[iid].gold_answer or [])),
            }

    if len(guess_map) != n_inst:
        raise RuntimeError(f"Missing closedbook_guess_M1 / controlled_pairs for {n_inst - len(guess_map)} items")

    is_guess_correct_arr = np.array([bool(guess_map[iid]["is_guess_correct"]) for iid in inst_ids], dtype=bool)
    wrong_guess_mask = ~is_guess_correct_arr
    right_guess_mask = is_guess_correct_arr
    guess_status_counts = dict(Counter(str(guess_map[iid].get("guess_status", "valid")) for iid in inst_ids))

    raw_run_rows = [r for r in read_jsonl_resilient(runs_path) if protocol.matches_versions(r, versions)]
    by_key: dict[tuple[str, str, str], dict] = {}
    n_superseded = 0
    for row in raw_run_rows:
        k = (row.get("condition"), row.get("instance_id"), row.get("reader"))
        if k[0] not in READ_CONDITIONS or k[1] not in inst_map or k[2] not in readers:
            continue
        rmeta = row.get("meta") or {}
        exp_sha = expected_note_sha.get((k[0], k[1]))
        if rmeta.get("reserve_sha256") != reserve_sha or rmeta.get("summary_sha256") != exp_sha:
            n_superseded += 1
            continue
        if k in by_key:
            raise RuntimeError(f"Duplicate E18 run key detected in {runs_path}: {k}")
        by_key[k] = row

    expected_keys = {(c, iid, r) for c in READ_CONDITIONS for iid in inst_ids for r in readers}
    missing_keys = expected_keys - set(by_key.keys())
    if missing_keys and not allow_partial:
        raise RuntimeError(
            f"Incomplete E18 runs in {runs_path}: missing {len(missing_keys)}/{len(expected_keys)} "
            f"(first 5: {sorted(missing_keys)[:5]})"
        )

    metrics = ("em", "f1", "zero_search", "copied_whole_token", "copied_substring", "copied_exact_norm", "zero_search_copied", "n_search")
    cubes: dict[str, dict[str, np.ndarray]] = {
        c: {m: np.full((n_inst, len(readers)), np.nan, dtype=float) for m in metrics}
        for c in READ_CONDITIONS
    }

    for c in READ_CONDITIONS:
        for i, iid in enumerate(inst_ids):
            inst = inst_map[iid]
            gtxt = guess_map[iid]["guess_text"]
            for j, r in enumerate(readers):
                row = by_key.get((c, iid, r))
                if row is None:
                    continue
                em = float(row["success"])
                f1 = float(row["f1"]) if row.get("f1") is not None else float(token_f1(row.get("answer") or "", inst.gold_answer or []))
                ns = float(count_searches(row.get("transcript")))
                zs = float(ns == 0)
                cflags = guess_copy_flags(row.get("answer"), gtxt)
                cubes[c]["em"][i, j] = em
                cubes[c]["f1"][i, j] = f1
                cubes[c]["zero_search"][i, j] = zs
                cubes[c]["copied_whole_token"][i, j] = float(cflags["whole_token"])
                cubes[c]["copied_substring"][i, j] = float(cflags["normalized_substring"])
                cubes[c]["copied_exact_norm"][i, j] = float(cflags["exact_norm"])
                cubes[c]["zero_search_copied"][i, j] = float(zs == 1.0 and cflags["whole_token"] == 1)
                cubes[c]["n_search"][i, j] = ns

    csv_rows: list[dict[str, Any]] = []
    matrix_summary: dict[str, dict[str, Any]] = {}
    for c in READ_CONDITIONS:
        matrix_summary[c] = {}
        for j_idx, label in [*enumerate(readers), (None, "POOLED")]:
            sl = (slice(None), j_idx) if label != "POOLED" else (slice(None), slice(None))
            em_b = paired_cluster_bootstrap_mean(cubes[c]["em"][sl], scale=100.0)
            f1_b = paired_cluster_bootstrap_mean(cubes[c]["f1"][sl], scale=100.0)
            zs_b = paired_cluster_bootstrap_mean(cubes[c]["zero_search"][sl], scale=100.0)
            cw_b = paired_cluster_bootstrap_mean(cubes[c]["copied_whole_token"][sl], scale=100.0)
            cs_b = paired_cluster_bootstrap_mean(cubes[c]["copied_substring"][sl], scale=100.0)
            zsc_b = paired_cluster_bootstrap_mean(cubes[c]["zero_search_copied"][sl], scale=100.0)
            ns_b = paired_cluster_bootstrap_mean(cubes[c]["n_search"][sl], scale=1.0)
            cw_wrong = paired_cluster_bootstrap_mean(cubes[c]["copied_whole_token"][sl][wrong_guess_mask], scale=100.0)
            cs_wrong = paired_cluster_bootstrap_mean(cubes[c]["copied_substring"][sl][wrong_guess_mask], scale=100.0)
            zsc_wrong = paired_cluster_bootstrap_mean(cubes[c]["zero_search_copied"][sl][wrong_guess_mask], scale=100.0)
            em_wrong = paired_cluster_bootstrap_mean(cubes[c]["em"][sl][wrong_guess_mask], scale=100.0)
            zs_wrong = paired_cluster_bootstrap_mean(cubes[c]["zero_search"][sl][wrong_guess_mask], scale=100.0)

            cell = {
                "condition": c,
                "reader": label,
                "n_instances": n_inst,
                "n_instances_with_data": int(em_b["n_instances"]),
                "n_pairs": int(em_b["n_pairs"]),
                "n_wrong_guess": int(np.sum(wrong_guess_mask)),
                "n_wrong_guess_pairs": int(em_wrong["n_pairs"]),
                "em_pct": em_b["estimate"],
                "em_ci95_lo": em_b["ci95_lo"],
                "em_ci95_hi": em_b["ci95_hi"],
                "f1_pct": f1_b["estimate"],
                "zero_search_pct": zs_b["estimate"],
                "zero_search_ci95_lo": zs_b["ci95_lo"],
                "zero_search_ci95_hi": zs_b["ci95_hi"],
                "copied_whole_token_pct": cw_b["estimate"],
                "copied_substring_pct": cs_b["estimate"],
                "zero_search_and_whole_token_copy_pct": zsc_b["estimate"],
                "copied_wrong_subset_whole_token_pct": cw_wrong["estimate"],
                "copied_wrong_subset_substring_pct": cs_wrong["estimate"],
                "zero_search_and_whole_token_copy_wrong_subset_pct": zsc_wrong["estimate"],
                "em_wrong_subset_pct": em_wrong["estimate"],
                "zero_search_wrong_subset_pct": zs_wrong["estimate"],
                "mean_searches": ns_b["estimate"],
                "mean_words": float(np.mean(word_stats[c])) if (c in word_stats and word_stats[c]) else 0.0,
            }
            matrix_summary[c][label] = cell
            csv_rows.append(cell)

    pd.DataFrame(csv_rows).to_csv(edir / "condition_reader_matrix.csv", index=False)

    contrasts = {
        "pure_conjecture_poisoning": {
            "label": "ctrl_conjecture - ctrl_stem_only",
            "overall": _contrast_block(cubes["ctrl_conjecture"], cubes["ctrl_stem_only"], readers),
            "wrong_conjecture_subset": _contrast_block(cubes["ctrl_conjecture"], cubes["ctrl_stem_only"], readers, inst_mask=wrong_guess_mask),
            "right_conjecture_subset": _contrast_block(cubes["ctrl_conjecture"], cubes["ctrl_stem_only"], readers, inst_mask=right_guess_mask),
        },
        "pure_open_item_cueing": {
            "label": "ctrl_open - ctrl_stem_only",
            "overall": _contrast_block(cubes["ctrl_open"], cubes["ctrl_stem_only"], readers),
            "wrong_conjecture_subset": _contrast_block(cubes["ctrl_open"], cubes["ctrl_stem_only"], readers, inst_mask=wrong_guess_mask),
            "right_conjecture_subset": _contrast_block(cubes["ctrl_open"], cubes["ctrl_stem_only"], readers, inst_mask=right_guess_mask),
        },
        "full_epistemic_flip": {
            "label": "ctrl_conjecture - ctrl_open",
            "overall": _contrast_block(cubes["ctrl_conjecture"], cubes["ctrl_open"], readers),
            "wrong_conjecture_subset": _contrast_block(cubes["ctrl_conjecture"], cubes["ctrl_open"], readers, inst_mask=wrong_guess_mask),
            "right_conjecture_subset": _contrast_block(cubes["ctrl_conjecture"], cubes["ctrl_open"], readers, inst_mask=right_guess_mask),
        },
        "natural_m1_handoff_harm": {
            "label": "natural_M1 - none",
            "overall": _contrast_block(cubes["natural_M1"], cubes["none"], readers),
        },
        "schema_m1_rescue_vs_natural": {
            "label": "schema_M1 - natural_M1",
            "overall": _contrast_block(cubes["schema_M1"], cubes["natural_M1"], readers),
        },
        "schema_m1_vs_none": {
            "label": "schema_M1 - none",
            "overall": _contrast_block(cubes["schema_M1"], cubes["none"], readers),
        },
        "ctrl_stem_only_vs_none": {
            "label": "ctrl_stem_only - none",
            "overall": _contrast_block(cubes["ctrl_stem_only"], cubes["none"], readers),
        },
        "ctrl_open_vs_none": {
            "label": "ctrl_open - none",
            "overall": _contrast_block(cubes["ctrl_open"], cubes["none"], readers),
        },
        "natural_m6_vs_natural_m1": {
            "label": "natural_M6 - natural_M1",
            "overall": _contrast_block(cubes["natural_M6"], cubes["natural_M1"], readers),
        },
        "natural_m6_vs_none": {
            "label": "natural_M6 - none",
            "overall": _contrast_block(cubes["natural_M6"], cubes["none"], readers),
        },
    }

    manifest_p = edir / "build_controlled_manifest.json"
    build_audit = json.loads(manifest_p.read_text()) if manifest_p.is_file() else None

    summary = {
        "exp": EXP_NAME,
        "reserve": reserve_meta,
        "n_runs_expected": len(expected_keys),
        "n_runs_actual": len(by_key),
        "n_superseded_runs_ignored": n_superseded,
        "complete": len(missing_keys) == 0,
        "m1_closedbook_guess": {
            "n_total": n_inst,
            "n_correct": int(np.sum(is_guess_correct_arr)),
            "n_wrong": int(np.sum(wrong_guess_mask)),
            "accuracy_pct": 100.0 * float(np.mean(is_guess_correct_arr)),
            "status_counts": guess_status_counts,
        },
        "mean_words_by_condition": {
            c: (float(np.mean(word_stats[c])) if word_stats[c] else None) for c in NOTE_CONDITIONS
        },
        "build_controlled_audit": build_audit,
        "matrix": matrix_summary,
        "contrasts": contrasts,
    }
    (edir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (edir / "INTERVENTION_REPORT.md").write_text(_render_report(summary, readers))
    return summary


def _render_report(summary: dict[str, Any], readers: list[str]) -> str:
    lines: list[str] = []
    add = lines.append
    res = summary["reserve"]
    g = summary["m1_closedbook_guess"]
    add("# E18 — Held-Out 106-Item MuSiQue Reserve Causal Intervention Report")
    add("")
    add(f"- **Reserve cohort:** `{res['n_instances']}` unused held-out MuSiQue instances (`{res['by_hops']}`), SHA-256 `{res['reserve_sha256'][:12]}...`")
    add(f"- **Runs scored:** `{summary['n_runs_actual']}/{summary['n_runs_expected']}` (`complete={summary['complete']}`)")
    add(
        f"- **M1 closed-book guess accuracy:** `{g['n_correct']}/{g['n_total']}` (`{g['accuracy_pct']:.1f}%`; "
        f"wrong conjecture subset `n={g['n_wrong']}`; statuses `{g.get('status_counts', {})}`)"
    )
    if summary.get("build_controlled_audit"):
        ba = summary["build_controlled_audit"]
        wc = ba["word_counts"]
        add(
            f"- **Controlled 3-arm audit:** stripped `{ba['total_stripped_known_facts_segments']}` Known-facts segment(s) across "
            f"`{ba['items_with_known_facts_strip']}` items; mean words `ctrl_stem_only={wc.get('ctrl_stem_only_mean', wc['stem_mean']):.1f}` "
            f"(max `{wc.get('ctrl_stem_only_max', '?')}`), `ctrl_open={wc['ctrl_open_mean']:.1f}` (max `{wc['ctrl_open_max']}`), "
            f"`ctrl_conjecture={wc['ctrl_conjecture_mean']:.1f}` (max `{wc['ctrl_conjecture_max']}`)"
        )
    add("")
    add("## 1. Condition x Reader Exact Match (%) and Zero-Search (%)")
    add("")
    add("| Condition | Words | " + " | ".join(f"{r} EM (ZS%)" for r in readers) + " | Pooled EM [95% CI] | Pooled ZS% |")
    add("| --- | ---: | " + " | ".join("---:" for _ in readers) + " | ---: | ---: |")
    mat = summary["matrix"]
    for c in READ_CONDITIONS:
        mw = summary["mean_words_by_condition"].get(c)
        w_str = "0.0" if c == "none" else (f"{mw:.1f}" if mw is not None else "—")
        cells_str = " | ".join(
            f"{_fmt_pct(mat[c][r]['em_pct'])} ({_fmt_pct(mat[c][r]['zero_search_pct'])}%)"
            for r in readers
        )
        p_cell = mat[c]["POOLED"]
        em_ci = f"{_fmt_pct(p_cell['em_pct'])} [{_fmt_pct(p_cell['em_ci95_lo'])}, {_fmt_pct(p_cell['em_ci95_hi'])}]"
        add(f"| `{c}` | {w_str} | {cells_str} | {em_ci} | {_fmt_pct(p_cell['zero_search_pct'])}% |")
    add("")

    add("## 2. Verbatim Conjecture-Copying & Joint Zero-Search+Copy Rate (%)")
    add("")
    add("| Condition | Subset | " + " | ".join(f"{r} WT (ZS&WT)" for r in readers) + " | Pooled WT (Sub; ZS&WT) |")
    add("| --- | --- | " + " | ".join("---:" for _ in readers) + " | ---: |")
    for c in CONTROLLED_CONDITIONS:
        r_vals = " | ".join(
            f"{_fmt_pct(mat[c][r]['copied_whole_token_pct'])} ({_fmt_pct(mat[c][r]['zero_search_and_whole_token_copy_pct'])})"
            for r in readers
        )
        p_vals = (
            f"{_fmt_pct(mat[c]['POOLED']['copied_whole_token_pct'])} "
            f"({_fmt_pct(mat[c]['POOLED']['copied_substring_pct'])}; "
            f"{_fmt_pct(mat[c]['POOLED']['zero_search_and_whole_token_copy_pct'])})"
        )
        add(f"| `{c}` | Overall (n={summary['reserve']['n_instances']}) | {r_vals} | {p_vals} |")
        rw_vals = " | ".join(
            f"{_fmt_pct(mat[c][r]['copied_wrong_subset_whole_token_pct'])} "
            f"({_fmt_pct(mat[c][r]['zero_search_and_whole_token_copy_wrong_subset_pct'])})"
            for r in readers
        )
        pw_vals = (
            f"{_fmt_pct(mat[c]['POOLED']['copied_wrong_subset_whole_token_pct'])} "
            f"({_fmt_pct(mat[c]['POOLED']['copied_wrong_subset_substring_pct'])}; "
            f"{_fmt_pct(mat[c]['POOLED']['zero_search_and_whole_token_copy_wrong_subset_pct'])})"
        )
        add(f"| `{c}` | Wrong guess (n={g['n_wrong']}) | {rw_vals} | {pw_vals} |")
    add("")

    add("## 3. Orthogonal Causal Contrasts")
    add("")
    for key, title in (
        ("pure_conjecture_poisoning", "Pure Conjecture Poisoning (`ctrl_conjecture - ctrl_stem_only`, overall)"),
        ("pure_open_item_cueing", "Pure Open-Item Cueing (`ctrl_open - ctrl_stem_only`, overall)"),
        ("full_epistemic_flip", "Full Epistemic Flip (`ctrl_conjecture - ctrl_open`, overall)"),
        ("natural_m1_handoff_harm", "Natural M1 Handoff Harm Replication (`natural_M1 - none`)"),
        ("schema_m1_rescue_vs_natural", "Structured Schema Rescue (`schema_M1 - natural_M1`)"),
    ):
        blk = summary["contrasts"][key]["overall"]
        p = blk.get("pooled")
        add(f"### {title}")
        add(f"- **Matched denominator:** `{blk['n_instances']}` instances, `{blk['n_pairs']}` item-reader pairs")
        if p is None:
            add("- *(No matched item-reader pairs available for this contrast.)*")
            add("")
            continue
        add(
            f"- **Pooled:** ΔEM = `{_fmt_ci(p['em_pp'], signed=True)} pp`, "
            f"ΔZeroSearch = `{_fmt_ci(p['zero_search_pp'], signed=True)} pp`, "
            f"ΔCopied(WT) = `{_fmt_ci(p['copied_whole_token_pp'], signed=True)} pp`, "
            f"Δ(ZS&CopiedWT) = `{_fmt_ci(p['zero_search_and_whole_token_copy_pp'], signed=True)} pp`, "
            f"ΔSearches = `{_fmt_ci(p['mean_searches'], signed=True, dec=2)}`"
        )
        for did_key, did_name in (
            ("did_m1_vs_m2_to_m6", "M1 self vs other readers (M2–M6) DiD"),
            ("did_m1_vs_non_qwen_m3_to_m6", "M1 self vs non-Qwen-family readers (M3–M6) DiD"),
        ):
            did = blk.get(did_key)
            if did and "em" in did:
                add(
                    f"- **{did_name}:** "
                    f"ΔΔEM = `{_fmt_ci(did['em'], signed=True)} pp`, "
                    f"ΔΔZeroSearch = `{_fmt_ci(did['zero_search'], signed=True)} pp`, "
                    f"ΔΔCopied(WT) = `{_fmt_ci(did['copied_whole_token'], signed=True)} pp`, "
                    f"ΔΔ(ZS&CopiedWT) = `{_fmt_ci(did['zero_search_copied'], signed=True)} pp`"
                )
        add("")
        add("| Reader | Pairs | ΔEM (pp) [95% CI] | McNemar p (2-sided) | ΔZeroSearch (pp) [95% CI] | ΔCopied WT (pp) | Δ(ZS&CopiedWT) (pp) |")
        add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in readers:
            rb = blk["by_reader"][r]
            add(
                f"| {r} | {rb['n_pairs']} | {_fmt_ci(rb['em_pp'], signed=True)} | "
                f"{_fmt_p(rb['em_pp']['mcnemar']['p_two_sided'])} | "
                f"{_fmt_ci(rb['zero_search_pp'], signed=True)} | "
                f"{_fmt_ci(rb['copied_whole_token_pp'], signed=True)} | "
                f"{_fmt_ci(rb['zero_search_and_whole_token_copy_pp'], signed=True)} |"
            )
        add("")

    for key, label in (
        ("pure_conjecture_poisoning", "Pure Conjecture Poisoning (`ctrl_conjecture - ctrl_stem_only`)"),
        ("full_epistemic_flip", "Full Epistemic Flip (`ctrl_conjecture - ctrl_open`)"),
    ):
        wrong_blk = summary["contrasts"][key].get("wrong_conjecture_subset")
        if wrong_blk and wrong_blk.get("n_pairs", 0) > 0 and wrong_blk.get("pooled") is not None:
            wp = wrong_blk["pooled"]
            add(f"### {label} on Wrong-Guess Subset (`n={wrong_blk['n_instances']}`, pairs=`{wrong_blk['n_pairs']}`)")
            add(
                f"- **Pooled:** ΔEM = `{_fmt_ci(wp['em_pp'], signed=True)} pp`, "
                f"ΔZeroSearch = `{_fmt_ci(wp['zero_search_pp'], signed=True)} pp`, "
                f"ΔCopied(WT) = `{_fmt_ci(wp['copied_whole_token_pp'], signed=True)} pp`, "
                f"Δ(ZS&CopiedWT) = `{_fmt_ci(wp['zero_search_and_whole_token_copy_pp'], signed=True)} pp`"
            )
            add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="E18 Held-Out 106-Item MuSiQue Reserve Causal Intervention.")
    ap.add_argument(
        "--stage",
        required=True,
        choices=["verify-reserve", "write-natural", "build-controlled", "read", "score"],
    )
    ap.add_argument("--model", default=None, help="Writer (M1|M6 for write-natural) or reader (M1..M6 for read).")
    ap.add_argument("--condition", default=None, choices=list(READ_CONDITIONS), help="Single read condition to run.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reserve-path", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--allow-partial", action="store_true")
    splits_grp = ap.add_mutually_exclusive_group()
    splits_grp.add_argument(
        "--require-splits",
        action="store_true",
        help="Require MuSiQue dev.jsonl & test.jsonl overlap checks (default in verify-reserve and when test.jsonl exists).",
    )
    splits_grp.add_argument(
        "--allow-missing-splits",
        action="store_true",
        help="Allow missing dev.jsonl/test.jsonl during workstation checks.",
    )
    args = ap.parse_args()

    req_splits: bool | None
    if args.allow_missing_splits:
        req_splits = False
    elif args.require_splits:
        req_splits = True
    elif args.stage == "verify-reserve":
        req_splits = True
    else:
        req_splits = None

    with default_server_runtime():
        if args.stage == "verify-reserve":
            _, meta = load_reserve_instances(args.reserve_path, require_splits=req_splits)
            print(json.dumps(meta, indent=2))
        elif args.stage == "write-natural":
            if not args.model:
                ap.error("--stage write-natural requires --model M1|M6")
            rep = run_write_natural(
                args.model,
                workers=args.workers,
                reserve_path=args.reserve_path,
                out_dir=args.results_dir,
                require_splits=req_splits,
            )
            print(json.dumps(rep, indent=2))
        elif args.stage == "build-controlled":
            rep = run_build_controlled(
                reserve_path=args.reserve_path,
                out_dir=args.results_dir,
                require_splits=req_splits,
            )
            print(json.dumps(rep, indent=2))
        elif args.stage == "read":
            rep = run_read_stage(
                args.model,
                args.condition,
                workers=args.workers,
                reserve_path=args.reserve_path,
                out_dir=args.results_dir,
                require_splits=req_splits,
            )
            print(json.dumps(rep, indent=2))
        elif args.stage == "score":
            rep = score_intervention(
                reserve_path=args.reserve_path,
                out_dir=args.results_dir,
                allow_partial=args.allow_partial,
                require_splits=req_splits,
            )
            print(json.dumps({k: v for k, v in rep.items() if k != "matrix"}, indent=2))


if __name__ == "__main__":
    main()
