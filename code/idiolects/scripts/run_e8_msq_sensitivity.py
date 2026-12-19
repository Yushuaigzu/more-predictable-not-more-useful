"""E8 MuSiQue Untruncated Error-Taxonomy Sensitivity Runner (Non-Destructive).

Fixes all three causes of the 23.3% 'other' rate in original E8 MuSiQue:
  1. Replays SearchEnv (when inst.meta['raw'] is available) and renders FULL replayed
     observations and FULL thoughts (no per-step 1500/300 char caps), with only a
     48,000-char whole-transcript safety cap if an outlier approaches J's 32k context
     (logging `transcript_clipped: bool` and `replay_fallback_steps` per row).
     Also supports `--hold-prompt-fixed` (untruncated Action | Observation only)
     alongside the default `--with-gold-and-thought`.
  2. Uses J (gpt-oss-20b) with true C23 16,384-token retry whenever `finish_reason == "length"`
     (checked on both fresh and cached responses) OR `parse_strict_error_label` fails to find
     a standalone/final label, normalizing Unicode hyphens (`\u2010`..`\u2015`, `\u2212`)
     and separating persistent parse failures (`unparsed_fallback=True`) from genuine `other`.
  3. Versions `prompt_version` & `parser_version` in the resume key, requires exact 6,392
     expected MuSiQue failure keys in complete mode on server E4, and computes ALL before/after
     comparative percentages strictly on the matched inner-join cohort.

Strictly non-destructive:
  - Reads `results/E4/runs.jsonl`, `results/E4/summaries.jsonl`, and (in --stage score)
    `results/E8/errors.jsonl`.
  - Writes ONLY to `results/E8/errors_msq_untruncated*.jsonl` and
    `results/E8/msq_taxonomy_sensitivity*.json` (plus queue spec on --stage enqueue --write).
  - NEVER modifies `results/E8/errors.jsonl` or `results/cells/T16.csv`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, judge, protocol
from idiolects.experiments import analyses
from idiolects.llm import LLM, pmap, strip_thinking
from idiolects.schemas import Instance, io, load_instances
from idiolects.tasks.musique import SEARCH, SearchEnv
from scripts.tier1_common import (
    QUEUE_DIR,
    assert_unique_caches,
    default_server_runtime,
    read_jsonl_resilient,
    verify_e4_complete,
    verify_release_gates,
    write_specs,
)
from scripts.tier2_common import add_dry_run_flags

DEFAULT_E8_SENS_PRIORITY = 82
E8_FALLBACK_MAX_TOKENS = (16384,)
MAX_TRANSCRIPT_CHARS = 48000
EXPECTED_MSQ_FAIL_COUNT = 6392

PROMPT_VERSION_GOLD_THOUGHT = "msq_untrunc_v2_gold_thought"
PROMPT_VERSION_HOLD_FIXED = "msq_untrunc_v2_obs_only"
PARSER_VERSION = "strict_label_v2"

VALID_ERR_LABELS = tuple(judge.ERR_LABELS)
HYPHEN_ERR_LABELS = ("missing-in-summary", "misread-summary", "wrong-in-summary", "reader-planning")
UNICODE_HYPHENS_RE = re.compile(r"[\u2010-\u2015\u2212\ufe63\uff0d]")

_LABEL_PREFIX_RE = re.compile(
    r"^(?:[-*•>]\s*|\d+[.)]\s*)?(?:final\s+)?(?:label|answer|cause|category|classification)\s*(?::|=|\bis)\s*",
    re.I,
)
_EXPLICIT_ASSIGN_RE = re.compile(
    r"(?:^|[\s(])(?:final\s+)?(?:label|answer|cause|category|classification)\s*(?::|=|\bis)\s*[`\"'*]*\b("
    + "|".join(re.escape(lab) for lab in VALID_ERR_LABELS)
    + r")\b[`\"'*.,;!]*(?=$|[\s).,;!])",
    re.I,
)
_HYPHEN_TOKEN_RE = re.compile(
    r"(?<![a-z0-9-])(" + "|".join(re.escape(lab) for lab in HYPHEN_ERR_LABELS) + r")(?![a-z0-9-])",
    re.I,
)
_CLAUSE_BOUNDARY_RE = re.compile(r"[.,;\n]|\b(?:but|however|instead)\b", re.I)
_NEGATION_RE = re.compile(
    r"\b(?:not|no|isn't|is not|aren't|are not|neither|nor|rather than|instead of|vs\.?|versus"
    r"|reject(?:ed)?|discard(?:ed)?|exclude[ds]?|rule[ds]?\s+out|wrong|incorrect|false)\b",
    re.I,
)
_TRAILING_REJECTION_RE = re.compile(
    r"^\s*(?:\(\s*(?:rejected|wrong|incorrect|false|ruled out)\s*\)|is\s+(?:not|wrong|incorrect|false|ruled out)\b)",
    re.I,
)


def default_e8_dir(results_root: Path | None = None) -> Path:
    base = config.RESULTS if results_root is None else results_root
    return base / "E8"


def _prompt_version(hold_prompt_fixed: bool = False) -> str:
    return PROMPT_VERSION_HOLD_FIXED if hold_prompt_fixed else PROMPT_VERSION_GOLD_THOUGHT


def _output_paths(e8_dir: Path, hold_prompt_fixed: bool = False) -> tuple[Path, Path]:
    if hold_prompt_fixed:
        return e8_dir / "errors_msq_untruncated_obs_only.jsonl", e8_dir / "msq_taxonomy_sensitivity_obs_only.json"
    return e8_dir / "errors_msq_untruncated.jsonl", e8_dir / "msq_taxonomy_sensitivity.json"


def load_musique_instances(
    *,
    instances_path: Path | None = None,
    results_root: Path | None = None,
) -> dict[str, Instance]:
    """Load MuSiQue test instances from data/instances/musique/test.jsonl or E1 pools as fallback."""
    if instances_path is not None:
        p = Path(instances_path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing MuSiQue instances file: {p}")
        return {x.instance_id: x for x in load_instances(p)}

    test_p = config.instances_path("musique", "test")
    if test_p.is_file() and test_p.stat().st_size > 0:
        return {x.instance_id: x for x in load_instances(test_p)}

    res = config.RESULTS if results_root is None else results_root
    merged: dict[str, Instance] = {}
    for rel in (
        Path("E1/musique_source_v2/eligible.jsonl"),
        Path("E1/musique_source_train/test_reserve_pool.jsonl"),
    ):
        cand = res / rel
        if cand.is_file():
            for inst in load_instances(cand):
                merged[inst.instance_id] = inst
    if not merged:
        raise FileNotFoundError(
            f"Could not locate MuSiQue test instances at {test_p} or E1 reserve pools under {res}"
        )
    return merged


def render_transcript_detailed(
    run_row: dict[str, Any],
    inst: Instance,
    *,
    hold_prompt_fixed: bool = False,
    max_transcript_chars: int | None = MAX_TRANSCRIPT_CHARS,
    top_k: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Render full-observation MSQ transcript via SearchEnv replay without 1500/300 char caps."""
    steps = run_row.get("transcript") or []
    raw_ex = (inst.meta or {}).get("raw")
    env: SearchEnv | None = None
    if isinstance(raw_ex, dict) and raw_ex.get("paragraphs"):
        k = int(config.task_cfg("musique")["top_k"] if top_k is None else top_k)
        env = SearchEnv(raw_ex, k, list(inst.gold_answer or []), set((inst.meta or {}).get("prefix_retrieved", [])))

    step_lines: list[str] = []
    replay_total_search_steps = 0
    replay_fallback_steps = 0
    for idx, s in enumerate(steps, 1):
        thought = (s.get("thought") or "").strip()
        action = (s.get("action") or "").strip()
        is_search = bool(SEARCH.match(action))
        if is_search:
            replay_total_search_steps += 1
        raw_stored_obs = s.get("observation") or ""
        stored_obs = raw_stored_obs.strip()
        obs_text = stored_obs
        if env is not None and action and action != "<parse-failure>":
            replayed_obs, _ = env.step(action)
            if not raw_stored_obs or replayed_obs[:len(raw_stored_obs)] == raw_stored_obs or replayed_obs.strip().startswith(stored_obs):
                obs_text = replayed_obs.strip()
            elif is_search:
                replay_fallback_steps += 1
        elif is_search:
            replay_fallback_steps += 1

        if hold_prompt_fixed:
            step_lines.append(f"Action: {action} | Observation: {obs_text}")
        else:
            step_lines.append(f"Step {idx} | Thought: {thought} | Action: {action} | Observation: {obs_text}")

    tail_lines: list[str] = []
    if not hold_prompt_fixed:
        ans = run_row.get("answer")
        ans_str = str(ans).strip() if ans is not None and str(ans).strip() else "(none submitted)"
        gold_str = ", ".join(str(g) for g in (inst.gold_answer or []))
        tail_lines = [
            f"Final answer submitted: {ans_str}",
            f"Gold correct answer(s): {gold_str}",
        ]

    body = "\n".join(step_lines)
    tail = "\n".join(tail_lines)
    full_text = f"{body}\n{tail}".strip() if (body and tail) else (body or tail)
    transcript_clipped = False
    rendered = full_text
    if max_transcript_chars is not None and len(full_text) > max_transcript_chars:
        transcript_clipped = True
        clip_marker = "\n...[transcript clipped for 32k context]"
        if tail:
            body_budget = max(0, max_transcript_chars - len(tail) - len(clip_marker) - 1)
            clipped_body = body[:body_budget].rstrip()
            rendered = f"{clipped_body}{clip_marker}\n{tail}".strip()
        else:
            body_budget = max(0, max_transcript_chars - len(clip_marker))
            rendered = f"{body[:body_budget].rstrip()}{clip_marker}".strip()

    meta = {
        "replay_used": env is not None,
        "replay_total_search_steps": replay_total_search_steps,
        "replay_fallback_steps": replay_fallback_steps,
        "transcript_clipped": transcript_clipped,
        "transcript_chars_full": len(full_text),
        "transcript_chars_rendered": len(rendered),
    }
    return rendered, meta


def render_untruncated_transcript(
    run_row: dict[str, Any],
    inst: Instance,
    *,
    hold_prompt_fixed: bool = False,
    max_transcript_chars: int | None = MAX_TRANSCRIPT_CHARS,
    top_k: int | None = None,
) -> str:
    """Render full-observation MSQ reader transcript (see `render_transcript_detailed` for metadata)."""
    text, _ = render_transcript_detailed(
        run_row,
        inst,
        hold_prompt_fixed=hold_prompt_fixed,
        max_transcript_chars=max_transcript_chars,
        top_k=top_k,
    )
    return text


def _strip_wrapping(tok: str) -> str:
    return tok.strip().strip("`*\"'.,:;!()[]<> \t").lower()


def _normalize_unicode_hyphens(text: str) -> str:
    return UNICODE_HYPHENS_RE.sub("-", text or "")


def _clause_start(text: str, pos: int) -> int:
    last_end = 0
    for m in _CLAUSE_BOUNDARY_RE.finditer(text, 0, pos):
        last_end = m.end()
    return last_end


def _is_negated_or_rejected(text: str, start: int, end: int) -> bool:
    cstart = _clause_start(text, start)
    prefix_window = text[max(cstart, start - 50):start]
    if _NEGATION_RE.search(prefix_window):
        return True
    suffix_window = text[end:min(len(text), end + 30)]
    if _TRAILING_REJECTION_RE.search(suffix_window):
        return True
    return False


def parse_strict_error_label(raw_output: str) -> tuple[str, bool]:
    """Strictly parse a standalone/final label in judge.ERR_LABELS; returns (label, unparsed_fallback)."""
    cleaned = _normalize_unicode_hyphens(strip_thinking(raw_output or "")).strip()
    if not cleaned:
        return "other", True

    whole = _strip_wrapping(_LABEL_PREFIX_RE.sub("", cleaned))
    if whole in VALID_ERR_LABELS:
        return whole, False

    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if non_empty_lines:
        last_line = non_empty_lines[-1]
        cand_last = _strip_wrapping(_LABEL_PREFIX_RE.sub("", last_line))
        if cand_last in VALID_ERR_LABELS:
            return cand_last, False

    accepted_assigns: list[str] = []
    for m in _EXPLICIT_ASSIGN_RE.finditer(cleaned):
        if _is_negated_or_rejected(cleaned, m.start(), m.end()):
            continue
        accepted_assigns.append(m.group(1).lower())
    if accepted_assigns:
        return accepted_assigns[-1], False

    non_negated: list[str] = []
    for m in _HYPHEN_TOKEN_RE.finditer(cleaned):
        if _is_negated_or_rejected(cleaned, m.start(), m.end()):
            continue
        lab = m.group(1).lower()
        if lab not in non_negated:
            non_negated.append(lab)
    if len(non_negated) == 1:
        return non_negated[0], False

    return "other", True


def _safe_retry_max_tokens(prompt: str, target: int) -> int:
    avail = max(1024, 32768 - len(prompt) // 3 - 512)
    return min(target, avail)


def _extract_cached_finish_reason(llm: LLM, mid: str, messages: list[dict], max_tokens: int) -> str | None:
    """Inspect finish_reason from LLM's SQLite cache (or mock attribute) without extra API calls."""
    if hasattr(llm, "last_finish_reason") and isinstance(getattr(llm, "last_finish_reason"), str):
        return getattr(llm, "last_finish_reason")
    if not (hasattr(llm, "cache") and hasattr(llm, "_key") and llm.cache is not None):
        return None
    try:
        m = config.models()[mid]
        eff_max = max(max_tokens, 8192) if m.get("chat_kwargs", {}).get("enable_thinking") else max_tokens
        extra = dict(m.get("extra_body") or {})
        if m.get("chat_kwargs"):
            extra["chat_template_kwargs"] = m["chat_kwargs"]
        payload = {
            "kind": "chat",
            "messages": messages,
            "max_tokens": eff_max,
            "temperature": 0.0,
            "top_p": 1.0,
            "stop": None,
            "extra": extra,
            "sample": 0,
        }
        k = llm._key(mid, payload)
        if hasattr(llm.cache, "_conn"):
            row = llm.cache._conn().execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
            hit = json.loads(row[0]) if row is not None else None
        else:
            hit = llm.cache.get(k)
        if isinstance(hit, dict):
            choices = (hit.get("response") or {}).get("choices") or []
            if choices and isinstance(choices[0], dict):
                fr = choices[0].get("finish_reason")
                return str(fr) if fr is not None else None
    except Exception:
        return None
    return None


def _chat_with_finish_reason(
    llm: LLM,
    mid: str,
    messages: list[dict],
    *,
    max_tokens: int,
) -> tuple[str, str | None]:
    raw_out = llm.chat(mid, messages, max_tokens=max_tokens)
    finish_reason = _extract_cached_finish_reason(llm, mid, messages, max_tokens)
    return raw_out, finish_reason


def label_untruncated_detailed(
    llm: LLM,
    task_statement: str,
    key_facts: list[str],
    summary: str,
    transcript: str,
) -> dict[str, Any]:
    """Run J with default 8192 max_tokens and C23 16384 retry on finish_reason=length or parse failure."""
    prompt = config.prompt("judge_error").format(
        task_statement=task_statement,
        key_facts="\n".join(f"- {f}" for f in key_facts),
        summary=summary,
        transcript=transcript,
    )
    messages = [{"role": "user", "content": prompt}]

    retry_reason: str | None = None
    first_raw: str | None = None
    first_finish: str | None = None
    try:
        first_raw, first_finish = _chat_with_finish_reason(llm, judge.JUDGE, messages, max_tokens=judge._MAXTOK)
        lab_1, fallback_1 = parse_strict_error_label(first_raw)
        if first_finish == "length":
            retry_reason = "finish_reason_length"
        elif fallback_1:
            retry_reason = "unparsed_initial"
        else:
            return {
                "label": lab_1,
                "raw_output": first_raw,
                "unparsed_fallback": False,
                "retry_max_tokens": None,
                "finish_reason": first_finish,
                "retry_reason": None,
            }
    except RuntimeError as exc:
        msg = str(exc)
        if "finish_reason=length" not in msg and "no final text" not in msg:
            raise
        retry_reason = "runtime_length_error"

    last_exc: Exception | None = None
    for target_tok in E8_FALLBACK_MAX_TOKENS:
        eff_tok = _safe_retry_max_tokens(prompt, target_tok)
        try:
            raw_2, finish_2 = _chat_with_finish_reason(llm, judge.JUDGE, messages, max_tokens=eff_tok)
            lab_2, fallback_2 = parse_strict_error_label(raw_2)
            return {
                "label": lab_2,
                "raw_output": raw_2,
                "unparsed_fallback": bool(fallback_2),
                "retry_max_tokens": eff_tok,
                "finish_reason": finish_2,
                "retry_reason": retry_reason,
            }
        except RuntimeError as exc:
            msg = str(exc)
            if "finish_reason=length" not in msg and "no final text" not in msg:
                raise
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def label_untruncated_with_retry(
    llm: LLM,
    task_statement: str,
    key_facts: list[str],
    summary: str,
    transcript: str,
) -> tuple[str, str, bool, int | None]:
    """Compatibility wrapper returning (label, raw_output, unparsed_fallback, retry_max_tokens)."""
    res = label_untruncated_detailed(llm, task_statement, key_facts, summary, transcript)
    return res["label"], res["raw_output"], res["unparsed_fallback"], res["retry_max_tokens"]


def run_msq_untruncated_label(
    *,
    workers: int = 8,
    results_root: Path | None = None,
    instances_path: Path | None = None,
    llm: LLM | None = None,
    hold_prompt_fixed: bool = False,
) -> dict[str, Any]:
    """Label all failed E4 MuSiQue runs into results/E8/errors_msq_untruncated*.jsonl (non-destructive)."""
    res = config.RESULTS if results_root is None else Path(results_root)
    e4_runs_path = res / "E4" / "runs.jsonl"
    e4_summs_path = res / "E4" / "summaries.jsonl"
    e8_dir = default_e8_dir(res)
    out, _ = _output_paths(e8_dir, hold_prompt_fixed=hold_prompt_fixed)
    lock_dir = e8_dir / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    versions = protocol.component_versions("musique")
    prompt_version = _prompt_version(hold_prompt_fixed=hold_prompt_fixed)
    parser_version = PARSER_VERSION
    lock_name = "msq_untruncated_obs_only.lock" if hold_prompt_fixed else "msq_untruncated.lock"

    with (lock_dir / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fails = [
            r
            for r in read_jsonl_resilient(e4_runs_path)
            if r.get("task") == "musique"
            and r.get("condition") == "default"
            and r.get("budget") == "medium"
            and r.get("success") == 0
            and protocol.matches_versions(r, versions)
        ]
        summ = {
            (d["task"], d["instance_id"], d["writer"]): d["text"]
            for d in read_jsonl_resilient(e4_summs_path)
            if d.get("task") == "musique"
            and d.get("budget") == "medium"
            and d.get("condition") == analyses.SC_DEFAULT
            and protocol.matches_versions(d, versions)
        }
        insts = load_musique_instances(instances_path=instances_path, results_root=res)
        done = {
            (r["task"], r["instance_id"], r["writer"], r["reader"])
            for r in read_jsonl_resilient(out)
            if protocol.matches_versions(r, versions)
            and r.get("prompt_version") == prompt_version
            and r.get("parser_version") == parser_version
        }
        jobs = [
            r
            for r in fails
            if (r["task"], r["instance_id"], r["writer"], r["reader"]) not in done
        ]
        print(
            f"[E8 MSQ sensitivity ({prompt_version})] labeling {len(jobs)} failed MSQ runs "
            f"(already done: {len(fails) - len(jobs)}/{len(fails)})",
            flush=True,
        )
        if not jobs:
            return {
                "stage": "label",
                "prompt_version": prompt_version,
                "parser_version": parser_version,
                "total_fails": len(fails),
                "labeled": 0,
                "already_done": len(done),
                "output": str(out),
            }

        client = LLM() if llm is None else llm

        def do(r: dict[str, Any]) -> None:
            inst = insts[r["instance_id"]]
            tr, tr_meta = render_transcript_detailed(r, inst, hold_prompt_fixed=hold_prompt_fixed)
            s_text = summ[(r["task"], r["instance_id"], r["writer"])]
            res_lbl = label_untruncated_detailed(client, inst.task_statement, inst.key_facts, s_text, tr)
            lab = res_lbl["label"]
            fallback = bool(res_lbl["unparsed_fallback"])
            rec: dict[str, Any] = {
                "task": "musique",
                "instance_id": r["instance_id"],
                "writer": r["writer"],
                "reader": r["reader"],
                "label": lab,
                "raw_output": res_lbl["raw_output"],
                "unparsed_fallback": fallback,
                "genuine_other": bool(lab == "other" and not fallback),
                "finish_reason": res_lbl["finish_reason"],
                "c23_retry_reason": res_lbl["retry_reason"],
                "prompt_version": prompt_version,
                "parser_version": parser_version,
                "transcript": tr,
                "summary": s_text,
                "answer_submitted": r.get("answer"),
                "gold_answers": list(inst.gold_answer or []),
                "component_versions": dict(versions),
                "meta": {
                    **tr_meta,
                    **({"e8_max_tokens_retry": res_lbl["retry_max_tokens"]} if res_lbl["retry_max_tokens"] is not None else {}),
                },
            }
            io.append(out, rec)

        analyses._check_pmap(pmap(do, jobs, workers, "E8 MSQ sens"), "E8 MSQ sens")
        return {
            "stage": "label",
            "prompt_version": prompt_version,
            "parser_version": parser_version,
            "total_fails": len(fails),
            "labeled": len(jobs),
            "output": str(out),
        }


def _group_name(writer: str, reader: str) -> str:
    if writer == reader:
        return "Self (6 cells)"
    if config.family(writer) == config.family(reader):
        return "Same family (4 cells)"
    return "Cross family (26 cells)"


def _dist_from_series(labels: pd.Series) -> dict[str, Any]:
    n = int(len(labels))
    counts = {lab: int((labels == lab).sum()) if n else 0 for lab in VALID_ERR_LABELS}
    pcts = {lab: (100.0 * counts[lab] / n if n else 0.0) for lab in VALID_ERR_LABELS}
    return {"n": n, "counts": counts, "pct": pcts}


def _compare_matched_slice(sub_df: pd.DataFrame) -> dict[str, Any]:
    """Compute before/after label distribution strictly on the matched inner-join slice."""
    od = _dist_from_series(sub_df["label_orig"])
    ud = _dist_from_series(sub_df["label_untrunc"])
    delta_pp = {lab: ud["pct"][lab] - od["pct"][lab] for lab in VALID_ERR_LABELS}
    orig_other = od["pct"]["other"]
    untrunc_other = ud["pct"]["other"]
    rel_red = (100.0 * (orig_other - untrunc_other) / orig_other) if orig_other > 0 else None
    return {
        "original": od,
        "untruncated": ud,
        "delta_pp": delta_pp,
        "other_reduction_pp": orig_other - untrunc_other,
        "other_relative_reduction_pct": rel_red,
    }


def score_msq_sensitivity(
    *,
    results_root: Path | None = None,
    allow_partial: bool = False,
    hold_prompt_fixed: bool = False,
    expected_fail_count: int | None = None,
) -> dict[str, Any]:
    """Compare original E8/errors.jsonl MSQ rows vs errors_msq_untruncated*.jsonl on the matched inner-join."""
    res = config.RESULTS if results_root is None else Path(results_root)
    e8_dir = default_e8_dir(res)
    orig_path = e8_dir / "errors.jsonl"
    untrunc_path, score_out_path = _output_paths(e8_dir, hold_prompt_fixed=hold_prompt_fixed)
    e4_runs_path = res / "E4" / "runs.jsonl"

    if not orig_path.is_file():
        raise FileNotFoundError(f"Missing original E8 errors file: {orig_path}")
    if not untrunc_path.is_file():
        raise FileNotFoundError(f"Missing untruncated E8 MSQ file: {untrunc_path}")

    versions = protocol.component_versions("musique")
    prompt_version = _prompt_version(hold_prompt_fixed=hold_prompt_fixed)
    parser_version = PARSER_VERSION

    orig_rows = [
        r for r in read_jsonl_resilient(orig_path)
        if r.get("task") == "musique" and protocol.matches_versions(r, versions)
    ]
    untrunc_rows = [
        r for r in read_jsonl_resilient(untrunc_path)
        if r.get("task") == "musique"
        and protocol.matches_versions(r, versions)
        and r.get("prompt_version") == prompt_version
        and r.get("parser_version") == parser_version
    ]
    if not orig_rows:
        raise RuntimeError(f"No version-matched musique rows found in {orig_path}")
    if not untrunc_rows:
        raise RuntimeError(
            f"No version-matched musique rows found in {untrunc_path} for "
            f"(prompt_version={prompt_version!r}, parser_version={parser_version!r})"
        )

    eff_expected_count = (
        EXPECTED_MSQ_FAIL_COUNT
        if (expected_fail_count is None and results_root is None and not allow_partial)
        else expected_fail_count
    )

    expected_keys: set[tuple[str, str, str, str]] | None = None
    if e4_runs_path.is_file():
        expected_keys = {
            (r["task"], r["instance_id"], r["writer"], r["reader"])
            for r in read_jsonl_resilient(e4_runs_path)
            if r.get("task") == "musique"
            and r.get("condition") == "default"
            and r.get("budget") == "medium"
            and r.get("success") == 0
            and protocol.matches_versions(r, versions)
        }
    elif not allow_partial:
        raise FileNotFoundError(f"Missing E4 runs file required for complete-mode verification: {e4_runs_path}")

    if eff_expected_count is not None and expected_keys is not None and len(expected_keys) != eff_expected_count:
        raise RuntimeError(
            f"Expected {eff_expected_count} MuSiQue failure keys in {e4_runs_path}, found {len(expected_keys)}"
        )

    orig_df = pd.DataFrame(orig_rows)
    untrunc_df = pd.DataFrame(untrunc_rows)
    for name, df_check in (("errors.jsonl", orig_df), (untrunc_path.name, untrunc_df)):
        dup = int(df_check.duplicated(subset=["task", "instance_id", "writer", "reader"]).sum())
        if dup:
            raise RuntimeError(f"Duplicate keys ({dup}) found in {name}")

    orig_keys = set(zip(orig_df.task, orig_df.instance_id, orig_df.writer, orig_df.reader))
    untrunc_keys = set(zip(untrunc_df.task, untrunc_df.instance_id, untrunc_df.writer, untrunc_df.reader))

    if not allow_partial:
        assert expected_keys is not None
        miss_orig = expected_keys - orig_keys
        extra_orig = orig_keys - expected_keys
        miss_untrunc = expected_keys - untrunc_keys
        extra_untrunc = untrunc_keys - expected_keys
        if miss_orig or extra_orig or miss_untrunc or extra_untrunc:
            raise RuntimeError(
                f"Incomplete or mismatched E8 MSQ sensitivity keys vs expected={len(expected_keys)}: "
                f"orig(missing={len(miss_orig)}, extra={len(extra_orig)}), "
                f"untruncated(missing={len(miss_untrunc)}, extra={len(extra_untrunc)})"
            )

    if "meta" not in untrunc_df.columns:
        untrunc_df["meta"] = [{} for _ in range(len(untrunc_df))]
    untrunc_df["retry_16k"] = [
        isinstance(m, dict) and m.get("e8_max_tokens_retry") is not None for m in untrunc_df["meta"]
    ]
    untrunc_df["transcript_clipped"] = [
        bool(isinstance(m, dict) and m.get("transcript_clipped")) for m in untrunc_df["meta"]
    ]
    untrunc_df["replay_fallback_steps"] = [
        int(m.get("replay_fallback_steps", 0)) if isinstance(m, dict) else 0 for m in untrunc_df["meta"]
    ]

    merged = orig_df[["task", "instance_id", "writer", "reader", "label"]].merge(
        untrunc_df[
            [
                "task",
                "instance_id",
                "writer",
                "reader",
                "label",
                "unparsed_fallback",
                "retry_16k",
                "transcript_clipped",
                "replay_fallback_steps",
            ]
        ],
        on=["task", "instance_id", "writer", "reader"],
        how="inner",
        suffixes=("_orig", "_untrunc"),
    )
    if expected_keys is not None:
        keep_mask = [
            (t, iid, w, r) in expected_keys
            for t, iid, w, r in zip(merged.task, merged.instance_id, merged.writer, merged.reader)
        ]
        merged = merged[keep_mask].reset_index(drop=True)

    merged["group"] = [_group_name(w, r) for w, r in zip(merged.writer, merged.reader)]
    merged["unparsed_fallback"] = merged["unparsed_fallback"].fillna(False).astype(bool)

    groups = ("Self (6 cells)", "Same family (4 cells)", "Cross family (26 cells)")
    by_group = {g: _compare_matched_slice(merged[merged["group"] == g]) for g in groups}

    matrix_models = config.model_group("matrix")
    by_writer = {
        w: _compare_matched_slice(merged[merged["writer"] == w])
        for w in matrix_models
        if (merged["writer"] == w).any()
    }
    by_reader = {
        r: _compare_matched_slice(merged[merged["reader"] == r])
        for r in matrix_models
        if (merged["reader"] == r).any()
    }

    transitions: dict[str, dict[str, int]] = {}
    for lo in VALID_ERR_LABELS:
        sub_o = merged[merged["label_orig"] == lo]
        transitions[lo] = {lu: int((sub_o["label_untrunc"] == lu).sum()) for lu in VALID_ERR_LABELS}

    other_sub = merged[merged["label_orig"] == "other"]
    other_redistribution = {
        "n_orig_other": int(len(other_sub)),
        "to_label_counts": {lu: int((other_sub["label_untrunc"] == lu).sum()) for lu in VALID_ERR_LABELS},
        "to_label_pct": {
            lu: (100.0 * float((other_sub["label_untrunc"] == lu).mean()) if len(other_sub) else 0.0)
            for lu in VALID_ERR_LABELS
        },
    }

    n_paired = int(len(merged))
    n_fallback = int(merged["unparsed_fallback"].sum())
    n_total_other_untrunc = int((merged["label_untrunc"] == "other").sum())
    n_genuine_other = int(((merged["label_untrunc"] == "other") & (~merged["unparsed_fallback"])).sum())
    n_retry_16k = int(merged["retry_16k"].sum())
    n_clipped = int(merged["transcript_clipped"].sum())
    n_replay_fallback_rows = int((merged["replay_fallback_steps"] > 0).sum())

    report = {
        "exp": "E8_msq_untruncated_sensitivity",
        "non_destructive": True,
        "prompt_version": prompt_version,
        "parser_version": parser_version,
        "hold_prompt_fixed": bool(hold_prompt_fixed),
        "outputs_written": [str(untrunc_path), str(score_out_path)],
        "n_expected": len(expected_keys) if expected_keys is not None else n_paired,
        "n_original_raw": int(len(orig_df)),
        "n_untruncated_raw": int(len(untrunc_df)),
        "n_paired": n_paired,
        "n_orig_only_dropped": int(len(orig_keys - set(zip(merged.task, merged.instance_id, merged.writer, merged.reader)))),
        "n_untrunc_only_dropped": int(len(untrunc_keys - set(zip(merged.task, merged.instance_id, merged.writer, merged.reader)))),
        "agreement_pct": 100.0 * float((merged["label_orig"] == merged["label_untrunc"]).mean()) if n_paired else 0.0,
        "unparsed_fallback": {
            "count": n_fallback,
            "total": n_paired,
            "rate_pct": (100.0 * n_fallback / n_paired) if n_paired else 0.0,
        },
        "other_breakdown": {
            "total_other_count": n_total_other_untrunc,
            "total_other_pct": (100.0 * n_total_other_untrunc / n_paired) if n_paired else 0.0,
            "genuine_other_count": n_genuine_other,
            "genuine_other_pct": (100.0 * n_genuine_other / n_paired) if n_paired else 0.0,
            "unparsed_fallback_count": n_fallback,
            "unparsed_fallback_pct": (100.0 * n_fallback / n_paired) if n_paired else 0.0,
        },
        "c23_16384_retry_count": n_retry_16k,
        "transcript_clipped_count": n_clipped,
        "replay_fallback_row_count": n_replay_fallback_rows,
        "overall": _compare_matched_slice(merged),
        "by_group": by_group,
        "by_writer": by_writer,
        "by_reader": by_reader,
        "transition_matrix_orig_to_untrunc": transitions,
        "original_other_redistribution": other_redistribution,
    }
    score_out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def build_e8_msq_sens_spec(
    *,
    priority: int = DEFAULT_E8_SENS_PRIORITY,
    workers: int = 8,
    hold_prompt_fixed: bool = False,
) -> dict[str, Any]:
    name = "e8_msq_taxonomy_sens_obs_only" if hold_prompt_fixed else "e8_msq_taxonomy_sens"
    cmd = [
        "$PYTHON", "-u", "scripts/run_e8_msq_sensitivity.py",
        "--stage", "label", "--workers", str(workers),
    ]
    if hold_prompt_fixed:
        cmd.append("--hold-prompt-fixed")
    spec = {
        "name": name,
        "model": "J",
        "task": "musique",
        "priority": priority,
        "dtype": "bfloat16",
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "memory_utilization": 0.85,
        "min_gpu_mem_mb": 40000,
        "reuse_group": "e8_msq_sens_judge",
        "cmd": cmd,
        "env": {"IDIOLECTS_CACHE": f"{{PROJECT}}/cache/E8/{name}.sqlite"},
    }
    assert_unique_caches([spec])
    return spec


def enqueue_e8_msq_sens(
    *,
    priority: int = DEFAULT_E8_SENS_PRIORITY,
    workers: int = 8,
    write: bool = False,
    queue_dir: Path = QUEUE_DIR,
    results_dir: Path | None = None,
    check_gates: bool = True,
    hold_prompt_fixed: bool = False,
) -> dict[str, Any]:
    spec = build_e8_msq_sens_spec(
        priority=priority, workers=workers, hold_prompt_fixed=hold_prompt_fixed
    )
    assert_unique_caches([spec])
    if not write:
        return {"mode": "dry-run", "spec": spec, "queue_path": str(queue_dir / f"{spec['name']}.json")}
    if check_gates:
        verify_release_gates()
        verify_e4_complete(check_ops=False, results_dir=results_dir)
    write_specs([spec], queue_dir=queue_dir)
    return {"mode": "write", "spec": spec, "queue_path": str(queue_dir / f"{spec['name']}.json")}


def main() -> None:
    ap = argparse.ArgumentParser(description="E8 MuSiQue untruncated error-taxonomy sensitivity runner.")
    ap.add_argument("--stage", required=True, choices=["label", "score", "enqueue"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--priority", type=int, default=DEFAULT_E8_SENS_PRIORITY)
    add_dry_run_flags(ap)
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--with-gold-and-thought",
        action="store_true",
        help="Include full thoughts, submitted answer, and gold answer(s) (default).",
    )
    mode_grp.add_argument(
        "--hold-prompt-fixed",
        action="store_true",
        help="Hold prompt fields fixed to original E8 (Action | Observation only, untruncated).",
    )
    ap.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--instances-path", type=Path, default=None)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    hold_fixed = bool(args.hold_prompt_fixed)

    with default_server_runtime():
        if args.stage == "label":
            rep = run_msq_untruncated_label(
                workers=args.workers,
                results_root=args.results_root,
                instances_path=args.instances_path,
                hold_prompt_fixed=hold_fixed,
            )
            print(json.dumps(rep, indent=2))
        elif args.stage == "score":
            rep = score_msq_sensitivity(
                results_root=args.results_root,
                allow_partial=args.allow_partial,
                hold_prompt_fixed=hold_fixed,
            )
            print(json.dumps(rep, indent=2))
        elif args.stage == "enqueue":
            rep = enqueue_e8_msq_sens(
                priority=args.priority,
                workers=args.workers,
                write=bool(args.write and not args.dry_run),
                queue_dir=args.queue_dir,
                results_dir=args.results_root,
                hold_prompt_fixed=hold_fixed,
            )
            print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
