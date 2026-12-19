"""T3 LME - Official LongMemEval_Oracle (cross-session memory). Plan Section 2 + C6 + C16.

No source agent: for primary non-abstention items, the history consists of the exact union of
`has_answer` + `answer_session_ids` evidence sessions (1-6 sessions, chronological order,
anonymized `[Session k | date]` headers, 0% Full clipping across M1-M6). For secondary `_abs`
items (no evidence sessions), 2 deterministic seeded distractor sessions are selected (matching
Oracle's ~1.9-session mean, chronological, anonymized).
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import random
import re
from collections import defaultdict

from .. import config
from ..schemas import Instance
from .base import Task

LME_VARIANT = "lme_oracle_v1"
BOUNDED_HAYSTACK_VERSION = "lme10_v3"
_SESSION_DATE_RE = re.compile(r"^(\d{4}/\d{2}/\d{2})(?:\s*\([^)]*\))?(?:\s+(\d{2}:\d{2}))?$")


def _session_sort_key(history: list[dict], idx: int) -> tuple[datetime, int]:
    raw = str(history[idx].get("date", "")).strip()
    m = _SESSION_DATE_RE.match(raw)
    if m:
        date_part, time_part = m.group(1), m.group(2) or "00:00"
        return (datetime.strptime(f"{date_part} {time_part}", "%Y/%m/%d %H:%M"), idx)
    return (datetime.max, idx)

TYPE_GROUP = {
    "single-session-user": "Information extraction",
    "single-session-assistant": "Information extraction",
    "multi-session": "Multi-session reasoning",
    "knowledge-update": "Knowledge update",
    "temporal-reasoning": "Temporal reasoning",
    "single-session-preference": "Single-session preference",
}


def group_of(row: dict) -> str:
    if str(row["question_id"]).endswith("_abs"):
        return "Abstention"
    return TYPE_GROUP[row["question_type"]]


def anonymize_sessions(sessions: list[dict]) -> list[dict]:
    """Replace raw dataset session_ids (which leak `answer_*` vs `sharegpt_*`) with 1-based
    chronological indices `"1".."N"`, preserving raw IDs under `raw_session_id` for audit only."""
    out = []
    for idx, sess in enumerate(sessions, 1):
        s = dict(sess)
        raw_sid = s.get("raw_session_id", s.get("session_id"))
        s["raw_session_id"] = raw_sid
        s["session_id"] = str(idx)
        out.append(s)
    return out


def render_session(sess: dict, index: int | None = None) -> str:
    """Render one session without ever exposing raw dataset session IDs (`answer_*`/`sharegpt_*`)."""
    sid = str(index) if index is not None else str(sess.get("session_id", ""))
    header = f"[Session {sid} | {sess['date']}]" if sid.isdigit() else f"[Session | {sess['date']}]"
    lines = [header]
    lines += [f"{t['role'].upper()}: {t['content']}" for t in sess["turns"]]
    return "\n".join(lines)


def evidence_session_indices(
    history: list[dict],
    key_facts: list[str],
    answer_session_ids: list[str] | set[str] | None = None,
) -> list[int]:
    """Identify chronological indices of sessions containing any gold key-fact turn OR listed in `answer_session_ids`."""
    kf_set = set(key_facts)
    ans_sids = set(answer_session_ids or ())
    if not kf_set and not ans_sids:
        return []
    out = []
    for si, sess in enumerate(history):
        sid = sess.get("raw_session_id", sess.get("session_id"))
        if sid in ans_sids or any(t["content"] in kf_set for t in sess["turns"]):
            out.append(si)
    return out


def raw_evidence_session_indices(raw_row: dict) -> list[int]:
    """Union turn-level `has_answer` sessions with dataset-level `answer_session_ids` (verifier #47)."""
    ans_sids = set(raw_row.get("answer_session_ids") or ())
    out = []
    for si, (sid, sess) in enumerate(zip(raw_row["haystack_session_ids"], raw_row["haystack_sessions"])):
        if sid in ans_sids or any(t.get("has_answer") for t in sess):
            out.append(si)
    return out


def load_matrix_tokenizers() -> dict[str, object]:
    """Load the 6 verified matrix tokenizers matching serving tokenization (NativeMistral for M3)."""
    from ..tokenization import NativeMistral, tokenizer as serving_tokenizer
    models = config.model_group("matrix")
    tok_map: dict[str, object] = {}
    for mid in models:
        local_dir = config.DATA / "tokenizers" / mid
        model = config.models()[mid]
        native = "--tokenizer-mode mistral" in model.get("vllm_args", "")
        if local_dir.is_dir():
            if native and (local_dir / "tekken.json").is_file():
                tok_map[mid] = NativeMistral(local_dir / "tekken.json")
            else:
                from transformers import AutoTokenizer
                tok_map[mid] = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
        else:
            tok_map[mid] = serving_tokenizer(mid)
    return tok_map


def _session_max_tokens(history: list[dict], tokenizers: list, indices: list[int] | None = None) -> dict[int, int]:
    idxs = list(range(len(history))) if indices is None else list(indices)
    if not tokenizers:
        return {i: 0 for i in idxs}
    rendered = [render_session(history[i]) for i in idxs]
    max_lens = {i: 0 for i in idxs}
    for tok in tokenizers:
        for i, text in zip(idxs, rendered):
            n = len(tok.encode(text, add_special_tokens=False))
            if n > max_lens[i]:
                max_lens[i] = n
    return max_lens


def select_bounded_sessions(
    history: list[dict],
    evidence_indices: list[int],
    instance_id: str,
    *,
    max_sessions: int = 10,
    seed: int = 13,
    tokenizers: list = (),
    max_full_tokens: int = 32000,
    max_chunk_tokens: int = 16000,
    sessions_per_chunk: int = 5,
) -> tuple[list[int], dict]:
    """Deterministically select `max_sessions` chronological sessions: all evidence sessions plus
    seeded random distractors from the item's own haystack.

    When `tokenizers` are provided, guarantees that the selected 10-session history fits within
    `max_full_tokens` (0% Full clipping) and prefers selections whose `sessions_per_chunk`-sized
    chunks each fit `max_chunk_tokens` (exact 2 chunks of 5 sessions).
    """
    n_orig = len(history)
    ev = sorted(set(evidence_indices))
    if len(ev) > max_sessions:
        raise ValueError(f"{instance_id}: {len(ev)} evidence sessions exceed max_sessions={max_sessions}")
    ev_set = set(ev)
    distractors = [i for i in range(n_orig) if i not in ev_set]
    seed_int = int(hashlib.sha256(f"{seed}:{instance_id}".encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed_int)
    rng.shuffle(distractors)
    need = min(len(distractors), max_sessions - len(ev))

    naive = sorted(ev + distractors[:need])
    if not tokenizers:
        meta = dict(
            version=BOUNDED_HAYSTACK_VERSION,
            max_sessions=max_sessions,
            seed=seed,
            original_n_sessions=n_orig,
            evidence_session_indices=ev,
            selected_session_indices=naive,
            context_adjusted=False,
        )
        return naive, meta

    toks_list = list(tokenizers)
    margin = 4  # conservative join/separator token margin per session

    def fits_full(idxs: list[int], lens_map: dict[int, int]) -> bool:
        return sum(lens_map[i] + margin for i in idxs) <= max_full_tokens

    def fits_chunks(idxs: list[int], lens_map: dict[int, int]) -> bool:
        for start in range(0, len(idxs), sessions_per_chunk):
            if sum(lens_map[i] + margin for i in idxs[start:start + sessions_per_chunk]) > max_chunk_tokens:
                return False
        return True

    # Fast path: encode only the 10 naive sessions first (~5x faster when naive already fits).
    lens = _session_max_tokens(history, toks_list, naive)
    if fits_full(naive, lens) and fits_chunks(naive, lens):
        chosen, adjusted = naive, False
    else:
        missing = [i for i in range(n_orig) if i not in lens]
        lens.update(_session_max_tokens(history, toks_list, missing))

        def greedy_pick(enforce_chunks: bool) -> list[int] | None:
            picked: list[int] = []
            for pos, cand in enumerate(distractors):
                if len(picked) == need:
                    break
                rem_need = need - len(picked) - 1
                rem_pool = sorted(distractors[pos + 1:], key=lambda i: (lens[i], i))
                if len(rem_pool) < rem_need:
                    continue
                trial = sorted(ev + picked + [cand] + rem_pool[:rem_need])
                if not fits_full(trial, lens):
                    continue
                if enforce_chunks and not fits_chunks(trial, lens):
                    continue
                picked.append(cand)
            if len(picked) != need:
                return None
            out = sorted(ev + picked)
            if not fits_full(out, lens):
                return None
            if enforce_chunks and not fits_chunks(out, lens):
                return None
            return out

        chosen = greedy_pick(enforce_chunks=True)
        if chosen is not None:
            adjusted = True
        else:
            chosen = naive if fits_full(naive, lens) else greedy_pick(enforce_chunks=False)
            if chosen is None:
                raise ValueError(f"{instance_id}: cannot fit {max_sessions} sessions within {max_full_tokens} tokens")
            adjusted = chosen != naive

    meta = dict(
        version=BOUNDED_HAYSTACK_VERSION,
        max_sessions=max_sessions,
        seed=seed,
        original_n_sessions=n_orig,
        evidence_session_indices=ev,
        selected_session_indices=chosen,
        context_adjusted=adjusted,
    )
    return chosen, meta


def select_oracle_sessions(
    history: list[dict],
    evidence_indices: list[int],
    instance_id: str,
    *,
    abstention: bool = False,
    abs_sessions: int = 2,
    seed: int = 13,
    tokenizers: list = (),
    max_full_tokens: int = 32000,
) -> tuple[list[int], dict]:
    """C16 LongMemEval_Oracle session selector.

    - Non-`_abs` items: exact chronological union of `has_answer` + `answer_session_ids` evidence sessions.
    - Secondary `_abs` items: `abs_sessions` (default 2) deterministic seeded distractor sessions
      (excluding any tagged sessions), matching Oracle's ~1.9-session mean in chronological order.
    """
    n_orig = len(history)
    ev = sorted(set(evidence_indices))
    ev_set = set(ev)
    adjusted = False

    if not abstention:
        if not ev:
            raise ValueError(f"{instance_id}: non-abstention item has 0 evidence sessions")
        chosen = sorted(ev, key=lambda i: _session_sort_key(history, i))
        if tokenizers:
            lens = _session_max_tokens(history, list(tokenizers), chosen)
            if sum(lens[i] + 4 for i in chosen) > max_full_tokens:
                raise ValueError(f"{instance_id}: oracle evidence sessions exceed {max_full_tokens} tokens")
    else:
        distractors = [i for i in range(n_orig) if i not in ev_set]
        seed_int = int(hashlib.sha256(f"{seed}:{instance_id}".encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed_int)
        rng.shuffle(distractors)
        need = min(len(distractors), abs_sessions)
        naive = sorted(distractors[:need], key=lambda i: _session_sort_key(history, i))
        if not tokenizers:
            chosen = naive
        else:
            toks_list = list(tokenizers)
            lens = _session_max_tokens(history, toks_list, naive)
            if sum(lens[i] + 4 for i in naive) <= max_full_tokens:
                chosen = naive
            else:
                missing = [i for i in distractors if i not in lens]
                lens.update(_session_max_tokens(history, toks_list, missing))
                picked: list[int] = []
                for pos, cand in enumerate(distractors):
                    if len(picked) == need:
                        break
                    rem_need = need - len(picked) - 1
                    rem_pool = sorted(distractors[pos + 1:], key=lambda i: (lens[i], i))
                    if len(rem_pool) < rem_need:
                        continue
                    trial = sorted(picked + [cand] + rem_pool[:rem_need])
                    if sum(lens[i] + 4 for i in trial) <= max_full_tokens:
                        picked.append(cand)
                if len(picked) != need:
                    raise ValueError(f"{instance_id}: cannot fit {abs_sessions} abstention distractors within {max_full_tokens} tokens")
                chosen = sorted(picked, key=lambda i: _session_sort_key(history, i))
                adjusted = chosen != naive

    meta = dict(
        version=LME_VARIANT,
        mode="oracle",
        seed=seed,
        abstention=bool(abstention),
        abs_sessions=abs_sessions if abstention else 0,
        original_n_sessions=n_orig,
        evidence_session_indices=ev,
        selected_session_indices=chosen,
        context_adjusted=adjusted,
    )
    return chosen, meta


def apply_oracle_haystack(
    inst: Instance,
    full_history: list[dict],
    evidence_indices: list[int] | None = None,
    *,
    abstention: bool | None = None,
    abs_sessions: int = 2,
    seed: int = 13,
    tokenizers: list = (),
    max_full_tokens: int = 32000,
) -> Instance:
    """Update `inst` in place to C16 LongMemEval_Oracle with anonymized session headers."""
    is_abs = bool(inst.meta.get("abstention")) if abstention is None else bool(abstention)
    ev = (
        evidence_session_indices(full_history, inst.key_facts, answer_session_ids=inst.meta.get("answer_session_ids"))
        if evidence_indices is None
        else list(evidence_indices)
    )
    chosen, bh_meta = select_oracle_sessions(
        full_history,
        ev,
        inst.instance_id,
        abstention=is_abs,
        abs_sessions=abs_sessions,
        seed=seed,
        tokenizers=tokenizers,
        max_full_tokens=max_full_tokens,
    )
    inst.history = anonymize_sessions([full_history[i] for i in chosen])
    inst.meta["bounded_haystack"] = bh_meta
    inst.meta.pop("memory_chunks", None)
    inst.meta.pop("memory_chunking", None)
    return inst


def apply_bounded_haystack(
    inst: Instance,
    full_history: list[dict],
    evidence_indices: list[int] | None = None,
    *,
    max_sessions: int = 10,
    seed: int = 13,
    tokenizers: list = (),
    max_full_tokens: int = 32000,
    max_chunk_tokens: int = 16000,
    sessions_per_chunk: int = 5,
) -> Instance:
    """Return a copy/updated Instance trimmed to Bounded-Haystack LongMemEval-10."""
    ev = (
        evidence_session_indices(full_history, inst.key_facts, answer_session_ids=inst.meta.get("answer_session_ids"))
        if evidence_indices is None
        else list(evidence_indices)
    )
    chosen, bh_meta = select_bounded_sessions(
        full_history,
        ev,
        inst.instance_id,
        max_sessions=max_sessions,
        seed=seed,
        tokenizers=tokenizers,
        max_full_tokens=max_full_tokens,
        max_chunk_tokens=max_chunk_tokens,
        sessions_per_chunk=sessions_per_chunk,
    )
    inst.history = anonymize_sessions([full_history[i] for i in chosen])
    inst.meta["bounded_haystack"] = bh_meta
    # Clear stale chunks so callers re-freeze chunks for the 10-session history.
    inst.meta.pop("memory_chunks", None)
    inst.meta.pop("memory_chunking", None)
    return inst


class LongMemEval(Task):
    name = "longmemeval"
    kind = "memory"

    def build(self, llm=None, source: str = "S") -> list[Instance]:
        rng = random.Random(config.load("tasks")["seed"])
        rows = json.load(open(config.data_path(self.cfg["path"])))
        by_group = defaultdict(list)
        for r in rows:
            by_group[group_of(r)].append(r)
        need = len(rows)  # splitting is stratified separately for dev and test in run.py
        # proportional stratified sample (largest remainder)
        quotas = {g: need * len(v) / len(rows) for g, v in by_group.items()}
        take = {g: int(q) for g, q in quotas.items()}
        for g in sorted(quotas, key=lambda g: quotas[g] - take[g], reverse=True)[: need - sum(take.values())]:
            take[g] += 1
        picked = []
        for g, v in sorted(by_group.items()):
            v = sorted(v, key=lambda r: r["question_id"])
            rng.shuffle(v)
            picked += v[: take[g]]
        rng.shuffle(picked)
        abs_sessions = int(self.cfg.get("abs_sessions", 2))
        haystack_seed = int(self.cfg.get("haystack_seed", config.load("tasks")["seed"]))
        sessions_per_chunk = int(self.cfg.get("sessions_per_chunk", 6))
        max_chunk_tokens = int(self.cfg.get("max_chunk_tokens", 16000))
        models = config.model_group("matrix")
        dec_ans = int(config.load("tasks")["decoding"]["max_tokens_answer"])
        full_limit = min(config.models()[m]["max_context"] - dec_ans for m in models)
        select_full_cap = full_limit - 640
        tok_map = load_matrix_tokenizers()
        toks = [tok_map[m] for m in models]
        chunk_rule = dict(
            max_sessions=sessions_per_chunk,
            max_tokens=max_chunk_tokens,
            tokenizers={m: config.models()[m]["revision"] for m in models},
        )
        from ..memory import make_chunks, validate_chunks
        insts = []
        for r in picked:
            full_history = [
                {"session_id": sid, "date": d, "turns": [{"role": t["role"], "content": t["content"]} for t in s]}
                for sid, d, s in zip(r["haystack_session_ids"], r["haystack_dates"], r["haystack_sessions"])
            ]
            ev_indices = raw_evidence_session_indices(r)
            facts = [t["content"] for s in r["haystack_sessions"] for t in s if t.get("has_answer")]
            iid = f"lme-{r['question_id']}"
            is_abs = str(r["question_id"]).endswith("_abs")
            chosen, bh_meta = select_oracle_sessions(
                full_history,
                ev_indices,
                iid,
                abstention=is_abs,
                abs_sessions=abs_sessions,
                seed=haystack_seed,
                tokenizers=toks,
                max_full_tokens=select_full_cap,
            )
            history = anonymize_sessions([full_history[i] for i in chosen])
            chunks = make_chunks(history, toks, max_sessions=sessions_per_chunk, max_tokens=max_chunk_tokens)
            validate_chunks(history, chunks, toks, max_sessions=sessions_per_chunk, max_tokens=max_chunk_tokens)
            insts.append(Instance(
                task=self.name, instance_id=iid, split="",
                task_statement="", prefix=[], history=history, key_facts=facts, probes=[],
                gold_answer=[str(r["answer"])],
                meta={"question": r["question"], "question_date": r["question_date"],
                      "question_type": r["question_type"], "group": group_of(r),
                      "abstention": is_abs,
                      "bounded_haystack": bh_meta,
                      "memory_chunks": chunks,
                      "memory_chunking": chunk_rule}))
        self.source_log = [(r["question_id"], True, len(insts[i].history or [])) for i, r in enumerate(picked)]
        return insts

    def chunks(self, inst: Instance) -> list[str]:
        from ..memory import render_chunk
        if "memory_chunks" not in inst.meta:
            raise RuntimeError("Run scripts/build_lme_oracle.py (or scripts/prepare_memory.py) to freeze context-safe chunks before writing")
        return [render_chunk(inst.history, pieces) for pieces in inst.meta["memory_chunks"]]

    def material(self, inst: Instance) -> str:
        return "\n\n".join(render_session(s, index=i) for i, s in enumerate(inst.history or [], 1))
