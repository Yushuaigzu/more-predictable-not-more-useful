"""Build official LongMemEval_Oracle (C16) instances preserving frozen dev/test IDs.

Reads the original full histories from `data/raw/longmemeval/longmemeval_s.json` for the exact
frozen 60 dev and 300 test instance IDs:
  - Primary non-`_abs` items: exact chronological union of `has_answer` + `answer_session_ids`
    evidence sessions (1-6 sessions, anonymized `[Session k | date]` headers).
  - Secondary `_abs` items: `abs_sessions` (default 2) deterministic seeded distractor sessions
    (excluding any tagged sessions, chronological, anonymized).

Freezes context-safe writer chunks across all 6 matrix tokenizers (M1-M6), verifies 0% Full-history
clipping (<= 32,640 prompt tokens) and 0 raw session-ID leaks across M1-M6, and records SHA-256
digests of the built split files in `results/operations/lme_oracle_audit.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiolects import config
from idiolects.memory import make_chunks, validate_chunks
from idiolects.schemas import io, load_instances
from idiolects.tasks.longmemeval import (
    LME_VARIANT,
    apply_oracle_haystack,
    load_matrix_tokenizers,
    raw_evidence_session_indices,
    render_session,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _full_prompt_tokens(mid: str, tok, prompt: str) -> int:
    m = config.models()[mid]
    try:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            **m.get("chat_kwargs", {}),
        )
        return len(list(ids))
    except Exception:
        return len(tok.encode(prompt, add_special_tokens=False)) + 64


def rebuild_lme_oracle(splits: tuple[str, ...] = ("dev", "test"), dry_run: bool = False) -> dict:
    cfg = config.task_cfg("longmemeval")
    models = config.model_group("matrix")
    print(f"[build_lme_oracle] Loading {len(models)} verified tokenizers (variant={LME_VARIANT})...", flush=True)
    tok_map = load_matrix_tokenizers()
    toks = [tok_map[m] for m in models]

    print("[build_lme_oracle] Loading raw LongMemEval dataset...", flush=True)
    raw_rows = json.load(open(config.data_path(cfg["path"])))
    raw_by_iid = {f"lme-{r['question_id']}": r for r in raw_rows}
    print(f"[build_lme_oracle] Loaded {len(raw_by_iid)} raw items.", flush=True)

    abs_sessions = int(cfg.get("abs_sessions", 2))
    haystack_seed = int(cfg.get("haystack_seed", config.load("tasks")["seed"]))
    sessions_per_chunk = int(cfg.get("sessions_per_chunk", 6))
    max_chunk_tokens = int(cfg.get("max_chunk_tokens", 16000))
    dec_ans = int(config.load("tasks")["decoding"]["max_tokens_answer"])
    full_limit = min(config.models()[m]["max_context"] - dec_ans for m in models)
    select_full_cap = full_limit - 640

    chunk_rule = dict(
        max_sessions=sessions_per_chunk,
        max_tokens=max_chunk_tokens,
        tokenizers={m: config.models()[m]["revision"] for m in models},
    )
    full_tmpl = config.prompt("reader_lme_full")

    audit = {
        "lme_variant": LME_VARIANT,
        "mode": "oracle",
        "abs_sessions": abs_sessions,
        "haystack_seed": haystack_seed,
        "sessions_per_chunk": sessions_per_chunk,
        "max_chunk_tokens": max_chunk_tokens,
        "full_limit": full_limit,
        "splits": {},
    }

    for split in splits:
        path = config.instances_path("longmemeval", split)
        rows = load_instances(path)
        if not rows:
            raise RuntimeError(f"Missing frozen {split} instances at {path}")
        orig_ids = [x.instance_id for x in rows]
        max_full_by_model = {m: 0 for m in models}
        clipped_by_model = {m: 0 for m in models}
        chunk_count_hist: dict[int, int] = {}
        session_count_qa_hist: dict[int, int] = {}
        session_count_abs_hist: dict[int, int] = {}
        adjusted_count = 0
        raw_leak_count = 0

        for idx, inst in enumerate(rows):
            raw = raw_by_iid.get(inst.instance_id)
            if raw is None:
                raise RuntimeError(f"Instance {inst.instance_id} not found in raw LongMemEval dataset")
            full_history = [
                {"session_id": sid, "date": d, "turns": [{"role": t["role"], "content": t["content"]} for t in s]}
                for sid, d, s in zip(raw["haystack_session_ids"], raw["haystack_dates"], raw["haystack_sessions"])
            ]
            ev_indices = raw_evidence_session_indices(raw)
            is_abs = bool(inst.meta.get("abstention") or inst.instance_id.endswith("_abs"))
            apply_oracle_haystack(
                inst,
                full_history,
                ev_indices,
                abstention=is_abs,
                abs_sessions=abs_sessions,
                seed=haystack_seed,
                tokenizers=toks,
                max_full_tokens=select_full_cap,
            )
            if inst.meta["bounded_haystack"]["context_adjusted"]:
                adjusted_count += 1
            n_sess = len(inst.history or [])
            if is_abs:
                session_count_abs_hist[n_sess] = session_count_abs_hist.get(n_sess, 0) + 1
            else:
                session_count_qa_hist[n_sess] = session_count_qa_hist.get(n_sess, 0) + 1

            chunks = make_chunks(inst.history, toks, max_sessions=sessions_per_chunk, max_tokens=max_chunk_tokens)
            validate_chunks(inst.history, chunks, toks, max_sessions=sessions_per_chunk, max_tokens=max_chunk_tokens)
            inst.meta["memory_chunks"] = chunks
            inst.meta["memory_chunking"] = chunk_rule
            chunk_count_hist[len(chunks)] = chunk_count_hist.get(len(chunks), 0) + 1

            # Verify 0% Full clipping and 0 raw session-ID leakage across ALL 6 reader tokenizers
            mat = "\n\n".join(render_session(s, index=i) for i, s in enumerate(inst.history, 1))
            if "[Session answer_" in mat or "[Session sharegpt_" in mat or "[Session ultrachat_" in mat:
                raw_leak_count += 1
                raise RuntimeError(f"Leaked raw session_id header in {inst.instance_id}")
            prompt = full_tmpl.format(
                prefix=mat,
                question_date=inst.meta["question_date"],
                question=inst.meta["question"],
            )
            for m in models:
                n_tok = _full_prompt_tokens(m, tok_map[m], prompt)
                if n_tok > max_full_by_model[m]:
                    max_full_by_model[m] = n_tok
                if n_tok > full_limit:
                    clipped_by_model[m] += 1
            if (idx + 1) % 20 == 0 or (idx + 1) == len(rows):
                print(f"[build_lme_oracle] {split}: {idx + 1}/{len(rows)} verified", flush=True)

        assert [x.instance_id for x in rows] == orig_ids, "Frozen instance IDs or order changed!"
        total_clipped = sum(clipped_by_model.values())
        if total_clipped > 0:
            raise RuntimeError(f"Full clipping detected on {split}: {clipped_by_model}")

        sha256 = None
        if not dry_run:
            io.write_all(path, rows)
            sha256 = _sha256_file(path)

        audit["splits"][split] = {
            "n_instances": len(rows),
            "n_primary_qa": sum(1 for x in rows if not x.meta.get("abstention")),
            "n_abstention": sum(1 for x in rows if x.meta.get("abstention")),
            "session_counts_qa": {str(k): v for k, v in sorted(session_count_qa_hist.items())},
            "session_counts_abs": {str(k): v for k, v in sorted(session_count_abs_hist.items())},
            "context_adjusted_instances": adjusted_count,
            "raw_session_id_leaks": raw_leak_count,
            "chunk_counts": {str(k): v for k, v in sorted(chunk_count_hist.items())},
            "max_full_tokens_by_model": max_full_by_model,
            "clipped_by_model": clipped_by_model,
            "zero_full_clipping_verified": total_clipped == 0,
            "sha256": sha256,
        }

    if not dry_run:
        ops_dir = config.RESULTS / "operations"
        ops_dir.mkdir(parents=True, exist_ok=True)
        (ops_dir / "memory_chunking.json").write_text(json.dumps(chunk_rule, indent=2) + "\n")
        (ops_dir / "lme_oracle_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild frozen LME dev/test splits as official LongMemEval_Oracle (C16).")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"], choices=["dev", "test"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    audit = rebuild_lme_oracle(tuple(a.splits), dry_run=a.dry_run)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
