"""Dev A/B test (C8 / S1): folding system prompt into first user turn on ALFWorld for Mistral readers.

Compares `separate_system` (fold_system=False, current agent.py default) vs `folded_system`
(fold_system=True, system instructions prepended once to the first user message) on all 60 frozen
ALFWorld dev instances across two conditions:
  1. `full` (C1 multiline Full prefix)
  2. `summary_M1_medium` (existing E2 Medium summaries written by M1)

Outputs are isolated under `results/E2/calibration/ab_mistral_system_role/` and never touch E2 tables.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idiolects import config, protocol, reader, tasks  # noqa: E402
from idiolects.conditions import Condition  # noqa: E402
from idiolects.llm import LLM, pmap  # noqa: E402
from idiolects.schemas import io, load_instances  # noqa: E402

EXP = "ab_mistral_system_role"
ARMS = ("separate_system", "folded_system")


def default_area() -> Path:
    return config.RESULTS / "E2/calibration" / EXP


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{id(obj)}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_writer_summaries(writer: str = "M1", budget: str = "medium",
                           summaries_path: Path | None = None) -> dict[str, str]:
    path = summaries_path or (config.RESULTS / "E2/summaries.jsonl")
    cond = Condition().summary_condition
    out: dict[str, str] = {}
    for row in io.read(path):
        if (row.get("task") == "alfworld" and row.get("writer") == writer
                and row.get("budget") == budget and row.get("condition") == cond
                and row.get("sample", 0) == 0):
            out[row["instance_id"]] = row["text"]
    return out


def _max_consec_action(transcript: list[dict]) -> int:
    best = cur = 0
    prev = None
    for step in transcript:
        act = step.get("action")
        cur = cur + 1 if act == prev else 1
        prev = act
        if cur > best:
            best = cur
    return best


def _repeats_final_five(row: dict) -> bool:
    tr = row.get("transcript") or []
    tail = [(s.get("action"), s.get("observation")) for s in tr[-5:]]
    return len(tail) == 5 and len(set(tail)) == 1


def summarize_condition(rows: list[dict], mid: str, cond_label: str, expected_ids: set[str],
                        summaries_sha256: str | None = None) -> dict | None:
    by_arm: dict[str, dict[str, dict]] = {}
    for arm in ARMS:
        matched = [
            r for r in rows
            if r.get("reader") == mid
            and (r.get("meta") or {}).get("ab_condition") == cond_label
            and (r.get("meta") or {}).get("ab_arm") == arm
            and (summaries_sha256 is None or (r.get("meta") or {}).get("ab_summaries_sha256") == summaries_sha256)
        ]
        dedup = {r["instance_id"]: r for r in matched}
        if len(matched) != len(dedup) or dedup.keys() != expected_ids:
            return None
        by_arm[arm] = dedup

    paired = Counter(
        f"{int(by_arm['separate_system'][iid]['success'])}_to_{int(by_arm['folded_system'][iid]['success'])}"
        for iid in expected_ids
    )
    arms_out = {}
    for arm in ARMS:
        recs = list(by_arm[arm].values())
        wins = sum(int(r["success"]) for r in recs)
        turns = sum(len(r.get("transcript") or []) for r in recs)
        nh = sum(
            1 for r in recs for t in (r.get("transcript") or [])
            if "nothing happens" in (t.get("observation") or "").lower()
        )
        pf = sum(int((r.get("meta") or {}).get("parse_failures", 0)) for r in recs)
        rep5 = sum(1 for r in recs if not r["success"] and _repeats_final_five(r))
        avg_consec = sum(_max_consec_action(r.get("transcript") or []) for r in recs) / len(recs)
        arms_out[arm] = dict(
            successes=wins,
            n=len(recs),
            rate=wins / len(recs),
            total_turns=turns,
            nothing_happens_turns=nh,
            nothing_happens_rate=nh / max(1, turns),
            parse_failures=pf,
            failed_with_repeated_final_action=rep5,
            mean_max_consec_same_action=round(avg_consec, 2),
        )
    delta_pp = 100.0 * (arms_out["folded_system"]["rate"] - arms_out["separate_system"]["rate"])
    return dict(
        reader=mid,
        condition=cond_label,
        n=len(expected_ids),
        delta_pp=round(delta_pp, 2),
        paired=dict(sorted(paired.items())),
        **arms_out,
    )


def run_ab(model: str, workers: int = 8, writer: str = "M1", budget: str = "medium",
           area: Path | None = None, summaries_path: Path | None = None) -> dict:
    area = area or default_area()
    area.mkdir(parents=True, exist_ok=True)
    (area / "by_model").mkdir(exist_ok=True)
    runs_path = area / "runs.jsonl"
    dev = load_instances(config.instances_path("alfworld", "dev"))
    if len(dev) != config.task_cfg("alfworld")["n_dev"]:
        raise RuntimeError(f"Expected {config.task_cfg('alfworld')['n_dev']} ALFWorld dev instances, got {len(dev)}")
    expected_ids = {x.instance_id for x in dev}
    summaries = _load_writer_summaries(writer=writer, budget=budget, summaries_path=summaries_path)
    missing_s = expected_ids - summaries.keys()
    if missing_s:
        raise RuntimeError(f"Missing {len(missing_s)} ALFWorld {writer}/{budget} summaries in E2/summaries.jsonl")
    pinned_summaries = {iid: summaries[iid] for iid in sorted(expected_ids)}
    summaries_sha256 = protocol.digest(pinned_summaries)

    summary_label = f"summary_{writer}_{budget}"
    cond_specs = [
        ("full", Condition.make("full", {"bound": "full"}), None, None),
        (summary_label, Condition.make("default", {}), writer, budget),
    ]
    versions = protocol.component_versions()
    task = tasks.get("alfworld")
    llm = LLM()

    with (area / "by_model" / f"{model}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = [
            r for r in io.read(runs_path)
            if r.get("reader") == model
            and protocol.matches_versions(r, versions)
            and (r.get("meta") or {}).get("ab_summaries_sha256") == summaries_sha256
        ]
        done = {
            (r["reader"], (r.get("meta") or {}).get("ab_condition"), (r.get("meta") or {}).get("ab_arm"), r["instance_id"])
            for r in existing
        }
        jobs = []
        for cond_label, cond, w_id, b_id in cond_specs:
            for arm in ARMS:
                fold = arm == "folded_system"
                for inst in dev:
                    key = (model, cond_label, arm, inst.instance_id)
                    if key not in done:
                        text = None if cond.bound else pinned_summaries[inst.instance_id]
                        jobs.append((cond_label, cond, w_id, b_id, arm, fold, inst, text))
        print(f"[{EXP}] {model}: {len(jobs)} runs to execute ({len(done)} already done)", flush=True)

        def do(j):
            cond_label, cond, w_id, b_id, arm, fold, inst, text = j
            r = reader.read(llm, task, inst, model, text, cond, exp=EXP, writer=w_id, budget=b_id, fold_system=fold)
            r.meta["ab_condition"] = cond_label
            r.meta["ab_arm"] = arm
            r.meta["ab_summaries_sha256"] = summaries_sha256
            rec = asdict(r)
            rec["component_versions"] = dict(versions)
            rec["meta"]["component_versions"] = dict(versions)
            io.append(runs_path, rec)

        errs = [e for e in pmap(do, jobs, workers, f"{EXP} {model}") if isinstance(e, Exception)]
        if errs:
            raise RuntimeError(f"{len(errs)} A/B runs failed for {model}: {errs[0]!r}") from errs[0]

        all_rows = [
            r for r in io.read(runs_path)
            if protocol.matches_versions(r, versions)
            and (r.get("meta") or {}).get("ab_summaries_sha256") == summaries_sha256
        ]
        model_report = {}
        for cond_label, *_ in cond_specs:
            res = summarize_condition(all_rows, model, cond_label, expected_ids, summaries_sha256=summaries_sha256)
            if res is None:
                raise RuntimeError(f"Incomplete A/B output for {model}/{cond_label}")
            model_report[cond_label] = res
        payload = dict(
            done=True,
            checked_at=time.time(),
            model=model,
            task="alfworld",
            split="dev",
            n=len(expected_ids),
            component_versions=versions,
            summaries_sha256=summaries_sha256,
            conditions=model_report,
        )
        _write_json(area / "by_model" / f"{model}.json", payload)

        with (area / "summary.lock").open("a") as slock:
            fcntl.flock(slock, fcntl.LOCK_EX)
            combined = {}
            for p in sorted((area / "by_model").glob("*.json")):
                data = json.loads(p.read_text(encoding="utf-8"))
                if (data.get("done")
                        and data.get("component_versions") == versions
                        and data.get("summaries_sha256") == summaries_sha256):
                    combined[data["model"]] = data["conditions"]
            _write_json(area / "summary.json", dict(
                checked_at=time.time(),
                component_versions=versions,
                summaries_sha256=summaries_sha256,
                models=combined,
            ))
        print(json.dumps(payload, indent=2), flush=True)
        return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["M1", "M2", "M3", "M4", "M5", "M6"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--writer", default="M1")
    ap.add_argument("--budget", default="medium")
    args = ap.parse_args()
    run_ab(args.model, workers=args.workers, writer=args.writer, budget=args.budget)


if __name__ == "__main__":
    main()
