"""Zero-write copy-seed helper for E17 (Authorship Framing 2x2, n=150, T28).

Because `Condition.summary_condition` omits `framing`, both E17 conditions (`frame_self` and
`frame_other`) share the exact Medium summary condition `"default|-|S|words|t0.0"` already written
and verified in `results/E4/summaries.jsonl`.

This helper:
1. Locks `protocol.guard("E17", cfg, task, insts, None)` under `default_server_runtime()` for all
   3 tasks (`test[:150]`, matching `experiments.yaml:E17.n_per_task = 150` so `protocol.validate_complete("E17")`
   works natively),
2. Copy-seeds all 2,700 verified Medium summaries (3 tasks x 150 items x 6 matrix writers) from
   `results/E4/summaries.jsonl` into `results/E17/summaries.jsonl` re-stamped `exp="E17"`,
   idempotently under `results/E17/seed.lock`,
3. Writes `results/E17/seed_manifest.json` — eliminating 100% of E17 write GPU-hours.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from idiolects import config, protocol, run
from idiolects.schemas import SUMMARY_KEY, io
from scripts.tier2_common import default_server_runtime


def seed_e17_from_e4() -> dict:
    """Copy all 2,700 verified Medium summaries (test[:150] x 6 writers x 3 tasks) from E4 into E17."""
    e4_paths = config.Paths("E4")
    e17_paths = config.Paths("E17")
    e17_paths.dir.mkdir(parents=True, exist_ok=True)
    if not e4_paths.summaries.is_file():
        raise RuntimeError(f"Missing E4 summaries at {e4_paths.summaries}; complete E4 before seeding E17")

    with default_server_runtime():
        cfg = run.exp_cfg("E17")
        n_per_task = int(cfg["n_per_task"])
        matrix = set(cfg["writers"])
        keep_ids: dict[str, set[str]] = {}
        for t in cfg["tasks"]:
            insts = run.instances(t, cfg["split"], "S", n_per_task)
            if len(insts) != n_per_task:
                raise RuntimeError(f"Expected {n_per_task} {cfg['split']} instances for {t}, got {len(insts)}")
            keep_ids[t] = {x.instance_id for x in insts}
            # limit=None matches experiments.yaml n_per_task=150 so validate_complete("E17") passes natively
            protocol.guard("E17", cfg, t, insts, None)

        expected_summs: dict[tuple, dict] = {}
        for row in io.read(e4_paths.summaries):
            t = row.get("task")
            if (
                t in keep_ids
                and row.get("instance_id") in keep_ids[t]
                and row.get("writer") in matrix
                and row.get("budget") == "medium"
                and row.get("condition") == "default|-|S|words|t0.0"
                and row.get("sample", 0) == 0
                and protocol.matches_versions(row)
            ):
                k = tuple(row[f] for f in SUMMARY_KEY)
                if k in expected_summs:
                    raise RuntimeError(f"Duplicate E4 summary key for E17 seed: {k}")
                expected_summs[k] = dict(row, exp="E17")

    need_summs = len(cfg["tasks"]) * n_per_task * len(matrix)
    if len(expected_summs) != need_summs:
        raise RuntimeError(
            f"Incomplete E4 Medium summaries for E17 seed: got {len(expected_summs)}, expected {need_summs}"
        )

    with (e17_paths.dir / "seed.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing: dict[tuple, dict] = {}
        for r in io.read(e17_paths.summaries):
            if not protocol.matches_versions(r):
                raise RuntimeError("results/E17/summaries.jsonl contains stale/unversioned records")
            k = tuple(r[f] for f in SUMMARY_KEY)
            if k in existing:
                raise RuntimeError(f"Duplicate existing E17 summary key: {k}")
            existing[k] = r

        added = 0
        for k, row in expected_summs.items():
            if k in existing:
                if existing[k] != row:
                    raise RuntimeError(f"Conflicting E17 seeded summary record for {k}")
                continue
            io.append(e17_paths.summaries, row)
            added += 1

    report = {
        "exp": "E17",
        "n_per_task": n_per_task,
        "writers": sorted(matrix),
        "summaries_seeded": len(expected_summs),
        "summaries_added": added,
        "already_present": len(expected_summs) - added,
    }
    (e17_paths.dir / "seed_manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-write E17 copy-seed from verified E4 Medium summaries.")
    ap.parse_args()
    print(json.dumps(seed_e17_from_e4(), indent=2))


if __name__ == "__main__":
    main()
