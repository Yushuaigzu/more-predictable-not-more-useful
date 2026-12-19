"""E13 - build annotation sheets.

Design: 120 test instances (60 T1, 60 T2) x 6 writers = 720 summaries, 12 annotators.
Instances are split into two halves (A, B; 30 T1 + 30 T2 each). Annotators 0-5 read half A,
annotators 6-11 half B. Annotator a (within its half) gets instance i with writer (i + a) mod 6:
each (instance, writer) once, 10 summaries per writer per annotator, no instance seen twice by
anyone. Overlap for agreement: each annotator also gets 12 items from the OTHER half
(144 = 20% of 720), so overlap items never repeat an instance for that annotator.

Output: results/E13/sheets/annotator_<k>.csv (one row per probe question) + key file.
Collect answers with any form tool that also logs seconds per summary; put the filled CSVs in
results/E13/filled/ with the same columns (`answer`, `clarity_1to5`, `seconds`).
"""
from __future__ import annotations

import random

import pandas as pd

from .. import config
from ..schemas import io, load_instances

M = config.model_group("matrix")
SC = "default|-|S|words|t0.0"


def main():
    rng = random.Random(13)
    sm = {(d["task"], d["instance_id"], d["writer"]): d["text"] for d in io.read(config.Paths("E4").summaries)
          if d["budget"] == "medium" and d["condition"] == SC}
    pools = {}
    for t in ["alfworld", "musique"]:
        xs = load_instances(config.instances_path(t, "test"))
        rng.shuffle(xs)
        pools[t] = xs[:60]
    halves = [pools["alfworld"][:30] + pools["musique"][:30], pools["alfworld"][30:] + pools["musique"][30:]]
    out = config.RESULTS / "E13" / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    key_rows = []
    for half_i, half in enumerate(halves):
        for a in range(6):
            ann = half_i * 6 + a
            items = [(inst, M[(i + a) % 6], False) for i, inst in enumerate(half)]
            other = halves[1 - half_i]
            for j in range(12):
                inst = other[(a * 12 + j) % len(other)]
                items.append((inst, M[(a * 12 + j + 3) % 6], True))
            rng.shuffle(items)
            rows = []
            for n, (inst, w, overlap) in enumerate(items):
                item_id = f"a{ann:02d}-{n:03d}"
                key_rows.append({"item_id": item_id, "annotator": ann, "task": inst.task, "instance_id": inst.instance_id,
                                 "writer": w, "overlap": overlap})
                for p in inst.probes:
                    rows.append({"item_id": item_id, "task_statement": inst.task_statement[-1500:],
                                 "notes": sm[(inst.task, inst.instance_id, w)], "qid": p.qid, "question": p.question,
                                 "kind": p.kind, "answer": "", "clarity_1to5": "", "seconds": ""})
            pd.DataFrame(rows).to_csv(out / f"annotator_{ann:02d}.csv", index=False)
    pd.DataFrame(key_rows).to_csv(config.RESULTS / "E13" / "key.csv", index=False)
    print(f"Wrote 12 annotator sheets to {out} (writer identity is only in key.csv; never show it to annotators).")


if __name__ == "__main__":
    main()
