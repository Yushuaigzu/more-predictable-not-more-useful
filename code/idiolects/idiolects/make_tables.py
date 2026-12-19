"""Render T00-T29 from results/cells/*.csv into results/tables/<ID>.md and results/tables/ALL.md.

  python -m idiolects.make_tables                 # all tables, with fill status
  python -m idiolects.make_tables --tables T06-T09
  python -m idiolects.make_tables --template      # empty layouts only (for checking against the plan)
"""
from __future__ import annotations

import argparse

from . import config
from .tables import SPECS, render


def _expand(spec: str | None) -> list[str]:
    if not spec:
        return list(SPECS)
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += [t for t in SPECS if a <= t <= b]
        else:
            out.append(part)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables")
    ap.add_argument("--template", action="store_true")
    a = ap.parse_args()
    outdir = config.RESULTS / ("table_templates" if a.template else "tables")
    outdir.mkdir(parents=True, exist_ok=True)
    blocks, status = [], []
    for tid in _expand(a.tables):
        md, empty = render(tid, a.template)
        (outdir / f"{tid}.md").write_text(md + "\n")
        blocks.append(md)
        status.append((tid, empty))
    (outdir / "ALL.md").write_text("\n\n".join(blocks) + "\n")
    print(f"{'Table':<6} {'Empty cells':>11}")
    for tid, e in status:
        print(f"{tid:<6} {e:>11}{'   done' if e == 0 else ''}")
    left = sum(e for _, e in status)
    print(f"\n{left} empty cells left." + ("  All tables complete: the experiment phase is finished." if left == 0 else ""))


if __name__ == "__main__":
    main()
