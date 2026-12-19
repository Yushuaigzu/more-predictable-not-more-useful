"""Update checklist status and import generated result cells without rebuilding the workbook."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from idiolects.tables import SPECS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", help="E0:1 (experiment:checklist step)")
    ap.add_argument("--status", choices=["Not started", "In progress", "Done", "Blocked"])
    ap.add_argument("--note", default="")
    ap.add_argument("--import-cells", action="store_true")
    ap.add_argument("--deviation", help="JSON file with date, experiment, change, reason, tables, approval")
    args = ap.parse_args()
    path = ROOT.parent / "Experiment_Tracker.xlsx"
    lock_path = ROOT / "results/operations/tracker_write.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        update(path, args)


def update(path, args):
    before = path.stat().st_mtime_ns
    wb = openpyxl.load_workbook(path)
    if args.step:
        exp, number = args.step.split(":")
        ws = wb[exp]
        row = next(r for r in range(14, ws.max_row + 1) if ws.cell(r, 1).value == int(number))
        ws.cell(row, 3, args.status)
        ws.cell(row, 6, args.note)
        if args.status == "Done":
            ws.cell(row, 4, datetime.now())
            ws.cell(row, 5, "Codex")
    if args.import_cells:
        for ws in wb:
            for row in ws.iter_rows():
                value = row[0].value
                if not isinstance(value, str) or value[:3] not in SPECS or not value.startswith(value[:3] + "."):
                    continue
                tid = value[:3]
                source = ROOT / "results" / "cells" / f"{tid}.csv"
                if not source.exists():
                    continue
                with source.open() as f:
                    cells = {(r["row"], r["col"]): r["value"] for r in csv.DictReader(f)}
                spec = SPECS[tid]
                start = row[0].row + 2
                for i, label in enumerate(spec.rows):
                    label = spec.row_key(label)
                    for j, col in enumerate(spec.cols):
                        if (label, col) in cells and j >= spec.n_label_cols and (label, col) not in spec.fixed:
                            ws.cell(start + i, j + 1, cells[label, col])
    if args.deviation:
        data = json.loads(Path(args.deviation).read_text())
        ws = wb["Deviations"]
        row = 4
        while ws.cell(row, 3).value:
            if ws.cell(row, 3).value == data["change"]:
                break
            row += 1
        for col, key in enumerate(["date", "experiment", "change", "reason", "tables", "approval"], 1):
            ws.cell(row, col, data.get(key, ""))
    backups = ROOT / "results" / "operations" / "tracker_backups"
    backups.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backups / (datetime.now().strftime("%Y%m%dT%H%M%S%f") + ".xlsx"))
    tmp = path.with_name(path.stem + ".tmp.xlsx")
    wb.save(tmp)
    if path.stat().st_mtime_ns != before:
        raise RuntimeError(f"Workbook was edited concurrently; prepared update retained at {tmp}")
    os.replace(tmp, path)
    print("Updated", path)


if __name__ == "__main__":
    main()
