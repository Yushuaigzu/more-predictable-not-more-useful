"""Verify the local analysis bundle. No network, model weights or external records needed."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .analyze import TASKS, analyze, require
else:
    from analyze import TASKS, analyze, require


def compare(actual, expected, path="root", tol=1e-9):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"Keys differ at {path}")
        return sum(compare(actual[key], val, f"{path}.{key}", tol) for key, val in expected.items())
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Length differs at {path}")
        return sum(compare(x, y, f"{path}[{i}]", tol) for i, (x, y) in enumerate(zip(actual, expected)))
    if isinstance(expected, float):
        require(type(actual) in (float, int) and abs(actual-expected) <= tol, f"Number differs at {path}")
    else:
        require(type(actual) is type(expected) and actual == expected, f"Value differs at {path}")
    return 1


def mixed(data):
    with TemporaryDirectory() as tmp:
        infile, outfile = (Path(tmp)/k for k in ("scores.csv", "tests.csv"))
        with infile.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "item", "writer", "reader", "success"])
            for task in TASKS:
                for (i, w, r), value in np.ndenumerate(data[task + "_test"]):
                    writer.writerow([task, i+1, w+1, r+1, int(value)])
        subprocess.run([os.environ.get('IDIOLECTS_RSCRIPT','Rscript'), "--vanilla", Path(__file__).with_name("mixed.R"), infile, outfile],
                       cwd=tmp, env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"), check=True)
        with outfile.open() as f:
            return {row["task"]: {k: float(v) for k, v in row.items() if k != "task"}
                    for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="Verify historical odds ratios with R and lme4")
    opts = parser.parse_args()
    root = Path(__file__).resolve().parent
    for line in (root/"SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        require(Path(name).name == name, "Bad file name in manifest")
        require(hashlib.sha256((root/name).read_bytes()).hexdigest() == sha, "Checksum mismatch in " + name)
    with np.load(root/"outcomes.npz", allow_pickle=False) as archive:
        data = dict(archive)
    leaves = compare(analyze(data), json.loads((root/"expected.json").read_text()))
    print("Matched", leaves, "analysis values and labels. Absolute tolerance 1e-9.")
    replay = subprocess.run([sys.executable, root/"replay.py"], check=True, capture_output=True, text=True)
    compare(json.loads(replay.stdout), json.loads((root/"replay.json").read_text()))
    print("Matched synthetic graphs, reader prompts, ballots, direct answers and composed endpoints.")
    if opts.mixed:
        result = mixed(data)
        compare(result, json.loads((root/"mixed.json").read_text()), tol=1e-4)
        print("Matched three historical mixed models. Absolute tolerance 1e-4.")


if __name__ == "__main__":
    main()
