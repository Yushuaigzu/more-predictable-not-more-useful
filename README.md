# More Predictable, Not More Useful: Do Language Models Benefit from Their Own Notes?

Code and data accompanying the paper *More Predictable, Not More Useful: Do Language
Models Benefit from Their Own Notes?* (anonymous submission; author and license
information will be completed by the authors).

The paper asks whether language models benefit from notes they wrote themselves. Six
open-weight models write and read one another's notes in a fully crossed design. Own
notes are more predictable, increasingly so when the reader sees the source history,
but no pre-specified test detects a self-advantage in use. A swap decomposition shows
that a positive self-effect on freely written graph notes mostly reflects a shared
better writer, not identity matching. Reordering the same facts at the same token count
raises accuracy by 33 points.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/idiolects/` | Experiment code: the `idiolects` package (writers, readers, tasks, prompts, configs, analysis scripts, tests), the graph-note scoring modules (`graph_notes/`, analysis A1), the handoff rescorer (`handoff_scores/`, A2), the second judge (`second_judge/`, A3), the model roster and launcher, and the run scripts. |
| `code/analysis/` | Analysis code and derived results for the graph-score, handoff-score and second-judge analyses (A1–A3): `sources.py`, `analyze.py`, `verify.py`, `reproduce.sh`, the derived tables (`*.csv`, `*.json`, `*.npz`), the workbook `A1-A3.xlsx`, and their description in `README.md` and `RESULTS.md`. |
| `code/recompute/`, `code/audit/`, `code/final_prep_2026-12-14/`, `code/retest/`, `code/tests/`, `code/vendor/` | Internal verification framework and audit tools kept for provenance. |
| `code/docs/`, `code/environments/` | Research protocols and environment records. |
| `data/results/` | Frozen results (JSON/CSV) needed for every number, table and plot in the paper, including the graph-experiment inputs and outputs in `dialects_v2/`, `E3`, `E4`, `E12` and `paper/`. |
| `data/tokenizers/` | Offline tokenizer snapshots of the six models (M1–M6). |
| `data/inputs/` | Test inputs used by the scoring analyses (ALFWorld, MuSiQue, LongMemEval). |
| `data/scores/` | Raw likelihood scores and judge labels of the A1–A3 analyses (`A1_scores_M*.jsonl.gz`, `A2_scores_M*.jsonl.gz`, `A3_labels.jsonl.gz`, `A3_gate.json`, `run_info.json`) with `SHA256SUMS`. |
| `data/baseline/`, `data/acceptance/` | Verification baseline and acceptance-run records. |
| `results/experiment_record.md` | The verified record of results. |
| `results/human_check/summary.json` | Summary of the blind human check (A4). |
| `docs/PLAN_v1_frozen.md` | The frozen plan for the A1–A4 analyses (SHA-256 `3c422811…`). |
| `docs/FINAL.md` | Delivery verification report. |

## Quick verification

```bash
# 1. Check every file against MANIFEST.sha256 (standard library only)
python3 verify_manifest.py

# 2. Cross-check the A1-A3 analyses (needs numpy, scipy)
python3 code/analysis/verify.py

# or both, with a Python that has numpy and scipy:
PYTHON=/path/to/python bash reproduce.sh
```

Requirements: Python 3.10 or newer. Step 1 needs only the standard library. Step 2
needs `numpy` and `scipy` (tested with Python 3.12.3, numpy 2.3.5, scipy 1.18.1).

### Full recomputation of the A1–A3 results

`code/analysis/reproduce.sh` rebuilds the derived arrays and summary tables of A1–A3
from the raw scores in `data/scores/`. It needs `numpy`, `scipy`, `openpyxl` (workbook)
and `PyYAML` (config), plus R with `lme4` (tested with R 4.5.3, lme4 2.0.6; set
`IDIOLECTS_RSCRIPT` to the `Rscript` binary or put `Rscript` on `PATH`). The script
uses `${PYTHON:-python3}`. It rewrites files in `code/analysis/`, so run it in a copy
of the repository if you want to keep the shipped files untouched:

```bash
cp -a . /tmp/acl02_release && cd /tmp/acl02_release
PYTHON=/path/to/python IDIOLECTS_RSCRIPT=/path/to/Rscript bash code/analysis/reproduce.sh
```

With the single-thread BLAS settings set by the script (`OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), the derived CSV and JSON files are
reproduced byte-for-byte; the Excel workbook differs only in its embedded timestamps.

The A1–A3 scoring code in `code/idiolects/` (`graph_notes/`, `handoff_scores/`,
`second_judge/` and the `scoring_*.py` modules) is included for provenance. Re-running
the scoring requires the model weights and a GPU serving environment (vLLM), which are
not part of this release.

## Data notes

- Large JSONL files are stored gzip-compressed to stay below GitHub's file-size
  limit: `data/results/E4/runs.jsonl.gz`, `data/results/dialects_v2/test-d/read_M*.json.gz`,
  and `data/scores/*.jsonl.gz`. The analysis scripts (`code/analysis/sources.py`)
  read the `.gz` files transparently; `data/scores/SHA256SUMS` lists the SHA-256 of
  the uncompressed content.
- In `data/inputs/alfworld/test.jsonl`, one absolute game path per item was replaced
  by a relative path to remove a local user path; the corresponding SHA-256 in
  `code/analysis/sources.py` was updated. `docs/PLAN_v1_frozen.md` is kept
  byte-identical to the frozen plan and still lists the pre-sanitization hash of that
  input and a legacy path prefix.
- The `host` field in `data/results/dialects_v2/test-d/write_M*.json`,
  `write_M*.progress.json` and the gzip-compressed `read_M*.json.gz` was replaced by
  `localhost`, and the matching `write_M*.done.json` SHA-256 values were updated. Local
  paths, usernames and deployment endpoints in a few scripts and documents were
  replaced by placeholders (`/path/to/project`, `/home/user`, `localhost`).
- No model weights or raw benchmark datasets are included; the datasets (ALFWorld,
  MuSiQue, LongMemEval) keep their own licenses.
- The internal verification code (`code/recompute/`, `code/audit/`,
  `code/final_prep_2026-12-14/`) and some historical documents (`docs/FINAL.md`,
  `results/experiment_record.md`, `code/README.md`) refer to files of the full working
  tree that are not part of this release. They are kept for provenance and are not
  needed for the checks above.
- The analysis notes in `code/analysis/` (`README.md`, `RESULTS.md`) and the analysis
  workbook are in Chinese, as are some historical records; the top-level documentation
  is in English.

## License and citation

License: to be confirmed by the authors (see `LICENSE`).

If you use this code or data, please cite the paper:

> More Predictable, Not More Useful: Do Language Models Benefit from Their Own Notes?
> (Anonymous submission.)
