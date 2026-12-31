# More Predictable, Not More Useful: Language Models Do Not Read Their Own Notes Better

Anonymous replication materials for the six-model study. Start with [Find a result](docs/FIND_RESULTS.md) to look up a table, figure or numerical claim. The scripts reproduce the statistical analyses from saved answers, scores and aggregate records. They run offline on a CPU once dependencies are installed.

## Run the checks

Use Python 3.12 on Linux or WSL. We tested CPython 3.12.3, NumPy 2.3.5 and SciPy 1.18.1. Run from this directory. Keep the virtual environment and any outputs outside the release so the file list stays verifiable.

```bash
python3.12 -m venv ../replication-env
source ../replication-env/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py
```

The last line runs the quick check. It verifies the manifest, recomputes the main statistics, replays the synthetic studies, checks A1–A4, follows the source index and reproduces the four exploratory intervals. It also rebuilds all 88 LaTeX and plot inputs and compares them byte for byte. A successful run ends with `PASS quick`.

For the full check, also install Bash and R with the R package `lme4`. We tested R 4.5.3 and lme4 2.0.6. Put `Rscript` on the search path or set `IDIOLECTS_RSCRIPT` to its absolute path.

```bash
python -m pip install -r requirements-full.txt
python -B reproduce.py --full --output ../replication-results
```

Full mode refits the synthetic classifiers and historical mixed models. It rebuilds the A1–A3 arrays, tables and workbook in a temporary copy that starts without these outputs. It then runs the downstream checks against that copy. Allow about 1 GB of temporary disk space. A successful run ends with `PASS full`.

Both modes leave this directory unchanged. Omit `--output` to discard temporary results. If supplied, the path must be new and outside this tree. It receives `generated/` and `replication/`, including the interval estimates, cluster tests and parse counts. Run `python -B verify_manifest.py` for an integrity check using only the standard library. The Bash wrapper accepts the same options and honors `PYTHON`.

## What the checks establish

| Material | Reproduction and evidence |
| --- | --- |
| Main results | [Core documentation](replication/core/README.md) describes the fixed outcome matrices, prompts, synthetic answers, and 3,462 values and labels. The checker uses absolute tolerances of 1e−9 for Python estimates and 1e−4 for mixed models. |
| A1–A3 | [Analysis scripts](code/analysis/) use [archived scores](data/scores/), model configs, tokenizer snapshots and task inputs. Full mode checks 103,680 A1 scores, 105,480 A2 scores, 13,536 A3 labels and 207,360 graph endpoints. It compares 16 rebuilt CSV, JSON and NPZ files byte for byte, and compares values and formulas on seven workbook sheets. |
| A4 | [Human checks](replication/human.py) reconstruct weighted rates and contrasts from 18 anonymous strata. The interval endpoints use 53 histograms of bootstrap statistics, with no draw order or cross-statistic links. The release excludes individual responses, annotator metadata and private return files. Resampling the original human records requires restricted inputs. |
| Paper displays | [The generator](replication/build_assets.py) combines saved measurements, calculated summaries and the [experiment record](results/experiment_record.md). For 51 tables it formats results from that record. For 32 cells in 13 tables, rounding a previously formatted number would change the last digit. The generator reads those values directly from the stored JSON results. The [cell index](docs/index/cells.tsv) identifies each field and scale. |
| Record evidence | [The record checker](replication/check_records.py) follows 2,399 references on 314 lines and checks 2,275 measurements at the precision of their sources. [The index checker](replication/check_index.py) also recovers six recalls from a pooled confusion matrix and four Wald p values from saved fits. This verifies the summaries without refitting those classifiers or models. |
| Context | [Context checks](replication/check_context.py) reproduce approximately 479.388 GPU-hours from [aggregate timing data](results/timing.json), compare three NLL normalizations, and enumerate the six leave-one-out rankings. |

The numerical code uses a single BLAS thread. Different numerical libraries can change fitted values or final digits. The byte comparisons are intentionally strict. The workbook comparison ignores creation timestamps. The source index records the checked manuscript version. It does not compile or include the manuscript.

## Four exploratory intervals

[The interval code](replication/intervals.py) reads observations directly. [The saved output](results/replication/intervals.json) includes input digests and clipping sensitivity. For an independent run, use `python -B replication/intervals.py . ../intervals.json` with a fresh output file.

| Quantity | Estimate and 95% interval | JSON field |
| --- | --- | --- |
| 50-word observed minus predicted, points | −0.09 [−1.31, +1.00] | `graph.b50.residual_pp` |
| 50-word chance-adjusted logit | +0.12 [−0.04, +0.23] | `graph.b50.adjusted_logit` |
| Clear votes, points | +0.02 [−2.16, +2.37] | `graph.clear_votes.pp` |
| Selection minus expected shuffle under R, points | −0.02 [−1.07, +1.04] | `shuffle_R.diff_pp` |

Graph resampling uses seed 0, stratified by topic, with 400 draws per condition in order from controlled through 50, 30, 20, 10 and 5 words. The clear-vote analysis continues the same stream for 1,000 draws. The primary clipping bounds for this exploratory logit calculation are 0.005 and 0.995. The R-context shuffle uses seed 13 and 2,000 within-task cluster draws, recomputing writer frequencies and success rates each time. The script also reports sensitivity to clipping at 0.001 and 0.01.

## Scope and data handling

- [Experiment code](code/idiolects/) includes writers, readers, scorers, task prompts and configurations. Generating new outputs would require model weights, benchmark environments and GPU services. These are outside the statistical reproduction workflow.
- [Task inputs](data/inputs/), [saved outputs](data/results/), and [tokenizer snapshots](data/tokenizers/) include benchmark-derived material. Third-party terms continue to apply. Large files use gzip. The checksums under `data/scores/` refer to decompressed content.
- Local paths and hosts in the original public data were replaced by relative paths or placeholders. Three supplemental result summaries use the prefix `archive/` for historical paths. Two audit files are limited to the cited aggregates. The [frozen plan](docs/PLAN_v1_frozen.md) retains its original path conventions and the ALFWorld checksum from before path replacement to preserve its original hash.
- Historical reports and utilities, including `code/recompute/`, `code/audit/`, and `docs/FINAL.md`, may reference the authors’ larger working tree. Use the root commands above to reproduce this release. The top-level guide is in English. Some source records, the workbook and descriptive fields in the index are in Chinese.
- The [license notice](LICENSE) remains pending finalization by the authors. See [CITATION.cff](CITATION.cff) for the anonymous citation.
