# Machine Idiolects: experiment code

Project-level files: `../docs/experimental_plan.md` (the plan), `../Experiment_Tracker.xlsx` (progress tracker), `../HANDOVER.md`.

This code runs the experiment plan "Machine Idiolects — Experimental Plan (ACL 2027)". It has 18 experiments (E0–E17) that fill 30 tables (T00–T29). The plan is the source of truth for the design; this README covers how to run it.

## Server workspace

Log in to the project GPU server and source the environment before using the commands below.

```bash
cd ~/project
. operations/activate.sh
cd code/idiolects
```

The current Python client, R environment, data and model weights are installed under this project.
The source and pilot roles run in detached server sessions. See the current server workspace section in
`../HANDOVER.md` for their nodes, resume commands, live status and logs. Run code changes, tests, table
generation and tracker updates here. The workstation receives the resulting files through a pull-only timer.

## Run order (gates from the plan's Section 6)

| Step | Command | Fills |
| --- | --- | --- |
| E0 part 1 | `python -m idiolects.run --exp E0 --stage pre` | T00 rows 1–4 |
| E1 | `python -m idiolects.run --exp E1` | T01 |
| E2 | `python -m idiolects.run --exp E2` → `Rscript analysis/power.R` | T02, T03 → copy budgets + n into `configs/tasks.yaml` |
| E3 | `python -m idiolects.run --exp E3` | T04 |
| E0 part 2 | `python -m idiolects.run --exp E0 --stage post` (+ fill the exported sheets, rerun) | T00 rows 5–10 |
| Pre-registration | `git tag prereg-v1` | — |
| E4 | `python -m idiolects.run --exp E4` → `Rscript analysis/glmm.R E4` | T05–T09 |
| E5 | `python -m idiolects.run --exp E5` | T10, T11 |
| E6 | `python -m idiolects.run --exp E6` → `Rscript analysis/glmm.R E6` | T12 |
| E7 | `python -m idiolects.run --exp E7` → `Rscript analysis/glmm.R E7` | T13–T15 |
| E8 | `python -m idiolects.run --exp E8 --stage label` → people fill `results/E8/human_labels.csv` → `--stage score` | T16 |
| E10 | `python -m idiolects.run --exp E10` | (runs; T19 is scored after E9 and E11) |
| E14 | `python -m idiolects.run --exp E14 --stage write` then `--stage read` | (runs) |
| E9 | `python -m idiolects.run --exp E9 --stage content` → people fill `results/E9/human_facts.csv` → `--stage score` → `Rscript analysis/glmm.R E9` | T17, T18, T00 last row |
| E11 | `python -m idiolects.run --exp E11 --stage ngram`, `--stage modernbert` (GPU), `--stage style` → `Rscript analysis/glmm.R E11` | T20, T21 |
| E10 score | `python -m idiolects.run --exp E10 --stage score` | T19 |
| E14 score | `python -m idiolects.run --exp E14 --stage score` | T25 |
| E12 | `python -m idiolects.run --exp E12 --stage logprobs`, `--stage score` → `python analysis/mediation.py` → `Rscript analysis/glmm.R E12` | T22, T23 |
| E13 | `python -m idiolects.human.export` → annotation → `python -m idiolects.human.score` | T24 |
| E15 | `python -m idiolects.run --exp E15` (serve X2, X3) | T26 |
| E16 | `python -m idiolects.run --exp E16 --variant R2` … `R8`, then `--stage score` | T27 |
| E17 | `python -m idiolects.run --exp E17` → `Rscript analysis/glmm.R E17` | T28 |
| Status | `python -m idiolects.make_tables` | `results/tables/*.md` |

E16-R2 needs instances built from M2 trajectories: `python -m idiolects.run --exp E1 --source M2`.

## How it works

- **Stages.** Every matrix experiment runs `write` (summaries), `read` (reader runs), then `score` (table cells). Each stage resumes finished keys. Identical model calls reuse the cache; fresh E0 deployment smoke tests deliberately make new calls. Set `IDIOLECTS_CACHE` to keep the cache on a local Linux filesystem.
- **Shards.** Use `--task`, `--model`, and `--condition` to run one deployed writer or reader at a time. Use `--defer-judge` to save LongMemEval answers, then `--stage judge` after deploying J. Changed judge versions trigger re-scoring of saved answers. Scoring refuses incomplete matrices, pending labels, and smoke subsets. Changed prompts, budgets or input instances require a separately archived result directory.
- **Tables.** Every table cell is written by code to `results/cells/<ID>.csv`. `make_tables` renders them with the exact rows and columns of the plan (`idiolects/tables.py`) and reports how many cells are still empty. Never edit the cell files by hand.
- **Self-advantage.** Δ_self is the self coefficient of an additive cell model, fitted by least squares on the 6×6 matrix (`metrics.cell_fit`). The confirmatory test is the GLMM in `analysis/glmm.R`.

## Layout

```
configs/        models.yaml (roster, ports, revisions) · tasks.yaml (datasets, budgets) · experiments.yaml (conditions)
idiolects/      run.py (CLI) · writer.py · reader.py · agent.py (ReAct loop) · judge.py (held-out J) · llm.py (vLLM client + cache)
                tasks/ (alfworld, musique, longmemeval) · metrics.py · tables.py · make_tables.py
                experiments/ (checks = E0, cells = score stages, analyses = E6/E8/E9/E11/E12) · human/ (E13)
                stylometry.py · attribution.py · surprisal.py · prompts/*.txt (frozen at prereg-v1)
analysis/       glmm.R · power.R · mediation.py
scripts/        serve.sh (vLLM servers) · build_tracker.py (rebuilds ../Experiment_Tracker.xlsx)
tests/          test_core.py (metrics, parsing, tables) · test_pipeline.py (fake-LLM end-to-end E4)
```

## Validation still required before main runs

- Ministral uses its native Tekken tokenizer for both serving and local token counts. Local alignment checks passed; its actual deployment and log-probabilities still need E0 validation.
- Live ALFWorld reset, step, gold-state extraction and concurrent environment checks passed. E0 still requires replay of 100 complete source episodes and at least 200 parsed turns for S and each reader on each agent task.
- The real Phi-4 `prompt_logprobs` interface passed a smoke check. Validate each matrix reader before E12.
- GLMM, equivalence testing and the glmmTMB fallback have passed isolated synthetic software checks. Run `Rscript analysis/glmm.R E2` on the completed real pilot, then `Rscript analysis/power.R 500 4`. The three-family pilot cannot estimate the six-model same-family term. Keep pilot/synthetic outputs separate from E4.
- Human agreement, word-count validation and closed API extensions remain pending under the PI's requested execution order. Their gates are not automatically marked passed.
