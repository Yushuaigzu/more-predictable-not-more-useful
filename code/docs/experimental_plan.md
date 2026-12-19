# Machine Idiolects — Experimental Plan (ACL 2027)

Dec 1, 2026 · @opusle

## 1. How to use this plan

The project runs 18 experiments (E0–E17) that fill 30 result tables. The experiment phase is finished when every cell of every table is filled; writing starts only then.

**Rules for the person running the experiments**

1. Every number in a table comes from `python -m idiolects.make_tables`, which reads `results/` and writes `results/tables/<TableID>.md`. Never type a number by hand.
2. Table IDs (T00–T29) match file names in the code. Rows and columns are fixed as shown here; do not add, drop or reorder them.
3. Number format: rates as % with 1 decimal (e.g., 63.4); 95% confidence intervals as `63.4 [60.1, 66.8]`; p-values with 3 decimals (`<0.001` below that); coefficients with 2 decimals.
4. If a cell cannot be filled, write `—` and add a line to the deviations log in Section 10, with the reason.
5. Do not change a frozen decision (below) without sign-off. A change after E4 has started means rerunning everything that depends on it.
6. Run experiments in the order of the dependency gates in Section 6. A gate that fails stops the pipeline until it is resolved.
7. The pilot uses its own instances (dev split). Pilot instances never appear in any later table.

**Frozen decisions**

| Decision | Value | Reason |
| --- | --- | --- |
| Matrix models | 6 models of 7–14B: Qwen3 and Mistral at two sizes each, plus Llama and Gemma (roster below) | 6 self cells, 4 same-family cells, 26 cross-family cells; every model runs on a single GPU |
| Source agent (writes the trajectories) | A held-out model S, not in the matrix | Otherwise the reader that produced the trajectory gets a free advantage that looks like an idiolect |
| Judge and paraphrasers | Held-out models J, P1, P2 | LLM judges favor their own outputs; nothing in the matrix may judge or rewrite |
| Decoding | Temperature 0, top-p 1, one sample per run; Qwen3 with thinking off | Determinism; one comparable regime for all models |
| Length budget unit | Words (whitespace split), not model tokens | Token budgets favor models with efficient tokenizers |
| Budgets | 3 per task: Tight / Medium / Loose (Section 2) | RQ3; values calibrated once in E2, then frozen |
| Instances per task | 300 (test split); confirmed or raised by the power analysis in E2 | About 2,000 diagonal observations per task detect a 3-point effect |
| Writer prompt | One fixed prompt for all writers (`prompts/writer_default.txt`) | Style differences must come from the models, not prompts |
| Reader prompt | One fixed prompt per task for all readers | Same reason |
| Seeds | 13 for all sampling of instances and splits | Reproducibility |

**Model roster**

Confirm each Hugging Face repo id in E0 and record the exact revision hash in `configs/models.yaml`. Do not swap in newer releases after E0.

| ID | Model | Family | Size | Role |
| --- | --- | --- | --- | --- |
| M1 | Qwen3-8B (thinking off) | Qwen | small | writer + reader |
| M2 | Qwen3-14B (thinking off) | Qwen | large | writer + reader |
| M3 | Ministral-8B-Instruct-2410 | Mistral | small | writer + reader |
| M4 | Mistral-NeMo-Instruct-2407 (12B) | Mistral | large | writer + reader |
| M5 | Llama-3.1-8B-Instruct | Llama | small | writer + reader |
| M6 | Gemma-3-12B-it | Gemma | large | writer + reader |
| S | Phi-4 (14B) | Phi | — | source agent only |
| J | gpt-oss-20b (reasoning: medium); gpt-oss-120b if it fails the E0 κ check | gpt-oss | — | judge, fact checker, error labeler |
| P1 | GLM-4-9B-0414 | GLM | — | neutral paraphraser / rewriter |
| P2 | Granite-3.3-8B-Instruct | Granite | — | second paraphraser |
| X1 | Qwen3-8B with thinking on (same weights as M1) | Qwen | small | extension: reasoning mode (E16) |
| X2 | Qwen2.5-7B-Instruct | Qwen | small | extension: older version (E15) |
| X3 | Mistral-7B-Instruct-v0.3 | Mistral | small | extension: older version (E15) |

Every model is 7–14B and fits on one 40–80 GB GPU (gpt-oss-20b is a mixture-of-experts model with about 3.6B active parameters). Small readers raise the risk of floor effects on ALFWorld; E2 decision rule 2 catches this.

All models are served with vLLM through its OpenAI-compatible API. Every request and response is cached on disk, so a rerun costs nothing.

## 2. Datasets and task construction

Three public datasets cover the three ways agents write for a later reader: compacting their own context mid-task (ALFWorld), handing a partly finished job to another agent (MuSiQue), and keeping memory across sessions (LongMemEval). All three are cheap to run, scored automatically, and come with gold state, so key facts and probe questions can be generated without manual annotation.

| Task | Agent setting it models | Dataset | Split used | Test instances | Dev (pilot) instances | What the reader does | Primary metric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF | Context compaction | ALFWorld (TextWorld household tasks) | valid\_seen + valid\_unseen, topped up from train | 300 (150 episodes × 2 cuts) | 60 | Continues the episode in the live environment | Success (binary) |
| T2 MSQ | Sub-agent handoff | MuSiQue-Ans, 3- and 4-hop questions | dev | 300 | 60 | Continues searching, then answers | Exact match (binary) |
| T3 LME | Cross-session memory | LongMemEval\_S | full set (500 questions) | 300, stratified by question type | 60 | Answers the question from memory notes only | Judge-correct (binary) |

**One instance, end to end**

1. **Source run.** Agent S solves the task with a ReAct loop. Keep only episodes S solves (T1, T2), so the remainder is solvable from the cut.
2. **Cut.** Split the trajectory into a prefix (what the writer sees) and a remainder (discarded).
3. **Gold state.** From the environment or the dataset annotation, extract the key facts true at the cut, and generate 4 probe questions with gold answers.
4. **Write.** Each writer M1–M6 summarizes the prefix under a word budget with the fixed writer prompt.
5. **Read.** Each reader M1–M6 gets the task statement + one summary and continues the task (T1, T2) or answers the question (T3). It also answers the probe questions in a separate call.
6. **Score.** Task success, probe accuracy, steps, repeated work, error labels.

The prefix is rendered in one neutral format for all writers: `Step k | Thought: … | Action: … | Observation: …`.

**T1 ALF — ALFWorld**

- Run S (max 50 steps) on all valid\_seen and valid\_unseen games; add train games until there are 150 successful episodes with at least 12 steps.
- Two cuts per episode, after ⌊⅓ L⌋ and ⌊⅔ L⌋ steps (L = episode length). Cut position is a moderator in E7.
- To hand over, rebuild the environment by replaying the prefix actions (deterministic; checked in E0). The reader then has 30 steps to finish.
- Gold state from the TextWorld facts at the cut: object locations seen, object in hand, receptacles opened or examined, subgoals done.
- Probe templates: Where is \<object>? What are you holding? Which receptacles have you already searched? What step of the task remains?

**T2 MSQ — MuSiQue search agent**

- Tool environment: `search(query)` = BM25 over the question's 20 paragraphs (top 2 returned); `answer(text)` ends the episode. Max 12 steps.
- Keep questions S answers correctly (EM) after retrieving every gold supporting paragraph.
- Cut right after S retrieves the paragraph for hop ⌈n/2⌉ (n = number of hops), so roughly half of the work is done.
- Gold state: answers to the completed sub-questions (MuSiQue ships the decomposition) and the titles of paragraphs already retrieved.
- Probe templates: What is the answer to \<sub-question i>? Which entity must be looked up next? Which sources have you already read?

**T3 LME — LongMemEval memory**

- No source agent: the "trajectory" is the chat history (about 115k tokens, roughly 40–50 sessions).
- The writer builds memory incrementally: it reads the history in chunks of about 6 sessions and rewrites its memory notes after each chunk, never exceeding the budget. It does not see the question while writing (as in real memory).
- The reader sees only the final notes + the question. Score with J, using the official LongMemEval judge prompt.
- Sample 300 questions stratified by the 6 question types (information extraction, multi-session reasoning, knowledge update, temporal reasoning, single-session preference, abstention).
- Gold key facts: the evidence turns marked `has_answer`. T3 needs no separate probe, because the question is itself a probe.

**Length budgets (words)**

E2 calibrates the values; they are frozen afterwards. The rule is that Medium should give a handoff retention (HR, Section 3) between 0.4 and 0.8 for the median reader. Summaries over budget are regenerated once, then hard-truncated; the truncation rate is reported in T01.

| Task | Tight | Medium | Loose | Typical prefix length (words) |
| --- | --- | --- | --- | --- |
| T1 ALF | 50 | 120 | 300 | 600–2,500 (measure in E1) |
| T2 MSQ | 40 | 100 | 250 | 500–1,500 (measure in E1) |
| T3 LME | 150 | 500 | 1,500 | about 80,000 |

**Bounds for every reader**

Each reader also runs two reference conditions with no writer involved: **None** (task statement only, no summary) and **Full** (the raw prefix instead of a summary). They give the floor and ceiling for HR. For T3, Full means the full history, truncated from the start to fit the reader's context window.

## 3. Evaluation metrics

The headline metric is the **self-advantage Δ\_self**: how much better the diagonal cells (writer = reader) do than writer quality and reader skill alone predict. All other metrics either feed it, control it, or explain it.

**Per-run metrics** (one value per reader run)

| ID | Metric | Definition | Tasks |
| --- | --- | --- | --- |
| SUCC | Task success | T1: the environment reports the goal is done within 30 reader steps. T2: normalized exact match of the final answer with any gold alias. T3: J judges the answer correct (official LongMemEval judge prompt; abstention questions are correct when the reader declines) | all |
| F1 | Answer token F1 | SQuAD-style token F1 against the best gold alias | T2 |
| STEPS | Steps used | Reader actions until success or the cap; failures count as the cap | T1, T2 |
| RW | Repeated-work rate | Share of reader actions that redo prefix work. T1: going to or opening a receptacle already examined in the prefix. T2: a search that returns only paragraphs already retrieved in the prefix | T1, T2 |
| PACC | Probe accuracy | Share of the 4 probe questions answered correctly from the summary alone. Locations and entities: normalized EM; sets: F1 ≥ 0.5 counts as correct | T1, T2 |
| ERR | Failure cause | For failed runs, J assigns one label: missing-in-summary, misread-summary, wrong-in-summary, reader-planning, other. Validated on 100 human-labelled runs (Cohen's κ reported in T16) | all |

**Per-summary metrics** (one value per written summary)

| ID | Metric | Definition |
| --- | --- | --- |
| LEN | Length | Words; also the share of the budget used |
| COMP | Budget compliance | First-try summary within budget (%); truncation rate after the single retry |
| KFR | Key-fact recall | Share of gold key facts J finds stated in the summary (one entailment call per fact) |
| HALL | Unsupported-fact rate | Share of atomic claims in the summary (extracted by J) that the prefix does not support |
| STY | Style features | Bullet/header share, abbreviation rate, undefined-acronym rate, pronoun-to-noun ratio, numeric density, type–token ratio, mean sentence length, JSON/key-value share (definitions in `stylometry.py`) |
| XSUR | Cross-surprisal | Mean per-token negative log-likelihood of the summary under reader r, from vLLM `prompt_logprobs`, using the reader's own tokenizer |

**Matrix-level metrics** (one value per writer × reader cell or per matrix)

Let S(w, r) be the mean success when reader r reads writer w's summaries (one cell of a 6×6 matrix).

Handoff retention normalizes each reader between its own floor and ceiling (Section 2, None and Full):

```latex
\mathrm{HR}(w,r) = \frac{S(w,r) - S_{\text{None}}(r)}{S_{\text{Full}}(r) - S_{\text{None}}(r)}
```

Self-advantage comes from an additive model fitted by least squares to the 36 cell means. Writer quality and reader skill enter as additive terms; the diagonal and the same-family cells each get one extra coefficient:

```latex
S(w,r) = \mu + \alpha_w + \gamma_r + \Delta_{\text{self}}\,\mathbb{1}[w=r] + \Delta_{\text{fam}}\,\mathbb{1}[\text{fam}(w)=\text{fam}(r),\, w\ne r] + \varepsilon_{wr}
```

- **Δ\_self** = the diagonal coefficient, in percentage points. If every reader gains d points on its own summaries, Δ\_self = d exactly. Simple double-centering would report 5d/6 and mix in part of the family effect.
- **Δ\_fam** = the same-family coefficient (4 cells: Qwen3-8B/14B and Ministral/NeMo, both directions). It is estimated jointly with Δ\_self, so the two do not leak into each other.
- **Per-reader self-advantage Δ\_self(r)** = S(r, r) minus the cell's additive prediction μ + α\_r + γ\_r. The six values average exactly to Δ\_self.
- The same model fits the 3×3 pilot (no family term) and the 7×7 robustness matrices. Code: `metrics.cell_fit`.

**Uncertainty and tests for matrix metrics**

- 95% CI: bootstrap over instances (2,000 resamples). The whole instance is resampled, so all 36 cells move together.
- Permutation test of Δ\_self: double-center the matrix, E(w, r) = S(w, r) − row mean − column mean + grand mean. Then compare the mean of E on the diagonal with its mean along each of the 720 matchings of writers to readers (exact test, N = 6). The p-value is the share of matchings with a mean at least as high as the diagonal's.
- The GLMM in Section 4 is the confirmatory test; Δ\_self is the readable effect size in percentage points.

**Classifier and human metrics**

| ID | Metric | Definition |
| --- | --- | --- |
| ATTR | Writer attribution | 6-way accuracy and macro-F1 of a classifier that predicts the writer from summary text (chance = 16.7%) |
| H-PACC | Human probe accuracy | Same as PACC, answered by people |
| H-TIME | Human time | Seconds per summary, from opening it to submitting the answers |
| H-CLR | Human clarity | 1–5 rating of "Could you continue this task from these notes?" |

## 4. Statistical analysis

The confirmatory test of RQ1 is the `self` coefficient of one logistic mixed model per task, Holm-corrected across the 3 tasks. Every other model is exploratory and labelled as such in the paper.

**Confirmatory model (RQ1, RQ2) — fit per task on reader runs at Medium budget**

```latex
\operatorname{logit} P(y_{iwr}=1) = \beta_0 + \beta_{\text{self}}\,\mathbb{1}[w=r] + \beta_{\text{fam}}\,\mathbb{1}[\text{fam}(w)=\text{fam}(r),\,w\ne r] + \alpha_w + \gamma_r + u_i, \quad u_i \sim \mathcal{N}(0,\sigma_u^2)
```

- i = instance, w = writer, r = reader. α and γ are writer and reader fixed effects (sum-to-zero coding); u is an instance random intercept.
- The writer and reader fixed effects remove the confound that strong models write and read better. β\_self is identified only by the interaction (the diagonal).
- Report β\_self and β\_fam as odds ratios with Wald 95% CIs, and as average marginal effects in percentage points.
- Fit with R `lme4::glmer` (`bobyqa` optimizer), script `analysis/glmm.R`. If it fails to converge, refit with `glmmTMB` and note it in the deviations log.
- Test: H1 is one-sided, β\_self > 0. Holm across T1–T3 at α = 0.05. RQ1 counts as supported if at least 2 of 3 tasks survive.
- RQ2 compares β\_self with β\_fam. Identity matters beyond family if β\_self − β\_fam > 0 (Wald test of the contrast).

**Exploratory models (RQ3, RQ4)**

| Model | Added to the confirmatory model | Data | Answers |
| --- | --- | --- | --- |
| Budget | `budget` main effect + `self × budget` | all 3 budgets | Does Δ\_self grow as summaries get shorter? |
| Reader size | `self × reader_size` | Medium | Is Δ\_self larger for small readers? |
| Cut position | `cut` + `self × cut` | T1, Medium | Early vs late handoff |
| Content | `KFR` (+ `HALL`) as covariates | Medium | Does Δ\_self survive when content is held fixed? |
| Mediation | `XSUR` as mediator of `self` | Medium | Is Δ\_self carried by the reader finding the text familiar? |
| Graded distance | replace `self` and `fam` with style distance d(w, r) | Medium | Does success fall smoothly with stylistic distance? |

- Mediation: product-of-coefficients with a bootstrap CI (2,000 resamples, clustered by instance); report the proportion mediated.
- Style distance d(w, r): 1 − the confusion rate between w and r in the attribution classifier (E11), symmetrized, with the diagonal set to 0.

**Pre-registration**

Freeze this section, the frozen decisions and the analysis code (git tag `prereg-v1`) before E4 starts. Upload the frozen plan to OSF as a time-stamped pre-registration. Reviewers value this for a study whose headline is a small interaction effect.

**Power analysis (done in E2)**

1. Fit the confirmatory model to the pilot data (3×3 matrix, 60 instances).
2. Simulate 500 datasets at the full design (6×6, n instances) with the pilot variance components and β\_self set to the value that gives +3 percentage points at the pilot's mean success.
3. Power = share of simulations with a one-sided p < 0.0167 (the strictest Holm threshold).
4. Pick the smallest n in {300, 400, 500} with power ≥ 0.80. If even 500 falls short, report the minimum detectable effect at n = 500 and go ahead (the design and the probe metric still answer RQ1).

**Equivalence fallback (if H1 fails)**

If β\_self is not significant, run a TOST equivalence test on Δ\_self with bounds of ±2 percentage points. A significant TOST supports the "machine-facing text is model-agnostic" framing of the outline's fallback with evidence, not just the absence of an effect.

## 5. Code framework

The code is in the project folder under `idiolects/` (this file: `docs/experimental_plan.md` (README inside). It already runs end to end: a test with a fake LLM pushes 12,960 reader runs through write → read → score, fills T05–T09, and recovers a planted +25-point self-advantage. What remains is pointing it at real models and data.

**What each part does**

| Path | Role | Used by |
| --- | --- | --- |
| `configs/models.yaml` | Roster, vLLM ports, families, sizes, revision hashes (fill in E0) | all |
| `configs/tasks.yaml` | Dataset paths, n, cut points, budgets (update after E2) | all |
| `configs/experiments.yaml` | Writers, readers, budgets and conditions per matrix experiment | E2–E5, E7, E10, E14–E17 |
| `idiolects/run.py` | Command line: `--exp`, `--stage write / read / score`, `--task`, `--variant` | all |
| `idiolects/tasks/` | ALFWorld (replay env, gold state, probes), MuSiQue (BM25 search env), LongMemEval (sessions, stratified sample) | E1 and every read |
| `idiolects/writer.py` | Summary under a word budget: one retry, then truncation; rolling memory for T3; optional P1/P2 rewrite | write stages |
| `idiolects/reader.py` | Continue (ReAct), answer from notes, probe questions, None/Full bounds, authorship framing | read stages |
| `idiolects/judge.py` | Held-out J: T3 correctness, key-fact recall, unsupported claims, failure labels | E4, E8, E9 |
| `idiolects/llm.py` | vLLM client, SQLite cache of every call, parallel map, `prompt_logprobs` | all |
| `idiolects/metrics.py` | Cell model (Δ\_self, Δ\_fam, Δ\_self(r)), permutation test, bootstrap, HR | all score stages |
| `idiolects/tables.py` | Exact layouts of T00–T29, identical to this plan; validates every cell written | all |
| `idiolects/experiments/` | `checks.py` (E0), `cells.py` (score stages), `analyses.py` (E6, E8, E9, E11, E12) | — |
| `idiolects/stylometry.py`, `attribution.py`, `surprisal.py` | Style features, writer classifiers, cross-surprisal | E11, E12 |
| `idiolects/human/` | Annotation sheets (Latin square) and scoring | E13 |
| `idiolects/prompts/` | Every prompt as a text file; frozen at the `prereg-v1` tag | all |
| `analysis/glmm.R`, `power.R`, `mediation.py` | Confirmatory GLMMs, power simulation, mediation | E2, E4, E6, E7, E9, E11, E12, E17 |
| `tests/` | Unit tests + fake-LLM end-to-end test (`pytest -q`, no GPU) | before any real run |

**How a number reaches a table**

1. `--stage write` appends summaries to `results/<exp>/summaries.jsonl`; `--stage read` appends runs to `results/<exp>/runs.jsonl`. Both resume after a crash, and repeated model calls come from the cache.
2. `--stage score` (and the R scripts) write cells to `results/cells/<TableID>.csv`. A cell whose row or column is not in this plan's layout raises an error.
3. `python -m idiolects.make_tables` renders `results/tables/<TableID>.md` and prints the empty cells left per table. The assistant pastes the rendered tables into Sections 7–9.

**Verify these before trusting results** (written without access to the real dependencies)

- [ ] ALFWorld wrapper calls in `tasks/alfworld.py` match the installed `alfworld` version (E0 replay check must pass).
- [ ] vLLM `prompt_logprobs` response shape in `llm.prompt_logprobs` (try 5 summaries before E12).
- [ ] R scripts: run `Rscript analysis/glmm.R E4` once on the pilot's `glmm_input.csv` before E4.
- [ ] `prompts/judge_lme.txt` replaced with the official LongMemEval judge prompts.
- [ ] J (gpt-oss-20b) passes the κ ≥ 0.80 check in T00; otherwise switch J to gpt-oss-120b.

E0 runs in two parts: `--stage pre` (model checks, before E1) and `--stage post` (replay, parser and judge checks, after E1 and E3).

## 6. Experiment index

There are 18 experiments that fill 30 tables (T00–T29). E0–E4 are the critical path. Everything after E4 reuses its summaries and reader runs, except where a row says it needs new runs.

| ID | Experiment | Answers | Depends on | New model runs | Tables | Gate before moving on |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | Infrastructure and sanity checks | — | — | small | T00 | All checks pass |
| E1 | Source trajectories and instance building | — | E0 | S only | T01 | ≥ 300 test + 60 dev instances per task |
| E2 | Pilot (3×3) and power analysis | design | E1 | yes | T02, T03 | Budgets calibrated; n fixed; full-context success of every reader 20–90% |
| E3 | Reader bounds (None / Full) | normalization | E1 | yes | T04 | Full > None for every reader and task |
| E4 | Main writer × reader matrix | RQ1 | E2, E3, prereg tag | yes (main cost) | T05–T09 | Parse failures < 2% per cell |
| E5 | State-probe matrix | RQ1 (low noise) | E4 summaries | yes (single calls) | T10, T11 | — |
| E6 | Family vs identity | RQ2 | E4 | none | T12 | — |
| E7 | Budget, reader size, cut position | RQ3 | E4 at all 3 budgets | yes (Tight, Loose) | T13, T14, T15 | — |
| E8 | Behavior after handoff | RQ1, RQ3 | E4 | J labels only | T16 | Label κ ≥ 0.6 |
| E9 | Content control | confound | E4 | J only | T17, T18 | Fact-check κ ≥ 0.7 |
| E10 | Paraphrase (style removal) control | confound, RQ4 | E4 | yes | T19 | Paraphrase KFR within 3 points of original |
| E11 | Writer attribution and stylometry | RQ4 | E4 summaries | classifier only | T20, T21 | — |
| E12 | Reader familiarity (cross-surprisal) and mediation | RQ4 | E4, E11 | logprob calls | T22, T23 | — |
| E13 | Human readers | implication (audit) | E4 summaries | people | T24 | IRB / ethics approval |
| E14 | Mitigations | RQ5 | E4 | yes | T25 | — |
| E15 | Model-version drift | implication (upgrades) | E1 | yes | T26 | — |
| E16 | Robustness | all RQs | E4 | yes | T27 | — |
| E17 | Authorship framing | alternative explanation | E4 | yes | T28 | — |
| — | Research-question scorecard | all | E4–E17 | none | T29 | Filled last; ends the experiment phase |

**Run-count overview (test split)**

| Experiment | Writers | Readers | Budgets | Tasks | Instances per task | Reader runs |
| --- | --- | --- | --- | --- | --- | --- |
| E3 bounds | — | 6 | — (None, Full) | 3 | 300 | 10,800 |
| E4 main | 6 | 6 | 1 (Medium) | 3 | 300 | 32,400 |
| E7 budgets | 6 | 6 | 2 (Tight, Loose) | 3 | 300 | 64,800 |
| E5 probes | 6 | 6 | 3 | 2 | 300 | 32,400 single calls |
| E10 paraphrase | 6 × 2 paraphrasers | 6 | 1 | 3 | 300 | 64,800 |
| E14 mitigations | 6 × 2 new methods (rewrite reuses E10) | 6 | 1 | 3 | 300 | 64,800 |
| E15 drift | 4 | 4 | 1 | 3 | 150 | 7,200 |
| E16 robustness | varies | varies | 1 | 3 | 150 | about 30,000 |
| E17 framing | 6 | 6 (2 framings) | 1 | 3 | 150 | 32,400 |

E10 and E14 are the most expensive add-ons. If compute runs short, cut them to 150 instances per task first, and note it in the deviations log.

## 7. Experiments E0–E4: setup, pilot and main matrix

Each experiment lists its goal, steps, command and the exact empty tables to fill. M-IDs follow the roster in Section 1. Unless stated otherwise, cells are success rates in %.

### E0 — Infrastructure and sanity checks

**Goal:** prove the pipeline is correct before any result is trusted. **Command:** `python -m idiolects.run --exp E0`

**T00. Infrastructure checks**

| Check | Scope | Pass criterion | Measured value | Pass (Y/N) |
| --- | --- | --- | --- | --- |
| Model ids and revisions resolve | 13 models | all load in vLLM |  |  |
| Chat-template smoke test | 13 models | well-formed reply to 5 fixed prompts |  |  |
| Decoding determinism | M1–M6, 200 repeated requests each | ≥ 98% identical outputs |  |  |
| Cache replay | 500 cached requests | 100% served from cache, 0 GPU calls |  |  |
| ALFWorld replay fidelity | 100 S episodes | 100% of observations match after replay |  |  |
| MuSiQue retrieval determinism | 100 questions | identical top-2 for repeated queries |  |  |
| Action parser coverage | S + M1–M6, 200 turns each per task | ≥ 98% of turns parse |  |  |
| Word counter | 50 summaries, hand-counted | exact match |  |  |
| Judge J vs human (T3 correctness) | 100 answers, 2 annotators | Cohen's κ ≥ 0.80 |  |  |
| Fact checker J vs human (KFR) | 100 fact–summary pairs | Cohen's κ ≥ 0.70 |  |  |

### E1 — Source trajectories and instances

**Goal:** build the 300 test + 60 dev instances per task (Section 2). **Command:** `python -m idiolects.run --exp E1 --task {alfworld,musique,longmemeval}`

**T01. Instance statistics**

| Task | Source episodes run | Source success (%) | Test instances | Dev instances | Prefix length, words (mean ± SD) | Prefix steps or sessions (mean) | Key facts per instance (mean) | Probe questions per instance | Remaining gold steps (mean) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF |  |  |  |  |  |  |  |  |  |
| T2 MSQ |  |  |  |  |  |  |  |  |  |
| T3 LME |  |  |  |  |  |  |  |  |  |

### E2 — Pilot and power analysis

**Goal:** estimate the effect size and noise, calibrate budgets, and fix n. **Design:** 3×3 matrix of the small models (M1, M3, M5) on the 60 dev instances per task, all 3 candidate budgets, plus None/Full bounds. **Command:** `python -m idiolects.run --exp E2`, then `Rscript analysis/power.R`

**Decision rules:** (1) If Medium HR is outside 0.4–0.8, move all three budgets by the same factor and rerun the pilot once. (2) If a reader's Full success is below 20% or above 90% on a task, flag it (floor or ceiling). Then change the reader step cap, or replace that model with the next size in its family. (3) n comes from T03.

**T02. Pilot matrix (Medium budget, dev split)**

| Task | Writer ↓ / Reader → | M1 | M3 | M5 | Row mean |
| --- | --- | --- | --- | --- | --- |
| T1 ALF | M1 |  |  |  |  |
| T1 ALF | M3 |  |  |  |  |
| T1 ALF | M5 |  |  |  |  |
| T1 ALF | Δ\_self (pp) |  |  |  |  |
| T2 MSQ | M1 |  |  |  |  |
| T2 MSQ | M3 |  |  |  |  |
| T2 MSQ | M5 |  |  |  |  |
| T2 MSQ | Δ\_self (pp) |  |  |  |  |
| T3 LME | M1 |  |  |  |  |
| T3 LME | M3 |  |  |  |  |
| T3 LME | M5 |  |  |  |  |
| T3 LME | Δ\_self (pp) |  |  |  |  |

In the Δ\_self rows, the reader columns hold the per-reader Δ\_self(r) and Row mean holds Δ\_self.

**T03. Budget calibration and power**

| Task | Tight (words) | Medium (words) | Loose (words) | Median HR at Medium | Instance SD σ\_u (logit) | Power, n = 300 | Power, n = 400 | Power, n = 500 | Chosen n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF |  |  |  |  |  |  |  |  |  |
| T2 MSQ |  |  |  |  |  |  |  |  |  |
| T3 LME |  |  |  |  |  |  |  |  |  |

### E3 — Reader bounds

**Goal:** the floor (None) and ceiling (Full) for each reader, which are needed for HR and the reader-strength analysis. **Command:** `python -m idiolects.run --exp E3`

**T04. Reader bounds (test split)**

| Reader | T1 ALF None | T1 ALF Full | T2 MSQ None | T2 MSQ Full | T3 LME None | T3 LME Full | Mean Full (reader strength) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 Qwen3-8B |  |  |  |  |  |  |  |
| M2 Qwen3-14B |  |  |  |  |  |  |  |
| M3 Ministral-8B |  |  |  |  |  |  |  |
| M4 Mistral-NeMo-12B |  |  |  |  |  |  |  |
| M5 Llama-3.1-8B |  |  |  |  |  |  |  |
| M6 Gemma-3-12B |  |  |  |  |  |  |  |

### E4 — Main writer × reader matrix (RQ1)

**Goal:** the core result. Every writer summarizes every test instance at the Medium budget; every reader continues from every summary. **Commands:** `python -m idiolects.run --exp E4 --stage write`, then `--stage read`, then `--stage score`, then `Rscript analysis/glmm.R E4`. Create the `prereg-v1` tag before `--stage read`.

**T05. Summary statistics (Medium budget)**

| Writer | T1 words (mean) | T1 first-try compliance (%) | T2 words (mean) | T2 first-try compliance (%) | T3 words (mean) | T3 first-try compliance (%) | Truncated after retry, all tasks (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 Qwen3-8B |  |  |  |  |  |  |  |
| M2 Qwen3-14B |  |  |  |  |  |  |  |
| M3 Ministral-8B |  |  |  |  |  |  |  |
| M4 Mistral-NeMo-12B |  |  |  |  |  |  |  |
| M5 Llama-3.1-8B |  |  |  |  |  |  |  |
| M6 Gemma-3-12B |  |  |  |  |  |  |  |

**T06. T1 ALF success matrix (Medium budget, n = 300 per cell)**

| Writer ↓ / Reader → | M1 | M2 | M3 | M4 | M5 | M6 | Row mean (writer quality) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 |  |  |  |  |  |  |  |
| M2 |  |  |  |  |  |  |  |
| M3 |  |  |  |  |  |  |  |
| M4 |  |  |  |  |  |  |  |
| M5 |  |  |  |  |  |  |  |
| M6 |  |  |  |  |  |  |  |
| Column mean (reader skill) |  |  |  |  |  |  |  |
| Δ\_self(r): diagonal minus additive prediction (pp) |  |  |  |  |  |  | Δ\_self = |

**T07. T2 MSQ success matrix (EM, Medium budget, n = 300 per cell)** — same layout as T06.

| Writer ↓ / Reader → | M1 | M2 | M3 | M4 | M5 | M6 | Row mean (writer quality) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 |  |  |  |  |  |  |  |
| M2 |  |  |  |  |  |  |  |
| M3 |  |  |  |  |  |  |  |
| M4 |  |  |  |  |  |  |  |
| M5 |  |  |  |  |  |  |  |
| M6 |  |  |  |  |  |  |  |
| Column mean (reader skill) |  |  |  |  |  |  |  |
| Δ\_self(r): diagonal minus additive prediction (pp) |  |  |  |  |  |  | Δ\_self = |

**T08. T3 LME success matrix (judge-correct, Medium budget, n = 300 per cell)** — same layout as T06.

| Writer ↓ / Reader → | M1 | M2 | M3 | M4 | M5 | M6 | Row mean (writer quality) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 |  |  |  |  |  |  |  |
| M2 |  |  |  |  |  |  |  |
| M3 |  |  |  |  |  |  |  |
| M4 |  |  |  |  |  |  |  |
| M5 |  |  |  |  |  |  |  |
| M6 |  |  |  |  |  |  |  |
| Column mean (reader skill) |  |  |  |  |  |  |  |
| Δ\_self(r): diagonal minus additive prediction (pp) |  |  |  |  |  |  | Δ\_self = |

**T09. Self-advantage summary (RQ1, confirmatory)**

| Task | Diagonal mean (%) | Same-family mean (%) | Cross-family mean (%) | Δ\_self, pp \[95% CI\] | Permutation p | β\_self odds ratio \[95% CI\] | One-sided p | Holm-adjusted p | H1 supported (Y/N) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF |  |  |  |  |  |  |  |  |  |
| T2 MSQ |  |  |  |  |  |  |  |  |  |
| T3 LME |  |  |  |  |  |  |  |  |  |
| Pooled (task fixed effect) |  |  |  |  |  |  | — | — | — |

## 8. Experiments E5–E10: probes, family, compression and confound controls

### E5 — State-probe matrix (low-noise RQ1)

**Goal:** a second, low-noise measure of the same effect. Each reader answers the 4 probe questions from the summary alone, with no environment. **Command:** `python -m idiolects.run --exp E5` (all 3 budgets; T10 and T11 show Medium).

**T10. T1 ALF probe accuracy matrix (PACC %, Medium)**

| Writer ↓ / Reader → | M1 | M2 | M3 | M4 | M5 | M6 | Row mean (writer quality) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 |  |  |  |  |  |  |  |
| M2 |  |  |  |  |  |  |  |
| M3 |  |  |  |  |  |  |  |
| M4 |  |  |  |  |  |  |  |
| M5 |  |  |  |  |  |  |  |
| M6 |  |  |  |  |  |  |  |
| Column mean (reader skill) |  |  |  |  |  |  |  |
| Δ\_self(r): diagonal minus additive prediction (pp) |  |  |  |  |  |  | Δ\_self = |

**T11. T2 MSQ probe accuracy matrix (PACC %, Medium)**

| Writer ↓ / Reader → | M1 | M2 | M3 | M4 | M5 | M6 | Row mean (writer quality) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 |  |  |  |  |  |  |  |
| M2 |  |  |  |  |  |  |  |
| M3 |  |  |  |  |  |  |  |
| M4 |  |  |  |  |  |  |  |
| M5 |  |  |  |  |  |  |  |
| M6 |  |  |  |  |  |  |  |
| Column mean (reader skill) |  |  |  |  |  |  |  |
| Δ\_self(r): diagonal minus additive prediction (pp) |  |  |  |  |  |  | Δ\_self = |

### E6 — Family vs identity (RQ2)

**Goal:** separate "my own text" from "text from my model family". No new runs; it uses the E4 confirmatory model. **Command:** `Rscript analysis/glmm.R E6`

**T12. Identity vs family effects (Medium)**

| Task | β\_self odds ratio \[95% CI\] | β\_fam odds ratio \[95% CI\] | β\_self − β\_fam, logit \[95% CI\] | p (contrast) | Marginal effect self (pp) | Marginal effect family (pp) | Δ\_fam from matrix (pp) \[95% CI\] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF |  |  |  |  |  |  |  |
| T2 MSQ |  |  |  |  |  |  |  |
| T3 LME |  |  |  |  |  |  |  |
| Pooled |  |  |  |  |  |  |  |

### E7 — Compression, reader strength and handoff position (RQ3)

**Goal:** find what makes the effect larger. Rerun the E4 write → read → score pipeline at the Tight and Loose budgets. **Command:** `python -m idiolects.run --exp E7`, then `Rscript analysis/glmm.R E7`

**T13. Self-advantage by budget**

| Task | Δ\_self Tight (pp) \[95% CI\] | Δ\_self Medium (pp) \[95% CI\] | Δ\_self Loose (pp) \[95% CI\] | Mean HR Tight | Mean HR Medium | Mean HR Loose | self × log2(budget), logit \[95% CI\] | p (interaction) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF |  |  |  |  |  |  |  |  |
| T2 MSQ |  |  |  |  |  |  |  |  |
| T3 LME |  |  |  |  |  |  |  |  |

**T14. Self-advantage by reader (Medium)**

| Reader | Size | Reader strength: mean Full success (%) | Δ\_self(r) T1 ALF (pp) | Δ\_self(r) T2 MSQ (pp) | Δ\_self(r) T3 LME (pp) | Mean Δ\_self(r) (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| M1 Qwen3-8B | small |  |  |  |  |  |
| M2 Qwen3-14B | large |  |  |  |  |  |
| M3 Ministral-8B | small |  |  |  |  |  |
| M4 Mistral-NeMo-12B | large |  |  |  |  |  |
| M5 Llama-3.1-8B | small |  |  |  |  |  |
| M6 Gemma-3-12B | large |  |  |  |  |  |
| Small readers, mean | — | — |  |  |  |  |
| Large readers, mean | — | — |  |  |  |  |
| self × reader\_size, logit \[95% CI\] (p) | — | — |  |  |  |  |

**T15. Self-advantage by instance type (Medium)**

| Task | Subgroup | Instances | Mean success, all cells (%) | Δ\_self (pp) \[95% CI\] | p (interaction with subgroup) |
| --- | --- | --- | --- | --- | --- |
| T1 ALF | Early cut (⅓) |  |  |  |  |
| T1 ALF | Late cut (⅔) |  |  |  | — |
| T2 MSQ | 3-hop |  |  |  |  |
| T2 MSQ | 4-hop |  |  |  | — |
| T3 LME | Information extraction |  |  |  |  |
| T3 LME | Multi-session reasoning |  |  |  | — |
| T3 LME | Knowledge update |  |  |  | — |
| T3 LME | Temporal reasoning |  |  |  | — |
| T3 LME | Single-session preference |  |  |  | — |
| T3 LME | Abstention |  |  |  | — |

The p-value goes in the first row of each task: a joint test of self × subgroup.

### E8 — Behavior after handoff

**Goal:** show how readers fail on other models' notes: more repeated work, or more missing information. J labels every failed reader run; 100 of them are also labelled by two people to validate J. **Command:** `python -m idiolects.run --exp E8`

**T16. Behavior by cell group (Medium)**

| Task | Cell group | Steps (mean) | Repeated work (%) | Missing-in-summary (% of failures) | Misread-summary (%) | Wrong-in-summary (%) | Reader-planning (%) | Other (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF | Self (6 cells) |  |  |  |  |  |  |  |
| T1 ALF | Same family (4 cells) |  |  |  |  |  |  |  |
| T1 ALF | Cross family (26 cells) |  |  |  |  |  |  |  |
| T2 MSQ | Self (6 cells) |  |  |  |  |  |  |  |
| T2 MSQ | Same family (4 cells) |  |  |  |  |  |  |  |
| T2 MSQ | Cross family (26 cells) |  |  |  |  |  |  |  |
| T3 LME | Self (6 cells) | — | — |  |  |  |  |  |
| T3 LME | Same family (4 cells) | — | — |  |  |  |  |  |
| T3 LME | Cross family (26 cells) | — | — |  |  |  |  |  |
| All | Label validation, J vs human (Cohen's κ) | — | — |  |  |  |  |  |

### E9 — Content control

**Goal:** rule out "some writers simply include facts their own family needs". Measure each summary's content and refit the model with content held fixed. **Command:** `python -m idiolects.run --exp E9`, then `Rscript analysis/glmm.R E9`

**T17. Summary content by writer (Medium)**

| Writer | KFR T1 ALF (%) | KFR T2 MSQ (%) | KFR T3 LME (%) | HALL T1 ALF (%) | HALL T2 MSQ (%) | HALL T3 LME (%) |
| --- | --- | --- | --- | --- | --- | --- |
| M1 Qwen3-8B |  |  |  |  |  |  |
| M2 Qwen3-14B |  |  |  |  |  |  |
| M3 Ministral-8B |  |  |  |  |  |  |
| M4 Mistral-NeMo-12B |  |  |  |  |  |  |
| M5 Llama-3.1-8B |  |  |  |  |  |  |
| M6 Gemma-3-12B |  |  |  |  |  |  |

**T18. Self-advantage with content held fixed**

| Task | Δ\_self, raw (pp) | β\_self OR, no covariates | β\_self OR with KFR + HALL \[95% CI\] | p | Instances where all 6 writers have KFR = 100% | Δ\_self on that subset (pp) \[95% CI\] |
| --- | --- | --- | --- | --- | --- | --- |
| T1 ALF |  |  |  |  |  |  |
| T2 MSQ |  |  |  |  |  |  |
| T3 LME |  |  |  |  |  |  |

### E10 — Paraphrase (style-removal) control

**Goal:** keep the content and remove the writer's style. P1 and P2 rewrite every Medium summary ("same facts, same length, plain neutral wording"); all 36 cells are rerun on the rewrites. If Δ\_self shrinks while KFR stays, style carries the idiolect. Two paraphrasers show the result is not specific to one rewriter. **Command:** `python -m idiolects.run --exp E10`

**T19. Effect of removing style**

| Task | Summaries read | Mean success, all cells (%) | Diagonal mean (%) | Δ\_self (pp) \[95% CI\] | Permutation p | KFR (%) | Writer attribution accuracy (%) | Δ\_self kept (% of original) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF | Original |  |  |  |  |  |  | 100 |
| T1 ALF | Paraphrased by P1 |  |  |  |  |  |  |  |
| T1 ALF | Paraphrased by P2 |  |  |  |  |  |  |  |
| T2 MSQ | Original |  |  |  |  |  |  | 100 |
| T2 MSQ | Paraphrased by P1 |  |  |  |  |  |  |  |
| T2 MSQ | Paraphrased by P2 |  |  |  |  |  |  |  |
| T3 LME | Original |  |  |  |  |  |  | 100 |
| T3 LME | Paraphrased by P1 |  |  |  |  |  |  |  |
| T3 LME | Paraphrased by P2 |  |  |  |  |  |  |  |

## 9. Experiments E11–E17: where the idiolect lives, human readers, mitigation, robustness

### E11 — Writer attribution and stylometry (RQ4)

**Goal:** test whether each writer's style can be recognized, and which features make up the idiolect. Two classifiers, 5-fold cross-validation grouped by instance, so that no instance appears in both train and test: (a) character 2–5-gram TF-IDF + logistic regression; (b) fine-tuned ModernBERT-base. **Command:** `python -m idiolects.run --exp E11`

**T20. Writer attribution (6-way, chance = 16.7%)**

| Classifier | Texts | Accuracy (%) | Macro-F1 | Recall M1 | Recall M2 | Recall M3 | Recall M4 | Recall M5 | Recall M6 | Most confused pair |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Char n-gram LR | T1 ALF original |  |  |  |  |  |  |  |  |  |
| Char n-gram LR | T2 MSQ original |  |  |  |  |  |  |  |  |  |
| Char n-gram LR | T3 LME original |  |  |  |  |  |  |  |  |  |
| Char n-gram LR | All tasks original |  |  |  |  |  |  |  |  |  |
| ModernBERT | T1 ALF original |  |  |  |  |  |  |  |  |  |
| ModernBERT | T2 MSQ original |  |  |  |  |  |  |  |  |  |
| ModernBERT | T3 LME original |  |  |  |  |  |  |  |  |  |
| ModernBERT | All tasks original |  |  |  |  |  |  |  |  |  |
| ModernBERT | All tasks, paraphrased by P1 |  |  |  |  |  |  |  |  |  |
| ModernBERT | All tasks, paraphrased by P2 |  |  |  |  |  |  |  |  |  |

**T21. Stylometric profile by writer (Medium, all tasks pooled)**

| Writer | Words per sentence | Bullet or header lines (%) | Abbreviations per 100 words | Undefined acronyms per 100 words | Pronoun-to-noun ratio | Numbers per 100 words | Type–token ratio | Key-value or JSON lines (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 Qwen3-8B |  |  |  |  |  |  |  |  |
| M2 Qwen3-14B |  |  |  |  |  |  |  |  |
| M3 Ministral-8B |  |  |  |  |  |  |  |  |
| M4 Mistral-NeMo-12B |  |  |  |  |  |  |  |  |
| M5 Llama-3.1-8B |  |  |  |  |  |  |  |  |
| M6 Gemma-3-12B |  |  |  |  |  |  |  |  |
| P1 paraphrases (reference) |  |  |  |  |  |  |  |  |
| Writer–reader distance effect, logit per SD \[95% CI\] |  |  |  |  |  |  |  |  |

The last row comes from adding the absolute difference between the writer's feature and the reader's own feature (as a writer) to the confirmatory model, one feature at a time. A negative value means that the further the writer's style is from the reader's own on that feature, the lower the success.

### E12 — Reader familiarity and mediation (RQ4)

**Goal:** test whether readers succeed because the text is familiar (low surprisal) to them. XSUR comes from one `prompt_logprobs` call per summary per reader, inside the reader's own chat template. Tokenizers differ, so only compare values within a reader's column (z-scored per column). **Command:** `python -m idiolects.run --exp E12`, then `python analysis/mediation.py`

**T22. Cross-surprisal matrix (z-score within reader, Medium, all tasks pooled; lower = more familiar)**

| Writer ↓ / Reader → | M1 | M2 | M3 | M4 | M5 | M6 | Row mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 |  |  |  |  |  |  |  |
| M2 |  |  |  |  |  |  |  |
| M3 |  |  |  |  |  |  |  |
| M4 |  |  |  |  |  |  |  |
| M5 |  |  |  |  |  |  |  |
| M6 |  |  |  |  |  |  |  |
| Rank of own text within column (1 = most familiar) |  |  |  |  |  |  | Mean rank = |

**T23. Mediation and graded distance**

| Task | Total self effect (pp) | Indirect effect via XSUR (pp) \[95% CI\] | Direct effect (pp) \[95% CI\] | Proportion mediated (%) | Style distance d(w, r), logit per SD \[95% CI\] | p | β\_self OR after adding d(w, r) \[95% CI\] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF |  |  |  |  |  |  |  |
| T2 MSQ |  |  |  |  |  |  |  |
| T3 LME |  |  |  |  |  |  |  |

### E13 — Human readers

**Goal:** test the outline's claim that people may be the worst readers of agent notes. **Design:** 120 instances (60 T1, 60 T2) × 6 writers = 720 summaries. 12 annotators each answer the probe questions for 60 summaries plus 12 overlap summaries (about 90 minutes, paid at local research rates). Each annotator sees each instance at most once, and writers are balanced with a Latin square. 20% of items are double-annotated for agreement. Model readers' PACC on the same 720 items comes from E5. Get ethics approval before recruiting. **Command:** `python -m idiolects.human.export` (builds the annotation set), then `python -m idiolects.human.score`

**T24. Human vs model readers (probe questions, Medium)**

| Writer | Human PACC (%) \[95% CI\] | Model readers' PACC, same items (%) | Best model reader's PACC (%) | Human − model mean (pp) | Human time per summary (s) | Clarity, 1–5 (mean) |
| --- | --- | --- | --- | --- | --- | --- |
| M1 Qwen3-8B |  |  |  |  |  |  |
| M2 Qwen3-14B |  |  |  |  |  |  |
| M3 Ministral-8B |  |  |  |  |  |  |
| M4 Mistral-NeMo-12B |  |  |  |  |  |  |
| M5 Llama-3.1-8B |  |  |  |  |  |  |
| M6 Gemma-3-12B |  |  |  |  |  |  |
| All writers |  |  |  |  |  |  |
| Inter-annotator agreement (Krippendorff's α) |  | — | — | — | — |  |
| Spearman ρ of writer ranking, human vs models |  | — | — | — | — |  |

### E14 — Mitigations (RQ5)

**Goal:** find a cheap way to remove the cross-model penalty. Three methods: **Stranger prompt** (the writer is told the reader is an unknown, different model and must define every abbreviation and state its assumptions); **Neutral rewrite** (P1 rewrites the summary; reuses the E10 P1 runs); **Schema** (the writer fills fixed fields: Goal / Done so far / Known facts / Open items / Next step). Only Stranger prompt and Schema need new runs. **Command:** `python -m idiolects.run --exp E14`

**T25. Mitigation results (Medium)**

| Task | Condition | Mean success, all cells (%) | Diagonal mean (%) | Off-diagonal mean (%) | Δ\_self (pp) \[95% CI\] | Off-diagonal gain vs Default (pp) \[95% CI\] | KFR (%) | Words (mean) | Extra model calls per instance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 ALF | Default |  |  |  |  | 0 |  |  | 0 |
| T1 ALF | Stranger prompt |  |  |  |  |  |  |  | 0 |
| T1 ALF | Neutral rewrite (P1) |  |  |  |  |  |  |  | 1 |
| T1 ALF | Schema |  |  |  |  |  |  |  | 0 |
| T2 MSQ | Default |  |  |  |  | 0 |  |  | 0 |
| T2 MSQ | Stranger prompt |  |  |  |  |  |  |  | 0 |
| T2 MSQ | Neutral rewrite (P1) |  |  |  |  |  |  |  | 1 |
| T2 MSQ | Schema |  |  |  |  |  |  |  | 0 |
| T3 LME | Default |  |  |  |  | 0 |  |  | 0 |
| T3 LME | Stranger prompt |  |  |  |  |  |  |  | 0 |
| T3 LME | Neutral rewrite (P1) |  |  |  |  |  |  |  | 1 |
| T3 LME | Schema |  |  |  |  |  |  |  | 0 |

### E15 — Model-version drift

**Goal:** test whether upgrading a model degrades memories written by the old version. Two old → new pairs, a 4×4 matrix on 150 test instances per task: Qwen2.5-7B → Qwen3-8B (M1), Mistral-7B-v0.3 → Ministral-8B (M3). **Command:** `python -m idiolects.run --exp E15`

**T26. Version drift (success %, Medium, n = 150)**

| Pair | Writer | Reader | T1 ALF | T2 MSQ | T3 LME |
| --- | --- | --- | --- | --- | --- |
| Qwen | Old (Qwen2.5-7B) | Old (Qwen2.5-7B) |  |  |  |
| Qwen | New (Qwen3-8B) | Old (Qwen2.5-7B) |  |  |  |
| Qwen | Old (Qwen2.5-7B) | New (Qwen3-8B) |  |  |  |
| Qwen | New (Qwen3-8B) | New (Qwen3-8B) |  |  |  |
| Qwen | Upgrade penalty = (old → new) − (new → new), pp \[95% CI\] | — |  |  |  |
| Mistral | Old (Mistral-7B-v0.3) | Old (Mistral-7B-v0.3) |  |  |  |
| Mistral | New (Ministral-8B) | Old (Mistral-7B-v0.3) |  |  |  |
| Mistral | Old (Mistral-7B-v0.3) | New (Ministral-8B) |  |  |  |
| Mistral | New (Ministral-8B) | New (Ministral-8B) |  |  |  |
| Mistral | Upgrade penalty = (old → new) − (new → new), pp \[95% CI\] | — |  |  |  |

### E16 — Robustness

**Goal:** show the main result does not depend on arbitrary choices. Each variant changes one thing from the main setup, on 150 test instances per task. **Command:** `python -m idiolects.run --exp E16 --variant <R2…R8>`

**T27. Δ\_self under variations (pp \[95% CI\], Medium)**

| Variant | What changes | T1 ALF | T2 MSQ | T3 LME | Same sign as main in all 3 tasks (Y/N) |
| --- | --- | --- | --- | --- | --- |
| R1 Main | Reference, copied from T09 |  |  |  | — |
| R2 Source = M2 | Trajectories written by a matrix model (self-trajectory check) |  |  |  |  |
| R3 Sampling | Temperature 0.7, 3 samples per run, averaged |  |  |  |  |
| R4 Writer prompt | A reworded writer instruction |  |  |  |  |
| R5 Reader prompt | A reworded reader instruction |  |  |  |  |
| R6 Reasoning model | X1 = Qwen3-8B with thinking on, added: 7×7 matrix |  |  |  |  |
| R7 Token budget | Budget in each writer's own tokens instead of words |  |  |  |  |
| R8 API model (optional) | One closed model added as 7th writer and reader |  |  |  |  |

### E17 — Authorship framing

**Goal:** rule out that readers do better simply because they believe they wrote the notes. The reader prompt states an author, crossed with the true author. **Command:** `python -m idiolects.run --exp E17`

**T28. Success by stated and true author (%, Medium, n = 150)**

| Task | True author | Stated: "written by you" | Stated: "written by another AI model" | No statement (from E4) | Framing effect, you − another (pp) | p (framing × true author) |
| --- | --- | --- | --- | --- | --- | --- |
| T1 ALF | Self |  |  |  |  |  |
| T1 ALF | Other model |  |  |  |  | — |
| T2 MSQ | Self |  |  |  |  |  |
| T2 MSQ | Other model |  |  |  |  | — |
| T3 LME | Self |  |  |  |  |  |
| T3 LME | Other model |  |  |  |  | — |

### T29 — Research-question scorecard

Fill this table last. When every row has a verdict, the experiment phase is complete.

| Question | Hypothesis | Deciding tables | Test | Result (key numbers) | Verdict (Supported / Not supported / Mixed) |
| --- | --- | --- | --- | --- | --- |
| RQ1 | Diagonal > off-diagonal after writer and reader effects | T09, T10, T11 | β\_self > 0, Holm, ≥ 2 of 3 tasks |  |  |
| RQ2 | Identity matters beyond family | T12 | β\_self − β\_fam > 0 |  |  |
| RQ3a | Δ\_self grows with compression | T13 | self × log2(budget) < 0 |  |  |
| RQ3b | Δ\_self larger for weaker readers | T14 | self × reader\_size < 0 |  |  |
| RQ4a | The writer is identifiable from style | T20 | Accuracy well above 16.7% |  |  |
| RQ4b | Style, not content, carries the effect | T18, T19 | Δ\_self survives KFR control and shrinks after paraphrase |  |  |
| RQ4c | Familiarity mediates the effect | T22, T23 | Proportion mediated > 0 |  |  |
| RQ5 | A cheap intervention removes the penalty | T25 | Off-diagonal gain > 0 with Δ\_self CI covering 0 |  |  |
| Implication: upgrades | New versions read old memories worse | T26 | Upgrade penalty < 0 |  |  |
| Implication: audit | People read agent notes worse than models | T24 | Human − model < 0 |  |  |
| Alternative: belief | Framing does not explain the effect | T28 | Framing × true-author interaction not significant |  |  |
| Robustness | The effect has the same sign under all variants | T27 | Same sign in R2–R7 |  |  |

## 10. Schedule, compute and sign-off

The ARR deadline is 2027-01-05. All 30 tables are due by 2026-12-18, leaving 17 days for writing. This needs about 4 GPUs (40–80 GB each) from Dec 6; every model fits on one GPU. With 2, cut E7, E10, E14, E16 and E17 to 150 instances per task (roughly halves their cost) and log it in the Deviations sheet.

| Work | Start | End |
| --- | --- | --- |
| Setup, E0 pre, E1 instances | 2026-12-01 | 2026-12-03 |
| E2 pilot, E3 bounds, E0 post | 2026-12-04 | 2026-12-05 |
| Pre-registration tag | 2026-12-05 | 2026-12-05 |
| E4 main matrix, E5 probes | 2026-12-06 | 2026-12-09 |
| E7 Tight and Loose budgets | 2026-12-07 | 2026-12-10 |
| E8, E9, E10, E14 controls | 2026-12-09 | 2026-12-13 |
| E11, E12 mechanism | 2026-12-10 | 2026-12-13 |
| E13 human readers | 2026-12-07 | 2026-12-16 |
| E15, E16, E17 | 2026-12-10 | 2026-12-15 |
| T29 scorecard and buffer | 2026-12-16 | 2026-12-18 |
| **All tables complete** | 2026-12-18 | 2026-12-18 |
| Paper writing, submit Jan 5 | 2026-12-19 | 2027-01-05 |

The critical path runs E1 → E2 → E4; everything after E4 runs in parallel on separate GPUs. E13 needs ethics approval by Dec 7. If it is not granted by then, drop E13 from this submission: mark T24 "—", log it, and treat the human-audit point as discussion only.

**Compute estimate (GPU-hours on 40–80 GB GPUs such as A100 or H100)**

These are planning numbers. E2 measures real throughput; update this table from it before E4.

| Experiments | Main cost driver | GPU-hours (estimate) |
| --- | --- | --- |
| E0–E3 | Source runs (Phi-4), pilot, bounds | 15 |
| E4 + E5 | 32,400 reader runs + 32,400 probe calls; T3 memory writing | 55 |
| E7 | Two more budgets: 64,800 reader runs | 95 |
| E10 + E14 | Paraphrase and mitigation matrices: 129,600 reader runs | 150 |
| E8 + E9 | Judge J (gpt-oss-20b) on about 38,000 summaries and 15,000 failed runs | 20 |
| E11 + E12 | ModernBERT fine-tuning; 32,400 log-prob calls | 10 |
| E15–E17 | Drift, robustness, framing (150 instances per task) | 75 |
| Total |  | about 420 (about 4–5 days on 4 GPUs; was 1,150 with the 32–120B models) |

The human budget is 12 annotators × 1.5 hours for E13. The team itself labels about 400 items for the E0, E8 and E9 validation sheets.

**Sign-off checklist**

- [ ] ARR deadline 2027-01-05 confirmed; GPU count confirmed (about 4 GPUs of 40–80 GB from Dec 6, or apply the 150-instance cuts)
- [ ] Model revisions recorded (T00)
- [ ] T00 all Y; T01 shows ≥ 300 test instances per task
- [ ] T03 filled; budgets and n copied into `configs/tasks.yaml`
- [ ] `prereg-v1` tag created and pre-registration uploaded before E4 reading starts
- [ ] Ethics approval for E13 received by Dec 7 (otherwise E13 is dropped and logged)
- [ ] `make_tables` reports 0 empty cells
- [ ] T29 has a verdict in every row
- [ ] Every deviation below has an approval

**Deviations log**

| Date | Experiment | What changed | Why | Tables affected | Approved by |
| --- | --- | --- | --- | --- | --- |
| 2026-12-01 | E0, E8, E9, E13, E16-R8 | Human validation, human readers and the closed API extension are scheduled after the open-weight experiments. Their validation gates remain pending; no human agreement or human outcomes are inferred. | PI explicitly requested completing other experiments first. | T00, T16, T17, T24, T27, T29 | PI instruction in this session, 2026-12-01 |
| 2026-12-01 | E2 | LongMemEval power analysis treats n=500 test as infeasible and additionally evaluates n=440. The configured test size remains 300. | 500 total questions minus 60 disjoint pilot questions leaves at most 440 test questions. | T03 | Feasibility issue recorded before pilot; any final change is recorded at E2 freeze. |
| 2026-12-03 | E0, E2 | Serve M5 and M6 at one vLLM sequence per batch (`--max-num-seqs 1`) in BF16 with a separately identified execution ID (`_maxseq1`). | Default batching yielded 181/200 and 193/200 identical pairs. Fresh serial deployments yielded 199/200 and 200/200 on the same prompts. No M5/M6 pilot rows existed at adoption. | T00, T02, T03 | Implemented under the 2026-12-03 repair request; recorded for PI review. |
| 2026-12-03 | E1, E2 | Rerun all 1,165 official MuSiQue dev candidates with a revised, source-only Phi-4 search prompt (`prompts/source/agent_musique.txt`). Archive the original eligible set and pilot split. | The first source protocol produced 150 usable handoffs. The revised prompt tracks verified intermediate links, discourages repeated searches, and reserves a final answer action under the same model, corpus, 12-action cap, BM25 top-2, and eligibility rules (yielded 152 eligible). | T01, T02, T03 | PI explicitly selected official dev only, one revised source prompt, and a uniform rerun on 2026-12-03. |
| 2026-12-03 | E2 (ALFWorld calibration) | Paired test of one common revised ALFWorld reader action-feedback prompt (`prompts/reader/alfworld_action_feedback.txt`) on all six matrix models (same 60 dev instances, 30-step cap). | M3 Full solved 4/60 at both 30 and 50 steps; M4 solved 7/60 at 30 steps; repeated ineffective actions were frequent. | T00, T02, T03 (isolated calibration evidence only) | PI requested preserving six models and testing a common revised reader prompt on dev, 2026-12-03. |
| 2026-12-05 | E0, E8, E9, E13 (D1) | All human components (E0 judge/fact-checker κ, E8/E9 human validation κ, E13 human readers) remain deferred; no IRB submitted now. | PI confirmed human components stay deferred for this execution pass. | T00, T16, T17, T24, T29 | PI decision D1, 2026-12-05 |
| 2026-12-05 | E1, E4–E17 (T2 MSQ, D2) | Expand MuSiQue-Ans test candidate pool with answerable 3/4-hop questions from official `musique_ans_v1.0_train.jsonl` (5,562 candidates, 0 overlap with dev), processed in fixed seed-13 shuffle order using the same S (Phi-4), same revised S prompt, and identical eligibility + normalized-question deduplication rules (2,995 unique normalized questions in first 3,000 IDs). Keep dev split (60 official dev instances) unchanged; record per-instance `source_split` provenance; build reserve capacity for 400 test instances (92 dev reserved + >=308 train; extra eligible held in reserve in order until pre-registered n is frozen). | Official dev yielded only 152 eligible handoffs (92 left after 60 dev, power 0.224 at n=92), leaving a 208-instance shortfall for n=300 and 308-instance shortfall for n=400. | T01, T04–T29 (T2 MSQ rows) | PI decision D2, 2026-12-05 |
| 2026-12-05 | Operations / Schedule (D3) | No additional GPU compute provisioned; keep idle-GPU pollers (`idle_pool.py`) running across the shared cluster and launch approved queued jobs automatically when GPUs free up (no placeholder occupation). | Shared cluster resource policy confirmed by PI. | Schedule only (no protocol or table definitions changed) | PI decision D3, 2026-12-05 |
| 2026-12-05 | Infrastructure | Snapshotted authoritative server workspace (`/path/to/project`) to `server-snapshot-2026-12-05` (`6dba79a`), synced to local `/path/to/project`, established single local→commit→`push_code.py` workflow (`2e57d88`), and added generic JSON job queue to `idle_pool.py` (`1587330`). | Eliminate local/server code drift and allow queued jobs without hardcoded plan hooks. | None (engineering hygiene) | Coordinator approval, 2026-12-05 |
| 2026-12-05 | E2, E4–E17 (C1) | Fix `Full`-condition prefix rendering in `idiolects/reader.py` from single-line pipe-separated format to multiline `Thought:` / `Action:` / `Observation:` format matching the reader action parser; bump reader prompt/condition version so caches cannot reuse old `Full` outputs; rerun `Full` for affected pilot reader × task cells (dev, n=60). | Single-line `| Action:` rendering caused readers (`M1`, `M3`) to mimic inline actions rejected by `ACTION_RE`, aborting 35/60 `M1 Full` and 10/60 `M3 Full` MSQ runs and producing `M1 Full (28.3%) < None (58.3%)`. | T02, T03, T04–T29 (`Full` / HR rows) | Coordinator decision C1 under PI delegation, 2026-12-05 |
| 2026-12-05 | E1, E2, E4–E17 (T3 LME, C2) | Redesign T3 LongMemEval as Bounded-Haystack LongMemEval-10: 10 chronological sessions per item (all evidence sessions + seeded random distractor sessions from the item's own haystack, preserving original order/dates), 2 writer chunks of 5 sessions, unchanged budgets `{150, 500, 1500}` words and unchanged 60 dev / 300 test item IDs, verified 0% `Full` clipping across all 6 reader tokenizers. | 48-session (~107k-token) histories caused ~70% `Full` context clipping (dropping gold evidence on ~82% of QA items) and 157:1 question-blind compression collapse (~1.8% QA acc, HR -0.11). | T01, T02, T03, T04–T29 (T3 LME rows) | Coordinator decision C2 under PI delegation, 2026-12-05 |
| 2026-12-05 | E2, E4–E17 (All tasks, C3) | Uniform writer length enforcement across all tasks: on over-budget output, allow up to 2 retries with explicit length feedback; accept outputs within `<= budget * 1.10`; only then hard-truncate and flag `truncated=True` (report truncation rate in T02); bump writer version to invalidate old summary caches. | Per-chunk hard truncation at `1.0x` budget with 1 retry truncated 75% of LME Medium summaries and sheared off late-chunk facts. | T02, T03, T04–T29 | Coordinator decision C3 under PI delegation, 2026-12-05 |
| 2026-12-05 | E2, E4–E17 (T3 LME, C4) | Exclude LongMemEval abstention (`_abs`) items from primary GLMM and HR calculations; report `_abs` separately as a secondary analysis. | `_abs` items have inverted monotonicity with note quality (empty/collapsed notes yield 100% abstention accuracy) and drove quasi-complete separation in E2 LME GLMM. | T02, T03, T04–T29 (T3 LME rows) | Coordinator decision C4 under PI delegation, 2026-12-05 |
| 2026-12-05 | E2 (`analysis/power.R`, C5) | Add convergence/singularity guard to `power.R`, cap/flag extreme `sigma_u` and `beta_self`, and report power as `NA` when the GLMM fit is degenerate. | Quasi-complete separation in E2 LME (`sigma_u = 19.91`, `beta_self = +3.48`) produced a spurious `power = 1.00`. | T03 | Coordinator decision C5 under PI delegation, 2026-12-05 |
| 2026-12-05 | E1, E2, E4–E17 (T3 LME, C6) | Anonymize LongMemEval session headers to chronological 1-based index + date (`[Session k \| date]`) with no raw `session_id` in writer, reader, or judge prompts, and fix no-op rolling LME rewrites in `writer.py`. | Raw `session_id` leaked ground-truth `answer_*` evidence prefixes (116 dev, 570 test, plus `_abs`) vs `sharegpt_*`/`ultrachat_*` distractors into writer and Full prompts; local cache audit also showed 66/125 post-initial LME updates returned identical notes. | T01, T02, T03, T04–T29 (T3 LME rows) | Coordinator decision C6 under PI delegation, 2026-12-05 |
| 2026-12-05 | E2–E17 (HR metric, C7) | Compute T03/calibration HR strictly as plan §2 (median over readers); when `Full - None <= 0` for a cell, treat HR as undefined (`NA`, flagged and counted) rather than computing a negative or sign-flipped ratio. | `cells.py` previously took `nanmedian` over all 9 `(w,r)` cells (`1.00` on ALF vs median reader `0.75`), and `metrics.py` accepted negative `Full - None` denominators, flipping HR signs on broken `M1` MSQ bounds. | T03, T04–T29 (HR cells) | Coordinator decision C7 under PI delegation, 2026-12-05 |
| 2026-12-05 | E2 (ALFWorld Mistral diagnostic, C8) | Run a dev-60 ALFWorld A/B test on `M3` and `M4` (Full + one summary condition; `system` prompt folded once into the first user turn vs current `role="system"`) via the idle-GPU queue (~0.3 GPU-h); uniform prompt-placement policy to be decided after results. | Tokenizer inspection revealed both Mistral models relocate `role="system"` into the final user turn immediately before every `Observation:` on steps 2..30, confounding intrinsic planning limits with chat-template distortion. | T02, T03 (diagnostic A/B only until uniform policy decided) | Coordinator decision C8 under PI delegation, 2026-12-05 |
| 2026-12-05 | E1, E2, E4–E17 (T3 LME, C9) | Keep frozen 60 dev / 300 test LongMemEval item IDs unchanged; under C4 (`_abs` excluded from primary analysis), primary LME test analyses use the 282 non-`_abs` test items with power simulated at `n=282` and effective `n` reported; no test top-up. | Clarifies effective primary sample size under C4 without altering the frozen LME split or introducing new test questions. | T01, T03, T04–T29 (T3 LME rows) | Coordinator decision C9 under PI delegation, 2026-12-05 |
| 2026-12-05 | Schedule / E3–E17 (C10) | Adopt Tiered Execution Schedule to meet 2026-12-18 tables deadline: Tier 1 core first (`Pre-E3`, `E3`, `E4`, `E5`-Medium, `E6`, `E8`/`E9`, `E11` on 2080 Ti, `E12`, `E15`), then Tier 2 (`E10`, `E14`, `E7`) at `n=150`, then Tier 3 (`E17`, cheap `E16` variants) opportunistically; defer `E16-R3` (3-sample stochasticity, ~150 GPU-h). | Observed cluster harvest (30–42 GPU-h/day) with M5/M6 `max_num_seqs=1` makes full 1,277 GPU-h schedule infeasible by Dec 18; tiered schedule guarantees all core RQs (RQ1–RQ5, H1–H7) finish on time. | T13–T15, T19, T25, T27, T28 (`n=150` / deferred R3) | Coordinator decision C10 under PI delegation, 2026-12-05 |
| 2026-12-05 | E2 (ALF/MSQ pilot rerun, C11) | Re-run ALFWorld and MuSiQue E2 pilots (`M1/M3/M5`, dev 60, existing budget grid) into a fresh versioned output directory under `c3_v4`, `multiline_v2`, and C7 median-reader HR. | Produce clean calibrated T02/T03 metrics under fixed writer/Full/HR code before finalizing budgets and tagging `prereg-v1`. | T02, T03 | Coordinator decision C11 under PI delegation, 2026-12-05 |
| 2026-12-05 | Infrastructure / `idle_pool.py` (C12) | Enable shared-GPU mode in `idle_pool.py` / `launch_server.py`: prefer fully idle GPUs first, then claim partially free GPUs (`free >= per-model need`, `util < 60%`) with dynamic `--gpu-memory-utilization` leaving ≥2 GiB headroom for co-tenants, keeping the E0 ≥98% determinism gate unchanged and never touching other users' processes. | Many cluster GPUs sit at 20–40 GB free and low util; safely harvesting partially free GPUs increases throughput for E2–E17 without weakening E0 validity. | None (schedule / throughput only) | PI-approved decision C12, 2026-12-05 |
| 2026-12-05 | E1 / T2 MSQ test freeze (C13) | Freeze `data/instances/musique/test.jsonl` at `n = 400` = all 92 remaining dev-eligible + first 308 train-eligible in fixed seed-13 order (`336` 3-hop, `64` 4-hop; `0` dev overlap; SHA-256 `b406e574...`); keep remaining 106 train-eligible as unused ordered reserve (`cafbd474...`). Update `configs/tasks.yaml` `musique.n_test: 400` and retain `self × source_split` sensitivity check. | Achieves ~80% confirmatory power on MuSiQue under D2 with deterministic prefix selection and zero leakage. | T01, T04–T29 (T2 MSQ) | Coordinator decision C13 (TODO-4), 2026-12-05 |
| 2026-12-05 | E2–E17 multi-turn readers (C14) | Adopt `fold_system = True` uniformly for all 6 matrix readers in multi-turn reader/agent calls (system prompt placed once at start of first user turn); writers/judge/S unchanged (single-turn equivalent); bump reader component version enforced by `protocol.guard()`. | C8 dev-60 A/B showed Mistral chat templates relocate `role="system"` before every step observation; folding lifted `M4` ALFWorld from 8.3%/15.0% to 36.7%/38.3% and `M3` summaries from 5.0% to 20.0% with <0.7% parse failure. | T02–T29 (reader runs) | Coordinator decision C14 (TODO-2), 2026-12-05 |
| 2026-12-05 | Infrastructure / SQLite caches (R1) | Enforce per-job / per-(model, task) `IDIOLECTS_CACHE` files on CephFS (no concurrent multi-node SQLite writers; read-only copy/seed before writing) and enforce a CephFS cache writer lock in `idle_pool.py`. | Concurrent multi-node writes to shared `lme10_pilot.sqlite` on CephFS caused SQLite corruption (`database disk image is malformed`). | None (infrastructure safety) | Coordinator rule R1, 2026-12-05 |
| 2026-12-05 | E0, E3–E17 (`M5`/`M6` batching, C15) | Adopt uniform `vllm 0.10.2` + `torch 2.8.0` runtime across all 6 matrix models with `M5` `max_num_seqs=2` (`--workers 2`, `execution_id=..._maxseq2`, 100.0% E0 on A6000) and `M6` `max_num_seqs=4` (`--workers 4`, `execution_id=..._maxseq4`, 99.0% E0 on both L20 & A6000, 98.4% Real-64 on A6000); keep `runtime_bi` archived unused on disk. | A6000 (`sm_86`) gate caught `M5 v0102_seq4` (88.0%) and `bi_seq8` (91.5%) nondeterminism; Option A preserves single-runtime homogeneity across M1–M6 while cutting Tier 1+2 compute by 158.7 GPU-h (`474.5→315.8h`). | T00, E3–E17 schedule/runtime | Coordinator decision C15 (TODO-3), 2026-12-05 |
| 2026-12-06 | E1–E17 (T3 `LongMemEval_Oracle`, C16) | Switch T3 from `LME-10` (`lme10_v3`, archived) to official `LongMemEval_Oracle` (`lme_oracle_v1`): same 60 dev / 300 test frozen IDs (`56`/`282` primary non-`_abs` per C4/C9), exact chronological evidence union (`has_answer ∪ answer_session_ids`) for QA items and 2 seed-13 distractors for `_abs`, anonymized `[Session k \| date]` sorted by `(parsed_dt, orig_idx)`, `sessions_per_chunk=6`, budgets `{100, 300, 800}`w, uniform factual/date/entity cues in `prompts/writer_default_memory.txt` (`c3_v4` unchanged); frozen SHA-256 `dev=68a0b9e2...`, `test=36c814a1...`. | `lme10_v3` E2 pilot passed Full bounds (`28.6–39.3%`) but still failed calibration HR (`0.150 < 0.40`) and `power.R` (`78.6%` all-0 floor, `σ_u=5.76`, `power=NA`) due to 8-session distractor dilution (`Loose < Medium`, 3.05% date survival). `LongMemEval_Oracle` removes distractor dilution (~14:1 compression matching ALF/MSQ) with 0% Full clipping (max `23,187` tok) and 0 raw-ID leaks. | T01–T29 (T3 LME) | Coordinator decision C16, 2026-12-06 |
| 2026-12-06 | E2 / Pre-registration freeze (C17) | Close `TODO-1` and lock all three task budget grids (`ALF {50, 120, 300}`w @ `n_test=300`, `MSQ {40, 100, 250}`w @ `n_test=400`, `LME-Oracle {100, 300, 800}`w @ `n_test=300`/`n_eff=282`); keep `writer_default_agent.txt` natural/unguided (retaining `W=M1` premature-answer self-trust behavior for E8/E9); flip C15 runtime (`M5 max_num_seqs=2` `_maxseq2`, `M6 max_num_seqs=4` `_maxseq4`) across `models.yaml` and `server-runtime.json`; pass E2 gate (`Y`) and freeze `prereg-v1`. | Complete C11 (`28/28`) & C16 (`lme_oracle_v1`) pilots passed all gates (`Full > None` every reader, PF `<0.08%`, Med trunc `0–1.7%`, C5 `power.R` ≥ 0.80 on all 3 tasks: ALF `0.858`, MSQ `0.818`, LME-Oracle `0.864` with median HR `0.683` and dev `Δ_self=+6.25pp`). | T02, T03, E3–E17 | Coordinator decision C17 (TODO-1), 2026-12-06 |
| 2026-12-07 | E4–E17 (`M4`/`M5`/`M6` serving caps, C18/C18b/C18c) | Cap `M5` at `max_num_seqs=1` (`_maxseq1`), `M6` at `max_num_seqs=2` (`_maxseq2`), and `M4` at `max_num_seqs=4` (`_maxseq4`) under single uniform `vllm 0.10.2` + `torch 2.8.0` runtime (applied via queue specs during E4 to keep `prereg-v1` `694ce49` frozen, then formalized in `configs/models.yaml`, `model_runtime.json`, and server `server-runtime.json` post-E4). | Live E0 ≥98% pre-checks during E4 caught `sm_86` A6000 batch-interleaving dips on `M5 seq=2` (`96.5–97.0%` on `22fa3262`), `M6 seq=4` (`97.5%` on `e1330fb1`), and `M4 seq=8` (`97.5%` on `8b716ca2`); conservative caps guarantee ≥98% determinism across all cluster nodes without changing weights or runtime version. | T00, E4–E17 runtime/schedule | Coordinator decisions C18/C18b/C18c, 2026-12-06 / 2026-12-07 |
| 2026-12-07 | E4, E6 (ALFWorld `M4` parse-abort gate & `T12` p-value convention, C19) | Accept ALFWorld parse-abort gate exception on E4 (`5/36` cells at `2.0%–3.7%` vs `<2%` target, exclusively reader `M4`: `W=M2..M6` at 7, 8, 6, 7, 11 / 300; overall ALF `66/10,800 = 0.61%`, symmetric self `2.0%` vs other `2.3–3.7%`; MSQ max `0.2%`, LME `0.0%`), flipping E4 `Gate = Y`; document that `glmm.R` reports two-sided Wald `p` for `T12` `β_self − β_fam` contrast (even under one-sided directional H2 `β_self − β_fam > 0`, closest task ALF has `p = 0.0549`, so H2 is unsupported either way). | Sensitivity refits (`results/E4/alfworld_parse_abort_sensitivity.csv`, all `lme4` converged OK) prove ALFWorld conclusions are invariant: `excl_parse_aborts` (`n=10,734`) `OR=0.9691 [0.8439, 1.1128]`, one-sided `p=0.6720` (vs primary `0.9691`, `p=0.6718`), and `excl_reader_M4` (`n=9,000`) `OR=0.9521 [0.8133, 1.1147]`, `p=0.7290`. | T06, T09, T12 | Coordinator decision C19, 2026-12-07 |
| 2026-12-07 | E15 (`X2`/`X3` serving caps, C20) | Cap E15 drift-pair models `X2` (`Qwen2.5-7B-Instruct`) and `X3` (`Mistral-7B-Instruct-v0.3`) at `max_num_seqs=1`, `--workers 1` in queue specs (same uniform `vllm 0.10.2` + `torch 2.8.0` runtime; no changes to `configs/`/`prompts/` while Tier-1 runs). | Live E0 ≥98% pre-flight (`e15_det_X3` `90.5%`, `e15_det_X2` `94.0%`) failed `<98%` at `max_num_seqs=8` due to batch-interleaving nondeterminism (same pattern as `M5`); serial `max_num_seqs=1` enforces ≥98% determinism before E15 write/read begins. | T26 | Coordinator decision C20, 2026-12-07 |
| 2026-12-07 | E7 (Tier-2 full-test restoration, C21) | Restore `E7` (Tight & Loose budgets) from C10's `n=150` subset back to full pre-registered test splits (`n=300` ALF, `n=400` MSQ, `n=300`/`n_eff=282` LME-Oracle) while keeping `E10` & `E14` at C10 `n=150` and `E17` at its pre-registered `n=150`. | C12 shared-GPU harvesting and C16 `LongMemEval_Oracle` delivered major throughput surplus (all Tier-1 core matrices `E3`–`E6`, `E11`, `E12` completed in <24h), allowing full-power RQ3 budget/reader/subgroup analyses (`T13`–`T15`) well ahead of the 2026-12-18 tables deadline. | T13, T14, T15 | Coordinator decision C21, 2026-12-07 |
| 2026-12-07 | E15 (`X2`/`X3` formalized serving config, C20b) | Formalize `X2` (`max_num_seqs: 1`, `vllm_args: "--no-enable-prefix-caching --generation-config vllm"`, `execution_id=..._maxseq1_nopc_vllmcfg`) and `X3` (`max_num_seqs: 1`, `execution_id=..._maxseq1`) in `configs/models.yaml`, `model_runtime.json`, `server-runtime.json`, `run_pilot_queue.py`, and `tier1_common.py` under standard `vllm 0.10.2` (zero impact on `E4`–`E14`/`E17` since `protocol.guard()` hashes only `writers \| readers \| transforms`). | `X3` passed E0 at `199/200 = 99.5%` under `seq=1`, while `X2` still hit `94.0%` at `seq=1` because `models/X2/generation_config.json` ships `repetition_penalty: 1.05` (the only model among all 12 with non-null `repetition_penalty`) and prefix caching altered FlashAttention reduction order between Pass 1/2; `diag_x2_det` confirmed **`200/200 = 100.0%`** with `--max-num-seqs 1 --no-enable-prefix-caching --generation-config vllm` on standard `vllm 0.10.2`. | T00, T26 | Coordinator decision C20b, 2026-12-07 |
| 2026-12-07 | E10 (`P2` serial determinism cap, C22) | Serve E10 paraphraser `P2` (`granite-3.3-8b-instruct`) at `max_num_seqs=1` (`--workers 1`); disable failed `e10_det_P2_seq8` (`needs_review`) and validate `e10_det_P2_seq1`. | `P2` failed the ≥98% E0 decoding determinism gate at `max_num_seqs=8` across 3 independent nodes (`89.0–91.0%`), whereas `max_num_seqs=1` passed at **`196/200 = 98.0%`** (`results/E0/model_P2_det.json`). | T00, T19 | Coordinator decision C22, 2026-12-07 |
| 2026-12-07 | E8, E9 (`J` 16k retry & bounded fallback, C23/C23b) | Retry `E8` `error_label` and `E9` `supported`/`claims` judge calls at context-capped `max_tokens=16384` (up from `8192`) on `finish_reason=length` or `ValueError`; if persistent unparseable output remains after retry in `E9`, record `None` (`meta.e9_judge_unparseable=True`) subject to a strict `max(5, 1%)` safety cap per `(task, writer)` shard. | Rare long reasoning traces in `gpt-oss-20b` (`reasoning_effort: medium`) exhausted `8192` tokens before emitting the final label/list (`0.13%` persistent incidence across 10,579 E9 records; `3/6,000 = 0.05%` in E4 Medium). | T16, T17, T18 | Coordinator decisions C23/C23b, 2026-12-07 |
| 2026-12-08 | E4–E15, E10 `P2` gate & queue scheduling (C24) | (1) Fix post-run scoring/ops bugs without altering any frozen `prereg-v1` prompt, weight, or primary confirmatory formula: `analyses.E11` `para["transform"]` column indexing & deterministic `GroupKFold` row sort; `analyses.E9` `T17` `primary_lme` (`n=282`) cohort alignment matching `T18`/`C4`; `cells.E10/E14` identical-ID per-task pairing & `enqueue_e14.py --stage score` dry-run/write parity; `glmm.R` E9 `!is.na(kfr) & !is.na(hall)` complete-case alignment plus non-destructive supplemental `E4/crossed_effects_sensitivity.csv` (`+ (1\|iw) + (1\|ir)`) and `E9/kfr_hall_iw_sensitivity.csv` (`+ (1\|iw)`); `tables.py` T07 (`n = 400`) & T08 (`n = 282`) titles; `run_e9_shard.py` per-`exp` `ExitStack` file locks; add `scripts/compute_paper_diagnostics.py`. (2) Do **not** enqueue `E10 para_P2` reader runs (`16,200` calls) because `P2` failed the pre-registered `\|ΔKFR\| ≤ 3.0 pp` gate on completed ALF (`−4.47 pp`, `n=900` pairs, plus `+7.07 pp` HALL; `P1` passed all tasks at `−0.63 / −0.65 / +0.15 pp`). (3) Reorder pending `idle_pool` queue priorities so remaining `E10 para_P1` reads (`66–69`) finish ahead of `E14 schema` (`70–73`), `E7` (`74–77`), and `E14 stranger` (`78–81`). | Dual-model (Gemini + Codex) audit verified `136 passed` unit tests, eliminated the 13h `E4`/`E10` E9 shard lock collision and `M1–M3` `priority=76` starvation behind `E7`, enforced the pre-registered `P2` content gate saving ~10 GPU-h, and generated verified supplementary diagnostics without altering registered confirmatory cells. | T07, T08, T17–T21, T25, supplemental diagnostics | Coordinator decision C24, 2026-12-08 |
| 2026-12-08 | Infrastructure (`schemas.py` / `E7`), Human Reliability Packets, & Exploratory Mechanism Extensions (`E18`, `E16-R6/R2`, `E8` MSQ sens, C25) | (1) Upgrade `schemas.py:io.append` from 8 KiB buffered `open(..., "a")` to unbuffered `os.open(..., O_APPEND)` + `flock` + `os.write` loop; quarantine 1 torn 9,206-byte CephFS line (`15331`) in `results/E7/runs.jsonl` and resume all `e7_read_*` shards without loss. (2) Export blinded 2-annotator human reliability workbooks (`E0` word-count 50 & LME judge 100, `E9` KFR 100, `E8` error taxonomy 100) plus optional 12-annotator `E13` packets and `import_annotations.py`. (3) Execute PI-approved non-destructive follow-up & robustness runs queued strictly behind `E7` (`74–77`): **E18** (`106`-item held-out unused MuSiQue reserve `cafbd474...`, 7 conditions × 6 readers with gold-blind `ctrl_stem_only`, `ctrl_open`, and `ctrl_conjecture` isolating ungrounded final-answer conjectures vs epistemic `Open items` schema; `priority=78–79`), **E16-R6** (`X1 = Qwen3-8B` thinking-on 7×7 at `n=150`, reusing 6×6 E4 block and running 13 new cells; `priority=78/80–81`), **E8 MuSiQue untruncated sensitivity** (`SearchEnv`-replayed full observations/thoughts + C23 16k retry into `results/E8/errors_msq_untruncated.jsonl`, preserving `T16`; `priority=82`), **E16-R2** (`source = M2` self-trajectory check on ALF + 12-shard MSQ at `n=150` with source-independent LME reused from E4; `priority=83–88`), and `scripts/advance_tier2_stages.py` for automated gated stage transitions. | Fixes >8 KiB multi-node CephFS torn appends permanently, delivers ready-to-annotate blinded validation sheets under PI arrangement, and provides direct out-of-sample causal verification of the `E14 schema` MuSiQue discovery (`+2.62 pp` off-diagonal, `M1` `+12.67 pp`, `M1→M1` zero-search `63.3%→1.3%`), reasoning-model & self-trajectory robustness (`T27`), and untruncated `E8` taxonomy sensitivity without touching any frozen `prereg-v1` confirmatory outputs. | T00, T16, T17, T24, T27 (R2, R6), supplemental E18 & E8 sensitivity | PI directive & Coordinator decision C25, 2026-12-08 |
| 2026-12-09 | Post-E14 Cross-Task Protocol Design & Dev-Locked Evaluation (`E19`, C26) | Add non-destructive `E19` benchmark (`configs/e19_prompts/`, `scripts/run_e19_protocol.py`, `scripts/enqueue_e19.py`; keeping `idiolects/prompts/` byte-identical) to design and test a 0-extra-call, identical-budget (`120 / 100 / 300`w C3) cross-task memory/handoff protocol that fixes `E14 Schema`'s `-12.31 pp` LongMemEval collapse (`single-session-assistant -47.2 pp`, `single-session-user -26.6 pp`) and `Goal:` budget waste. Screen candidate protocols (`epistemic_w` writer-only, `epistemic_wr` writer+reader verification contract, and Codex `contract_v1`) strictly on test-disjoint `dev-60` (`6×6` across all 3 tasks) against `default`, lock the winner by pre-declared worst-task + mean paired off-diagonal gain rule (`parse_aborts < 2%`, `truncation <= 3%`, `MSQ > 0`, `LME > 0`, `ALF >= -0.5 pp`), and evaluate the locked protocol once on the paired `n=150` (`143` primary LME) `test` cohort against `E4 Default` and `E14 Schema/Stranger`. | PI selected Route B requiring real, non-regressing cross-task raw performance gains verified without test-set peeking or rhetoric; strict `dev-60` screening -> cryptographic `arm_lock` -> single `test-150` evaluation preserves complete scientific integrity alongside unchanged pre-registered `T25`. | Supplemental `E19` (`results/E19_dev/`, `results/E19_test/`) paired with `T25` | PI directive (Route B) & Coordinator decision C26, 2026-12-09 |

**Implementation records before the pilot (2026-12-01)**

- LongMemEval chunks contain at most six sessions and at most 16,000 tokens under each of the six matrix tokenizers. Oversized sessions are split at turn boundaries, with a character split only for an oversized individual turn. Boundaries use history only, are shared by all writers, and retain all content. The Full bound reserves space for the question, chat template and answer before truncating the oldest history.
- The ALFWorld shared agent prompt now spells out literal command syntax (no terminal punctuation) and the requirement to move to a receptacle before interacting with it. This followed observed invalid actions during source startup, before E1 instances or pilot outputs were frozen. Earlier requests remain in their separate cache keys.
- Source startup uses the pinned Phi-4 weights in FP16 with CPU offload and pipeline parallelism on three idle 2080 Ti GPUs. The model calls record the execution backend. A migration to a large GPU runs fresh checks and regenerates source records under a new backend identifier. Matrix-model deployments are scheduled in BF16 on idle large GPUs.
- R software validation uses isolated synthetic directories and does not populate paper tables. `glmm.R E2` fits the three-model pilot without the unidentifiable family term. E4 retains the specified instance-level primary model and additionally writes an ALFWorld episode/cut random-intercept sensitivity analysis. The fallback TOST on the additive probability-scale self contrast is implemented with the specified ±2 pp bounds.

On 2026-12-02, before any pilot or main-model output, a fourth idle 2080 Ti allowed
the source deployment to switch to TP=2, PP=2 with no CPU offload. Phi-4's pinned
weights, FP16 precision, prompts and decoding settings are unchanged. A new
execution identifier separates its requests and source-episode records from the
earlier deployment. Fresh chat checks passed before source sampling resumed.
