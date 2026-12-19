# Pre-Registration Package (`prereg-v1` FROZEN) — Machine Idiolects (ACL 2027)

> **STATUS: FROZEN FOR `prereg-v1` RELEASE (ALL 4 PRE-FREEZE DECISIONS RESOLVED: C13, C14, C15, C17).**
> All E0/E1/E2 calibration gates passed (`power >= 0.80` on all 3 tasks: ALF `0.858` @ `n=300`, MSQ `0.818` @ `n=400`, LME-Oracle `0.864` @ `n=300`/`n_eff=282`). All splits, budgets, prompts, and runtimes are locked prior to E3/E4 test runs.

- **Project:** Machine Idiolects (ACL 2027 ARR deadline: 2027-01-05; tables target: 2026-12-18)
- **Authoritative repository:** `/path/to/project` (synced locally at `/path/to/project`)
- **Freeze tag:** `prereg-v1` (annotated git tag applied identically to local & server repositories immediately after verifier pre-tag sign-off and before E3/E4 enqueue)
- **Active protocol component versions:**
  - `full_prefix_version = "multiline_v2"` (`idiolects/reader.py`, Decision C1)
  - `reader_version = "fold_system_v1"` (`fold_system = True` uniformly for all 6 multi-turn matrix readers on `alfworld` and `musique`, Decision C14; single-turn `longmemeval` unaffected and keeps 3-key `component_versions`)
  - `writer_version = "c3_v4"` (`idiolects/writer.py` & `configs/tasks.yaml`, Decisions C3 & C6)
  - `lme_variant = "lme_oracle_v1"` (`idiolects/tasks/longmemeval.py`, Decisions C6, C9, C16; supersedes `lme10_v3`)
  - `paraphrase_version = "c3_para_v1"` (`idiolects/paraphrase.py`, Decision C3 / A5; embedded directly in the paraphrase prompt at `paraphrase.py:73` to bust stale paraphrase caches)
  - `protocol.guard()` and `protocol.validate_complete()` enforce `full_prefix_version`, `writer_version`, `lme_variant` globally plus `reader_version` on multi-turn agent tasks (`protocol.py:20-35`).

---

## 0. Resolved Pre-Freeze Decisions (All Closed Prior to `prereg-v1`)

| ID | Decision | Calibrating Evidence | Status | Final Frozen Value |
| --- | --- | --- | --- | --- |
| **`TODO-1`** | **ALFWorld, MuSiQue & LME-Oracle length budgets** (Tight / Medium / Loose words) | C11 E2 pilot (28/28 done; `1,080` summaries, `3,960` runs; ALF power `0.858` @ `n=300`, MSQ power `0.818` @ `n=400`, PF `<0.08%`, `0%` Med trunc) + C16 `lme_oracle_v1` E2 pilot (`540` summaries, `1,980` runs; LME power `0.864` @ `n=300`/`n_eff=282`, median HR `0.683 [0.493, 0.844]`, dev `Δ_self=+6.25pp`, `1.67%` Med trunc) | *(Resolved — C17)* | **RESOLVED (Decision C17):** Lock **T1 ALF `{50, 120, 300}`w** (`Medium=120w`, `n_test=300`), **T2 MSQ `{40, 100, 250}`w** (`Medium=100w`, `n_test=400`), **T3 LME-Oracle `{100, 300, 800}`w** (`Medium=300w`, `n_test=300`, `n_eff=282`); keep `writer_default_agent.txt` natural/unguided. |
| **`TODO-2`** | **Mistral (`M3`, `M4`) system-role placement policy** | C8 dev-60 ALFWorld A/B (`ab_mistral_sysrole_alfworld_{M3,M4}`: `M4` `8.3%→36.7%` Full, `15.0%→38.3%` sum; `M3` `5.0%→20.0%` sum; PF `<0.7%`) | *(Resolved — C14)* | **RESOLVED (Decision C14):** Adopt `fold_system = True` **uniformly** across all 6 matrix readers in multi-turn reader/agent calls (system prompt placed once at start of first user turn); writers/judge/S unchanged (single-turn equivalent). Enforced via reader component version in `protocol.guard()`. |
| **`TODO-3`** | **`M5` & `M6` serving runtime & batch size** | #50 L20 (`sm_89`) + #116/#122 A6000 (`sm_86`) 200-pair E0 & Real-64 benchmarks | *(Resolved — C15)* | **RESOLVED (Decision C15, Option A):** Keep **single uniform `vllm 0.10.2` + `torch 2.8.0` runtime** across all 6 matrix models (`runtime_bi` unused). **`M5`**: `max_num_seqs=2`, `--workers 2`, `execution_id=..._maxseq2` (**100.0% [200/200] E0 on A6000**, 90.5% parity vs `seq1`, `1.77×` speedup). **`M6`**: `max_num_seqs=4`, `--workers 4`, `execution_id=..._maxseq4` (**99.0% [198/200] E0 on both L20 & A6000**, **98.4% Real-64 on A6000**, `2.69×` speedup). Cuts Tier 1 `207.7→143.3h` and Tier 1+2 `474.5→315.8h` (**saves 158.7 GPU-h**). |
| **`TODO-4`** | **MuSiQue test split size `n` & frozen hash** | D2 train expansion (`E1_musique_train_00..29` → 30/30 shards, 0 gaps, 506 combined reserve) | *(Resolved — C13)* | **RESOLVED (Decision C13):** **`n = 400`** = all 92 remaining dev-eligible (`68` 3-hop, `24` 4-hop) + first 308 train-eligible in fixed seed-13 order (`268` 3-hop, `40` 4-hop); total `336` 3-hop + `64` 4-hop, `0` dev overlap. Frozen `data/instances/musique/test.jsonl` SHA-256: `b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7`. Remaining `106` train-eligible (`90` 3-hop, `16` 4-hop; SHA-256 `cafbd474...`) stay as unused ordered reserve. |

---

## 1. Research Questions & Hypotheses

All hypotheses correspond 1-to-1 to **Table T29 (Scorecard)** in `docs/experimental_plan.md`. **Only RQ1 (H1) is confirmatory**; all other tests are explicitly labeled secondary/exploratory.

| Question | Hypothesis | Deciding Tables | Pre-Registered Test & Decision Rule | Status / Scope |
| --- | --- | --- | --- | --- |
| **RQ1 (Confirmatory)** | **H1 (Self-advantage):** Diagonal cells (`writer = reader`) outperform off-diagonal cells after controlling for writer quality and reader skill. | T09, T10, T11 *(matrices: T05–T08)* | Per-task logistic mixed model (`glmm.R`, Medium budget): one-sided test **`β_self > 0`**, Holm-corrected across T1 ALF, T2 MSQ, T3 LME at `α = 0.05`. **Supported if ≥ 2 of 3 tasks survive Holm.** | **Confirmatory primary** |
| **Equivalence fallback** | **H1-null (Model-agnostic handoffs):** If H1 fails (`Holm p ≥ 0.05`), test whether self-advantage is practically negligible. | T09 | Only after Holm `p ≥ 0.05`, require a **significant TOST equivalence test** on additive probability-scale `Δ_self` within pre-specified bounds **`±2.0 pp`** (otherwise inconclusive). | **Confirmatory fallback** |
| **RQ2** | **H2 (Identity beyond family):** Same-model identity adds advantage beyond shared model family (`Qwen3 8B↔14B`, `Ministral-8B↔Mistral-NeMo-12B`). | T12 | Wald test of contrast **`β_self − β_fam > 0`** in the Medium-budget GLMM. | Secondary |
| **RQ3a** | **H3a (Compression):** Self-advantage increases as length budgets tighten. | T13 | Interaction **`self × log2(budget) < 0`** across Tight / Medium / Loose (E7). | Exploratory (Tier 2) |
| **RQ3b** | **H3b (Reader capacity):** Self-advantage is larger for smaller/weaker readers. | T14 *(cut check: T15)* | Interaction **`self × reader_size < 0`** (Medium); secondary ALFWorld early vs late cut `self × cut` (`T15`). | Exploratory |
| **RQ4a** | **H4a (Stylistic identifiability):** Writers are identifiable from summary text alone. | T20 *(stylometry: T21)* | 6-way attribution accuracy (`char n-gram LR` + `ModernBERT-base`) well above 16.7% chance. | Exploratory (Tier 1) |
| **RQ4b** | **H4b (Style vs content):** Style, not omitted/added factual content, carries the self-advantage. | T18, T19 *(KFR/HALL: T17)* | `Δ_self` survives adding `KFR` (+ `HALL`) covariates (E9) and shrinks after held-out neutral paraphrase `P1`/`P2` (E10, gate: paraphrase KFR within 3 pp of original). | Exploratory (Tier 1/2) |
| **RQ4c** | **H4c (Familiarity mediation):** Reader cross-surprisal (`XSUR`) mediates the self-advantage. | T22, T23 | Product-of-coefficients mediation with 2,000 instance-clustered bootstrap resamples: **proportion mediated > 0**; graded style-distance `d(w, r)` model. | Exploratory (Tier 1) |
| **RQ5** | **H5 (Mitigations):** Cheap interventions (`stranger` prompt, structured `schema` prompt, or `P1` neutral rewrite) remove the cross-model penalty. | T25 | Off-diagonal gain > 0 with `Δ_self` 95% CI covering 0. | Exploratory (Tier 2) |
| **Implication: upgrades** | **H6 (Version drift):** Newer model versions read older-version summaries worse than same-version summaries (`X2→M1`, `X3→M3`). | T26 | Upgrade penalty `< 0` on 4×4 matrix (`X2, M1, X3, M3`, `n=150`). | Exploratory (Tier 1) |
| **Alternative: belief** | **H7 (Authorship framing):** Stated authorship ("written by you" vs "written by another AI model") does not explain `Δ_self`. | T28 | `framing × true_author` interaction not significant (E17). | Exploratory (Tier 3) |
| **Robustness** | **R2–R7:** `Δ_self` preserves sign across source model (`R2`), reworded prompts (`R4`/`R5`), reasoning mode (`R6` `X1`), and token budgets (`R7`). | T27 | Same sign as `R1` across tasks (`R3` deferred per C10; `R8` closed API deferred per 2026-12-01 PI decision). | Exploratory (Tier 3) |
| **Implication: audit** | Human readers (`E13`) & human validation κ (`E0`, `E8`, `E9`). | T24 *(κ cells: T00, T16, T17)* | **DEFERRED per PI decision D1 (2026-12-05)**; cells marked `"—"` for this submission. | Deferred (D1) |

---

## 2. Primary & Secondary Statistical Analyses (Incorporating C4, C5, C7, C9)

### 2.1 Confirmatory GLMM (`idiolects/analysis/glmm.R`)
Fit separately per task on **test-split** Medium-budget reader runs (E4, 6×6 matrix):
$$\operatorname{logit} P(y_{iwr}=1) = \beta_0 + \beta_{\text{self}}\,\mathbb{1}[w=r] + \beta_{\text{fam}}\,\mathbb{1}[\text{fam}(w)=\text{fam}(r),\, w\ne r] + \alpha_w + \gamma_r + u_i, \quad u_i \sim \mathcal{N}(0,\sigma_u^2)$$
- `α_w`, `γ_r`: sum-to-zero fixed effects for writer and reader; `u_i`: instance random intercept.
- Optimizer: `lme4::glmer(..., control=glmerControl(optimizer="bobyqa"))`; fallback to `glmmTMB` on non-convergence (logged in Deviations).
- ALFWorld sensitivity model: additionally fits episode + cut random intercepts (each episode contributes 2 cuts that never cross dev/test).
- MuSiQue sensitivity model (per D2): dedicated post-E4 MuSiQue sensitivity check for `source_split` (`dev` vs `train`) main effect and `self × source_split` interaction (run separately alongside the base `cells.py` `glmm_input.csv` pipeline).
- Reporting: odds ratios with Wald 95% CIs, average marginal effects (pp), Holm-adjusted one-sided `p`-values across T1–T3, plus TOST equivalence fallback (`±2.0 pp`) on probability-scale `Δ_self` when Holm `p ≥ 0.05`.

### 2.2 Matrix Effect-Size Model & Resampling (`idiolects/idiolects/metrics.py`)
- Additive least-squares cell fit (`metrics.cell_fit`) on the 36 cell means estimating `Δ_self`, `Δ_fam`, and per-reader `Δ_self(r)` (in pp).
- 95% CIs via **2,000 instance-clustered bootstrap resamples** (all 36 cells move together per instance).
- Exact permutation test over all `6! = 720` writer–reader matchings on the double-centered residual matrix.

### 2.3 LongMemEval Primary vs Secondary Cohort (Decisions C4 & C9)
- **Primary cohort:** All non-abstention (`!abstention`, i.e., excluding `_abs` suffix items) LongMemEval questions — **`n = 282`** of the 300 frozen test IDs (`n = 56` of 60 dev IDs). Used consistently across primary reader success/GLMM (`glmm.R`), `power.R` (grid `n ∈ {282, 376, 414}`), HR, E4–E17 cell-outcome tables, and E12 mediation (filtering `_abs` *before* z-scoring `XSUR`). Diagnostics outside primary scoring (`E8` failed E4 reader-run error taxonomy, `E11` summary authorship attribution/stylometry) follow their respective run/summary scopes. No test top-up is performed (C9).
- **Secondary cohort:** The 18 test (4 dev) `_abs` abstention items are evaluated and reported separately as a secondary abstention analysis (excluded from primary HR/GLMM because abstention accuracy has inverted monotonicity with note quality and induced quasi-complete separation in E2).

### 2.4 Handoff Retention (HR) Definition (Decision C7)
- Cell HR: $\mathrm{HR}(w, r) = (S(w,r) - S_{\text{None}}(r)) / (S_{\text{Full}}(r) - S_{\text{None}}(r))$.
- Whenever $S_{\text{Full}}(r) - S_{\text{None}}(r) \le 0$ for a reader, HR is **undefined (`NaN` / `NA`)**, explicitly flagged and counted in `hr_diagnostics.json` — never sign-inverted.
- Task-level calibration HR (`T03` / `E2`): computed strictly per plan §2 as the **median over readers** (`metrics.handoff_retention_summary`), not pooled over all `(w, r)` cells. Budget table `T13` (`E7`) reports mean HR across valid cells per task/budget alongside cell-level `HR(w, r)`.

### 2.5 Power Analysis Degenerate-Fit Guards (`idiolects/analysis/power.R`, Decision C5)
- Pilot GLMM fits failing convergence (`conv$opt != 0` or warnings), singular boundary fits, or exceeding `|σ_u|` / `|β_self|` sanity caps are flagged `degenerate = TRUE` and report `power = NA`.
- Simulation iterations that are singular or fail optimizer convergence (`conv$opt != 0`) are excluded/flagged rather than counted toward numeric power.

### 2.6 Writer Length Enforcement & Paraphrase Policy (Decisions C3 & C6)
- Uniform across all tasks and writers (`writer.py:82`, `paraphrase.py:77`): first drafts `≤ 1.10 × budget` words are accepted directly; drafts exceeding `1.10 × budget` trigger up to **2 retries** with explicit length feedback (accepting as soon as a retry is `≤ 1.10 × budget`); only if the final draft still exceeds `1.10 × budget` is it hard-truncated to `budget` (`cut_to`) with `truncated = True` (reported in T02/T05).
- LME rolling-memory no-op guard (`c3_v4`): detects verbatim or truncated-prefix no-op updates across chunks and issues a single-user-message merge retry.
- E10 neutral paraphrase (`c3_para_v1`) applies the identical 2-retry / `1.10×` tolerance / explicit truncation flag policy.

---

## 3. Frozen Datasets, Splits & Provenance Hashes

Global sampling seed: **`seed = 13`** (`idiolects/configs/tasks.yaml`). Dev (pilot) and test splits are strictly disjoint; pilot instances never appear in E3–E17 tables.

### 3.1 Raw Benchmark Sources

| Task | Artifact | Source / Revision | SHA-256 |
| --- | --- | --- | --- |
| **T1 ALF** | `json_2.1.1_json.zip` | `alfworld/alfworld` release `0.2.2` | `25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc` |
| **T1 ALF** | `json_2.1.1_pddl.zip` | `alfworld/alfworld` release `0.2.2` | `913942ebed06659ea0da2f8122512d98bc6add30d84961ca803132d8fbcad585` |
| **T1 ALF** | `json_2.1.3_tw-pddl.zip` | `alfworld/alfworld` release `0.4.2` | `5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf` |
| **T2 MSQ** | `official_data.zip` | Official MuSiQue v1.0 archive | `98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd` |
| **T2 MSQ** | `musique_ans_v1.0_train.jsonl` | Extracted from `official_data.zip` (19,938 rows; 5,562 answerable 3/4-hop, 0 dev overlap) | `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a` |
| **T3 LME** | `longmemeval_s.json` | HF `xiaowu0162/longmemeval-cleaned` rev `98d7416c24c778c2fee6e6f3006e7a073259d48f` (500 records) | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |

### 3.2 Frozen Instance Splits (`idiolects/data/instances/`)

| Task | Split | Count (`n`) | Key Properties | SHA-256 |
| --- | --- | ---: | --- | --- |
| **T1 ALF** | `dev.jsonl` | 60 | Source S (Phi-4), 1,161 episodes (28.1% win), 2 cuts/episode, 0 episode overlap with test | `0a387a9634d1dbc5969a23f7bb75a999be61d5eb6c6dc16e34c879cc5b122a3c` |
| **T1 ALF** | `test.jsonl` | 300 | 150 episodes × 2 cuts (`⌊L/3⌋`, `⌊2L/3⌋`), 100/100 replay verified | `33b45f945ad8519c56775a627be2c97f8ced69c08fe27ff8c3b023fd6ec88a14` |
| **T2 MSQ** | `dev.jsonl` | 60 | Official dev split, revised Phi-4 source prompt (`protocol=183af8fe...`, 152 eligible → 60 dev frozen, 92 dev reserved) | `34cca8dd75a143e103ef364520f23bb3bb908297c876b01b48cd2434ba47479a` |
| **T2 MSQ** | `test.jsonl` | 400 | **Frozen (C13):** all 92 dev-reserved (`68` 3-hop, `24` 4-hop; `source_split="dev"`) + first 308 seed-13 train-eligible (`268` 3-hop, `40` 4-hop; `source_split="train"`, `protocol=183af8fe...`); total `336` 3-hop + `64` 4-hop, `0` dev overlap. Remaining `106` (`90` 3-hop, `16` 4-hop; SHA-256 `cafbd474...`) held as unused ordered reserve. | `b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7` |
| **T3 LME** | `dev.jsonl` | 60 (56 primary + 4 `_abs`) | **LongMemEval_Oracle (`lme_oracle_v1`, C6/C9/C16):** exact chronological union of `has_answer ∪ answer_session_ids` for QA items + 2 seed-13 distractors for `_abs`, anonymized `[Session k \| date]` sorted by `(parsed_dt, orig_idx)`, `sessions_per_chunk=6` (`57` 1-chunk, `3` 2-chunk), `0%` Full clipping across M1–M6 (max `18,674 ≤ 32,640` tok) | `68a0b9e2ecd990731fd96c1714cdf7b8f186b1c6605f30805c2ee4eaea971c12` |
| **T3 LME** | `test.jsonl` | 300 (282 primary + 18 `_abs`) | **LongMemEval_Oracle (`lme_oracle_v1`, C6/C9/C16):** same 300 stratified IDs, 0 dev overlap, exact evidence union (QA) / 2 seed-13 distractors (`_abs`), strict timestamp sort (`31` reversals fixed), `sessions_per_chunk=6` (`292` 1-chunk, `8` 2-chunk), `0%` Full clipping across M1–M6 (max `23,187 ≤ 32,640` tok) | `36c814a1b52191e3d1aee29768f76d6b393f97132a2f7efccfcabb87d13f6088` |

### 3.3 Length Budgets & Reader Prompt Configuration

| Task | Tight (words) | Medium (words) | Loose (words) | Status |
| --- | ---: | ---: | ---: | --- |
| **T1 ALF** | 50 | 120 | 300 | **Frozen (C17):** `n_test=300`, power `0.858`, `0%` Med trunc, `M1` HR `0.500` |
| **T2 MSQ** | 40 | 100 | 250 | **Frozen (C17):** `n_test=400`, power `0.818`, `0%` Med trunc, `writer_default_agent.txt` natural/unguided |
| **T3 LME** | 100 | 300 | 800 | **Frozen (C16/C17):** `lme_oracle_v1`, `n_test=300` (`n_eff=282`), power `0.864`, median HR `0.683`, `1.67%` Med trunc |

- **Agent `Full` prefix rendering:** Multiline `Step i / Thought: / Action: / Observation:` (`multiline_v2`, C1).
- **Reader system-role placement (Decision C14):** **`fold_system = True` uniformly** across all 6 matrix readers in multi-turn reader/agent calls (system text prepended once to the first user turn; identical message layout for every reader). Single-turn writers, judge `J`, and source `S` remain unchanged.

---

## 4. Models, Revisions & Serving Runtimes

All 13 generative LLM configurations (12 distinct weight sets; `X1` shares `M1` weights with `enable_thinking: true`) passed E0 resolution and 5-prompt smoke checks, plus the pinned E11 encoder (`answerdotai/ModernBERT-base`). Generative decoding is fixed at `temperature = 0.0`, `top_p = 1.0`, `seed = 13` (except optional stochastic variant `E16-R3`, deferred per C10).

| ID | Hugging Face ID | Pinned Revision | Family / Size | Role | Max Ctx | Execution ID / Serving Notes |
| --- | --- | --- | --- | --- | ---: | --- |
| **M1** | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Qwen / small | matrix | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` (`enable_thinking: false`) |
| **M2** | `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | Qwen / large | matrix | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` (`enable_thinking: false`) |
| **M3** | `mistralai/Ministral-8B-Instruct-2410` | `2f494a194c5b980dfb9772cb92d26cbb671fce5a` | Mistral / small | matrix | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` (native Tekken tokenizer) |
| **M4** | `mistralai/Mistral-Nemo-Instruct-2407` | `04d8a90549d23fc6bd7f642064003592df51e9b3` | Mistral / large | matrix | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` |
| **M5** | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | Llama / small | matrix | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13_maxseq2` (`max_num_seqs: 2`, C15; 100.0% E0 on A6000) |
| **M6** | `google/gemma-3-12b-it` | `96b6f1eccf38110c56df3a15bffe176da04bfd80` | Gemma / large | matrix | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13_maxseq4` (`max_num_seqs: 4`, C15; 99.0% E0 on L20 & A6000; `--limit-mm-per-prompt '{"image":0}'`) |
| **S** | `microsoft/phi-4` | `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | Phi / — | source only | 16,384 | `vllm-0.10.2_torch-2.8.0_fp16_single_seed13` |
| **J** | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` | gpt-oss / — | judge / KFR / ERR | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` (`reasoning_effort: medium`, `--reasoning-parser openai_gptoss`) |
| **P1** | `zai-org/GLM-4-9B-0414` | `645b8482494e31b6b752272bf7f7f273ef0f3caf` | GLM / — | paraphraser 1 | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` |
| **P2** | `ibm-granite/granite-3.3-8b-instruct` | `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b` | Granite / — | paraphraser 2 | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` |
| **X1** | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Qwen / small | E16-R6 thinking | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` (`enable_thinking: true`) |
| **X2** | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | Qwen / small | E15 drift | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` |
| **X3** | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | Mistral / small | E15 drift | 32,768 | `vllm-0.10.2_torch-2.8.0_bf16_single_seed13` |
| **A1** *(E11)* | `answerdotai/ModernBERT-base` | `8949b909ec900327062f0ebf497f51aef5e6f0c8` | ModernBERT / encoder | E11 attribution (`configs/analysis.yaml`) | 8,192 | PyTorch fine-tuning on 11 GB `2080 Ti` (`seed = 13`) |

---

## 5. Complete Deviations Log (Pre-Registration Freeze)

Reconciled across `docs/experimental_plan.md` §10 and server `Experiment_Tracker.xlsx` (`Deviations` sheet):

| Date | ID / Exp | Change | Justification | Tables Affected | Approval |
| --- | --- | --- | --- | --- | --- |
| 2026-12-01 | E0/E8/E9/E13/E16-R8 | Defer human validation, human readers, and closed API (`X4`) until after open-weight experiments. | Complete open-weight experiments first; no human outcomes inferred. | T00, T16, T17, T24, T27, T29 | PI (2026-12-01) |
| 2026-12-01 | E2 (LME `n=440`) | Treat `n=500` LME test as infeasible; evaluate `n=440` cap. | 500 total questions − 60 dev leaves ≤ 440 test. | T03 | Recorded pre-pilot |
| 2026-12-03 | E0/E2 (`M5`/`M6`) | Serve `M5` and `M6` with `--max-num-seqs 1` in BF16 (`_maxseq1`). | Batched vLLM 0.10.2 yielded 90.5% / 96.5% identical pairs; serial yielded 99.5% / 100%. *(Superseded for E3–E17 by Decision C15 below.)* | T00, T02, T03 | Repair request (2026-12-03) |
| 2026-12-03 | E1/E2 (MSQ prompt) | Rerun all 1,165 official MuSiQue dev candidates with revised source-only Phi-4 search prompt (`prompts/source/agent_musique.txt`). | Improved eligible yield slightly (150→152) with cleaner multi-hop tracking under identical env/criteria. | T01, T02, T03 | PI (2026-12-03) |
| 2026-12-03 | E2 (ALF prompt test) | Paired 6-model dev-60 test of revised ALFWorld reader prompt (30-step cap). | M3/M4 floor diagnostic (`4/60` and `7/60`); isolated calibration evidence only. | T00, T02, T03 | PI (2026-12-03) |
| 2026-12-05 | **D1** (Human/IRB) | All human components (E0/E8/E9 human κ, E13 human readers) remain deferred; no IRB submitted now. | PI confirmed human components stay deferred for this submission. | T00, T16, T17, T24, T29 | PI decision D1 (2026-12-05) |
| 2026-12-05 | **D2** (MSQ train) | Expand MuSiQue test candidate pool with official `musique_ans_v1.0_train.jsonl` 3/4-hop answerable questions (5,562 cands, 0 dev overlap), seed-13 shuffle, same S/prompt/eligibility + normalized-Q dedup; keep 60 dev unchanged; record per-instance `source_split`; build 400-test reserve. | Official dev yielded only 92 post-dev eligible (208 short of 300; power 0.224 at `n=92`). | T01, T04–T29 (T2 MSQ) | PI decision D2 (2026-12-05) |
| 2026-12-05 | **D3** (GPUs) | No additional GPU compute provisioned; keep shared-cluster `idle_pool.py` workers alive (no placeholder occupation). | Shared cluster resource policy confirmed by PI. | Schedule only | PI decision D3 (2026-12-05) |
| 2026-12-05 | Infrastructure | Snapshotted server repo (`6dba79a`), synced local/server (`2e57d88` `push_code.py`), added generic `idle_pool.py` JSON queue (`1587330`..`759f4cb`). | Eliminate local/server drift and support arbitrary approved queued jobs. | None | Coordinator (2026-12-05) |
| 2026-12-05 | **C1** (`Full` layout) | Fix `Full` prefix rendering in `reader.py` to multiline `Thought/Action/Observation` (`multiline_v2`); enforce `component_versions` in `protocol.py`/`run.py`. | Single-line `\| Action:` broke `ACTION_RE`, aborting 35/60 `M1 Full` and 10/60 `M3 Full` MSQ runs (`M1 Full` jumped 28.3%→68.3%). | T02–T29 (`Full`/HR) | Coordinator C1 (2026-12-05) |
| 2026-12-05 | **C2** (LME-10) | Redesign T3 LME as Bounded-Haystack LongMemEval-10 (`lme10_v3`: 10 chronological sessions = all evidence `has_answer ∪ answer_session_ids` + seed-13 distractors, 2×5 chunks, 0% Full clipping across M1–M6, unchanged budgets & 60/300 IDs). | 48-session (~107k-tok) histories caused ~70% Full clipping and 157:1 compression collapse (1.8% QA acc). | T01–T29 (T3 LME) | Coordinator C2 (2026-12-05) |
| 2026-12-05 | **C3** (Writer C3) | Uniform writer & paraphrase length enforcement (`c3_v4` / `c3_para_v1`): up to 2 retries with feedback, `1.10×` tolerance, hard-truncate + `truncated=True` flag only after retries fail. | Per-chunk hard cut at `1.0×` truncated 75% of LME Medium summaries and sheared late facts. | T02–T29 | Coordinator C3 (2026-12-05) |
| 2026-12-05 | **C4** (`_abs` split) | Exclude LME `_abs` abstention items from primary GLMM, HR, and E4–E17 primary tables; report `_abs` separately as secondary analysis. | `_abs` has inverted monotonicity with note quality and caused quasi-complete separation in E2 GLMM. | T02–T29 (T3 LME) | Coordinator C4 (2026-12-05) |
| 2026-12-05 | **C5** (`power.R`) | Add convergence/singularity/`\|β_self\|` guards to `power.R`; report `power = NA` on degenerate fits. | Prevent spurious `power = 1.00` under complete separation (`σ_u = 19.91`). | T03 | Coordinator C5 (2026-12-05) |
| 2026-12-05 | **C6** (LME headers & no-op) | Anonymize LME session headers to `[Session k \| date]` (zero `answer_*` leakage); guard verbatim/truncated-prefix no-op rolling rewrites in `writer.py`. | Raw `session_id` leaked 100% of marked evidence sessions (`answer_*`); 66/125 cached updates were byte-identical no-ops. | T01–T29 (T3 LME) | Coordinator C6 (2026-12-05) |
| 2026-12-05 | **C7** (HR metric) | Compute T03/calibration HR as median over readers (plan §2); mark cells with `Full − None <= 0` as `NA` (flagged & counted). | `cells.py` pooled 9 cells (1.00 vs median reader 0.75) and `metrics.py` inverted HR signs on negative denominators. | T03–T29 (HR) | Coordinator C7 (2026-12-05) |
| 2026-12-05 | **C8** (Mistral A/B) | Run dev-60 ALFWorld A/B on `M3` & `M4` (`separate_system` vs `folded_system`, Full + `summary_M1_medium`). | Mistral templates relocate `role="system"` before every `Observation:` on steps 2..30. | T02, T03 (diagnostic) | Coordinator C8 (2026-12-05) |
| 2026-12-05 | **C9** (LME `n=282`) | Keep frozen 60 dev / 300 test LME IDs unchanged; primary LME test analyses use the 282 non-`_abs` items (`power.R` grid `[282, 376, 414]`, no top-up). | Clarifies effective primary sample size under C4 without altering frozen splits. | T01, T03–T29 (T3 LME) | Coordinator C9 (2026-12-05) |
| 2026-12-05 | **C10** (Tiered plan) | Adopt Tiered Execution Schedule (Tier 1 core → Tier 2 at `n=150` → Tier 3 opportunistic; defer `E16-R3`). | Meet 2026-12-18 tables deadline under observed 30–42 GPU-h/day cluster harvest. | T13–T15, T19, T25, T27, T28 | Coordinator C10 (2026-12-05) |
| 2026-12-05 | **C11** (ALF/MSQ E2 rerun) | Re-run ALFWorld and MuSiQue E2 pilots (`M1/M3/M5`, dev 60, existing budgets) into fresh versioned dir under `c3_v4` + `multiline_v2` + C7 HR. | Obtain clean calibrated T02/T03 metrics before freezing budgets and `prereg-v1`. | T02, T03 | Coordinator C11 (2026-12-05) |
| 2026-12-05 | **C12** (Shared-GPU pool) | Enable shared-GPU mode in `idle_pool.py`/`launch_server.py`: prefer fully idle GPUs, then partially free GPUs (`free >= per-model need`, `util < 60%`) with dynamic `--gpu-memory-utilization` leaving ≥2 GiB tenant headroom; E0 ≥98% gate unchanged. | Harvest partially free cluster GPUs (20–40 GB free) to accelerate E2–E17 without affecting co-tenants or E0 validity. | Schedule only | PI-approved C12 (2026-12-05) |
| 2026-12-05 | **C13** (MSQ `n=400` freeze) | Freeze `data/instances/musique/test.jsonl` at `n = 400` (all 92 dev-eligible + first 308 seed-13 train-eligible; `336` 3-hop, `64` 4-hop; `0` dev overlap; SHA-256 `b406e574...`); hold remaining 106 as unused ordered reserve; update `configs/tasks.yaml` `musique.n_test: 400`; keep `self × source_split` sensitivity check. | Achieves ~80% confirmatory power under D2 with deterministic prefix ordering and zero leakage. | T01, T04–T29 (T2 MSQ) | Coordinator C13 (2026-12-05) |
| 2026-12-05 | **C14** (Uniform `fold_system`) | Adopt `fold_system = True` uniformly for all 6 matrix readers in multi-turn reader/agent calls (system prompt placed once at start of first user turn); writers/judge/S unchanged; enforce new reader component version in `protocol.guard()`. | C8 A/B showed Mistral template system-role distortion; folding lifted `M4` ALFWorld 8.3%/15.0%→36.7%/38.3% and `M3` summaries 5.0%→20.0% (PF <0.7%). | T02–T29 (readers) | Coordinator C14 (2026-12-05) |
| 2026-12-05 | **R1** (SQLite cache isolation) | Require unique per-job / per-(model, task) `IDIOLECTS_CACHE` files on CephFS (read-only seed copy allowed before write) and enforce a CephFS cache writer lock in `idle_pool.py`. | Prevent concurrent multi-node SQLite corruption on shared CephFS (`lme10_pilot.sqlite` incident). | Infrastructure only | Coordinator R1 (2026-12-05) |
| 2026-12-05 | **C15** (`M5`/`M6` batching) | Adopt uniform `vllm 0.10.2` + `torch 2.8.0` runtime with `M5` `max_num_seqs=2` (`_maxseq2`, 100.0% E0 on A6000) and `M6` `max_num_seqs=4` (`_maxseq4`, 99.0% E0 on L20 & A6000, 98.4% Real-64 on A6000); archive `runtime_bi` unused. | A6000 (`sm_86`) gate caught `M5 v0102_seq4` drop (88.0%) & `bi_seq8` drop (91.5%); Option A preserves single uniform runtime across M1–M6 while saving 158.7 GPU-h across Tier 1+2 (`474.5→315.8h`). | T00, E3–E17 runtime/schedule | Coordinator C15 (2026-12-05) |
| 2026-12-06 | **C16** (`LME_Oracle`) | Switch T3 from `LME-10` (`lme10_v3`, archived) to official **`LongMemEval_Oracle`** (`lme_oracle_v1`): same 60 dev / 300 test IDs (`56`/`282` primary non-`_abs`), exact chronological evidence union (`has_answer ∪ answer_session_ids`) for QA and 2 seed-13 distractors for `_abs`, anonymized `[Session k \| date]` sorted by `(parsed_dt, orig_idx)`, `sessions_per_chunk=6`, budgets `{100, 300, 800}`w, uniform factual/date/entity cues in `prompts/writer_default_memory.txt` (`c3_v4` unchanged). | `lme10_v3` E2 passed Full bounds (`28.6–39.3%`) but still failed HR (`0.150 < 0.40`) & `power.R` (`78.6%` all-0 floor, `σ_u=5.76`, `power=NA`) due to 8-session distractor dilution (`Loose < Medium`, 3.05% date survival). Oracle eliminates distractor dilution (~14:1 compression matching ALF/MSQ) with 0% Full clipping (max `23,187` tok). | T01–T29 (T3 LME) | Coordinator C16 (2026-12-06) |
| 2026-12-06 | **C17** (Final budgets & E2 gate) | Lock all three task budget grids (`ALF {50,120,300}`w @ `n=300`, `MSQ {40,100,250}`w @ `n=400`, `LME-Oracle {100,300,800}`w @ `n=300`/`n_eff=282`), keep `writer_default_agent.txt` natural/unguided (do not prompt-patch `W=M1` premature-answer self-trust behavior), flip C15 runtime (`M5=2`/`M6=4`), and close E2 calibration gate (`Y`). | C11 (`28/28`) & C16 (`lme_oracle_v1`) pilots passed all gates: `Full > None` every reader, PF `<0.08%`, Med trunc `0–1.7%`, C5 `power.R` ≥ 0.80 on all 3 tasks (ALF `0.858`, MSQ `0.818`, LME-Oracle `0.864` with median HR `0.683` & dev `Δ_self=+6.25pp`). | T02, T03, E3–E17 | Coordinator C17 (2026-12-06) |

---

## 6. Tiered Execution Schedule (Decision C10)

Target: all core tables complete by **2026-12-18** under observed shared-cluster harvest (30–42 GPU-h/day pre-C12; significantly higher post-C12 shared-GPU mode) and C15 (`M5 seq2`, `M6 seq4`, cutting Tier 1+2 from `474.5 → 315.8 GPU-h`):

1. **Tier 1 — Mandatory Core (run first; ~143.3 GPU-h under C15):**
   - `E3` (Reader bounds `None`/`Full`, 6 readers × 3 tasks × test; generator `scripts/enqueue_e3.py` gated on `prereg-v1`)
   - `E4` (Core 6×6 Medium matrix: ALF `n=300`, MSQ `n=400`, LME `n=300` [282 primary + 18 `_abs`]; generator `scripts/enqueue_e4.py` gated on `prereg-v1` + E3 complete)
   - `E5` (State probes, Medium budget first on ALF + MSQ)
   - `E6` (CPU stats), `E8 + E9` (`J` error taxonomy & KFR), `E11` (ModernBERT on 11 GB `2080 Ti`), `E12` (cross-surprisal `prompt_logprobs` & mediation), `E15` (4×4 version drift, `n=150`)
   - *Fills core paper tables T04–T12, T16–T18, T20–T23, T26.*
2. **Tier 2 — Causal, Mitigation & Budget Controls (`n = 150` per task; ~172.5 GPU-h under C15; Tier 1+2 = ~315.8 GPU-h):**
   - `E10` (Paraphrase `P1`, `P2` — `P1` runs first since it also feeds `E14`), `E14` (`stranger` + `schema` mitigations), `E7` (`Tight` + `Loose` budgets; + `E5` Tight/Loose probes if time permits).
   - *Unlogged contingency (not yet approved; requires a Deviations entry before triggering if behind pace on Dec 13):* `E10` `P1`-only + `E7`/`E14` at `n=100`.
3. **Tier 3 — Framing & Robustness (opportunistic through Dec 18):**
   - `E17` (Authorship framing, `n=150`), then `E16` in ascending cost order: `R6` (`X1` thinking) → `R5` (reader alt) → `R4` (writer alt) → `R7` (token budget) → `R2` (source `M2`).
   - **`E16-R3`** (3-sample stochasticity) deferred per C10; **`E16-R8`** (closed API `X4`) deferred per 2026-12-01 PI decision; **`E13`** (human readers) deferred per D1.

---

## 7. Pre-Tag Release Checklist (Ready for `git tag prereg-v1`)

- [x] `TODO-1` resolved & frozen in `idiolects/configs/tasks.yaml` (Decision C17: ALF `{50, 120, 300}`w, MSQ `{40, 100, 250}`w, LME-Oracle `{100, 300, 800}`w; `writer_default_agent.txt` natural/unguided).
- [x] `TODO-2` resolved & landed (Decision C14: uniform `fold_system = True` for multi-turn matrix readers, `reader_version = "fold_system_v1"`).
- [x] `TODO-3` resolved & flipped in `idiolects/configs/models.yaml`, local `model_runtime.json`, and server `operations/server-runtime.json` (Decision C15: `M5 max_num_seqs=2` `_maxseq2`, `M6 max_num_seqs=4` `_maxseq4`, single uniform `vllm 0.10.2` runtime; flipped post-E2 after C11 + LME-Oracle completed).
- [x] `TODO-4` resolved & frozen (Decision C13: `data/instances/musique/test.jsonl` `n=400`, `92` dev + `308` train, `336` 3-hop + `64` 4-hop, SHA-256 `b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7`, `configs/tasks.yaml` `n_test: 400`).
- [x] `E2` gate passed (`T02`, `T03`, C5 `power.R` ≥ 0.80 across all 3 tasks: ALF `0.858`, MSQ `0.818`, LME-Oracle `0.864`); pre-E3 `E0` automated checks (`T00` model/determinism/replay checks + `E2` parser diagnostic `<0.08%`) all `Y` *(E3 `Full`/`None` parser coverage is verified immediately post-E3 before E4 begins)*.
- [x] Full `pytest -q` passes with 0 failures; local and server repos match (`push_code.py`).
- [ ] Apply annotated tag `git tag -a prereg-v1 -m "Frozen pre-registration before E3/E4"` on local + server immediately upon verifier sign-off and archive `docs/prereg_v1.md` + commit hash to OSF.
