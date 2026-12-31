# Finding a result

Use the labels and page numbers of the submitted PDF. The full source paths and selectors are in [the source index](index/sources.tsv).

- [1,886 table cells](index/cells.tsv) give generated file, line, column and value. The row heading counts as column 1. [28 manually typeset rows](index/manual_tables.tsv) cover models, analysis plans and navigation.
- [200 numerical checks in prose](index/prose.tsv) give printed values and the fields used to check them. Some entries are repeated in different sections. Source line numbers refer to the manuscript version used for this release.
- [Figure 1](index/figure1.tsv) has 72 entries. [Macros](index/macros.tsv) map to the generated definitions.
- [Record measurements](../results/measurements.tsv) list the original display, stored value, scale, release file, selector and check type. Multiply the value by its scale for display units. An ID such as `R04.L260.1` denotes experiment R04, line 260 of [the record](../results/experiment_record.md), first numeric measurement.
- [Record sources](index/record_sources.tsv) resolve all 2,399 references on the 314 cited record lines. Join on `record_line` and `reference` to find a specific source. Array indexes in brackets start at zero. A selector like `L31` counts lines from one, including any header. Multiple references can support the same measurement.
- Of the 2,275 indexed measurements, 1,732 compare directly with numeric inputs (`numeric`), 59 require a calculation (`derived`), and 484 compare at the cited display precision (`printed`). A printed input does not establish additional digits. The [checker](../replication/check_records.py) implements the conversions, denominators, comparisons and component order.

## Rounding and sensitivity

For Table 41, the open-question upper limit comes from [E9.json](../data/results/dialects_v2/E9.json) at `E18.ctrl_open.vs_stem.em.ci95[1]`. Multiplying by 100 gives 8.6477987421 points, displayed as 8.6 in the text and Tables 40 and 41. In the cell index, filter `record_line_or_exception` for `round once from` to find all 32 updated cells. The original experimental record retains its own precision.

The [prose index](index/prose.tsv) gives both clipping ranges for the guessing-adjusted logit and the 5-word estimates under each range. The [interval output](../results/replication/intervals.json) preserves the unrounded 20-word lower endpoint for the wider range.

## Worked example

Table 10 on page 14 reports 71.8% recall for M1 with character n-grams. In [cells.tsv](index/cells.tsv), select Table 10, row 1, column 2. It points to [the table body](../results/generated/tab-recall.tex) and record line 260. In [measurements.tsv](../results/measurements.tsv), `R04.L260.1` gives 0.718 with scale 100. [T20.csv](../data/results/cells/T20.csv) stores the display at line 31. The first diagonal count in [the pooled matrix](../results/model_summaries.json) is 718 out of 1,000. The same lookup works offline after extraction.

## Tables and figures

The [source index](index/sources.tsv) distinguishes calculated results, record transcriptions, human summaries, protocols and examples. Historical paths outside the referenced lines can refer to the larger working archive. The three manual tables are listed by row in [manual_tables.tsv](index/manual_tables.tsv).

| Result | Page | Topic | Generated input or source |
| --- | ---: | --- | --- |
| Table 1 | 6 | Handoff results | [tab-benchmark.tex](../results/generated/tab-benchmark.tex) |
| Table 2 | 6 | Pre-specified secondary contrasts on the 240 graphs, in points: one link hidden vs. complete note,… | [tab-secondary.tex](../results/generated/tab-secondary.tex) |
| Table 3 | 7 | Self-effects and the directions of the 13 swaps behind them, as numbers of pairs: one writer better… | [tab-direction.tex](../results/generated/tab-direction.tex) |
| Table 4 | 7 | Controlled and free notes on the same 240 graphs | [tab-free.tex](../results/generated/tab-free.tex) |
| Table 5 | 11 | Models | [models.yaml](../code/idiolects/configs/models.yaml) |
| Table 6 | 13 | Each reader's gain from its own note over its partner's, for every cross-family pair | [tab-pairs.tex](../results/generated/tab-pairs.tex) |
| Table 7 | 13 | Self-effects and swap directions by task, oriented so that positive favors self | [tab-direction-task.tex](../results/generated/tab-direction-task.tex) |
| Table 8 | 14 | Six-way writer identification accuracy (%) on a task not used for training | [tab-attribution.tex](../results/generated/tab-attribution.tex) |
| Table 9 | 14 | Writer identification accuracy (%) in five-fold cross-validation over items, including abstention… | [tab-within.tex](../results/generated/tab-within.tex) |
| Table 10 | 14 | Recall by writer (%), training and testing on all tasks together. | [tab-recall.tex](../results/generated/tab-recall.tex) |
| Table 11 | 14 | Accuracy (%) in identifying the original writer after a neutral rewrite, for 2,700 notes per… | [tab-rw-id.tex](../results/generated/tab-rw-id.tex) |
| Table 12 | 15 | Predictability by task, under N | [tab-familiarity.tex](../results/generated/tab-familiarity.tex) |
| Table 13 | 15 | Pooled predictability self-effect (standardized -NLL, under N) under three normalizations. | [tab-units.tex](../results/generated/tab-units.tex) |
| Table 14 | 15 | Success (%) by reader with no note and with the full history. | [tab-reference.tex](../results/generated/tab-reference.tex) |
| Table 15 | 15 | Unadjusted success (%) by type of pairing. | [tab-pairing.tex](../results/generated/tab-pairing.tex) |
| Table 16 | 16 | Decomposition of the 6 × 6 matrices of mean success | [tab-variance.tex](../results/generated/tab-variance.tex) |
| Table 17 | 16 | Mean note length in words, and share of notes cut, over all 6,000 notes written in the main… | [tab-length.tex](../results/generated/tab-length.tex) |
| Table 18 | 16 | State questions, with intervals that resample clusters. | [tab-probe.tex](../results/generated/tab-probe.tex) |
| Table 19 | 16 | ALFWorld success in subsets chosen after seeing the results | [tab-alfsub.tex](../results/generated/tab-alfsub.tex) |
| Table 20 | 17 | Slopes from training tasks to the held-out task on the 26 directed cross-family cells. | [tab-transfer.tex](../results/generated/tab-transfer.tex) |
| Table 21 | 17 | Exploratory self-effects on success (points) under other word limits: 50, 40, and 100 words (tight)… | [tab-budgets.tex](../results/generated/tab-budgets.tex) |
| Table 22 | 17 | Same-family effect on success (points, relative to cross-family pairs), and the difference between… | [tab-family.tex](../results/generated/tab-family.tex) |
| Table 23 | 17 | Key facts kept and claims judged unsupported (%), by writer. | [tab-kfr.tex](../results/generated/tab-kfr.tex) |
| Table 24 | 18 | Self odds ratios after controlling for judged fact retention and unsupported claims (one-sided p… | [tab-content.tex](../results/generated/tab-content.tex) |
| Table 25 | 18 | Self-effect on success (points) under changes to notes, prompts, and histories | [tab-robust.tex](../results/generated/tab-robust.tex) |
| Table 26 | 18 | Change in success relative to the default prompt when writer and reader differ (points) | [tab-robust-gain.tex](../results/generated/tab-robust-gain.tex) |
| Table 27 | 18 | Judged content of neutral rewrites (changes in points) | [tab-gate.tex](../results/generated/tab-gate.tex) |
| Table 28 | 18 | Development results for seven prompts: change in success relative to the default when writer and… | [tab-prompts.tex](../results/generated/tab-prompts.tex) |
| Table 29 | 19 | Self-effects by item group, with item-level intervals and no adjustment for multiplicity | [tab-groups.tex](../results/generated/tab-groups.tex) |
| Table 30 | 19 | Difference between success with a reader's own notes and the additive prediction (points) | [tab-readerself.tex](../results/generated/tab-readerself.tex) |
| Table 31 | 20 | Success on LongMemEval-O (%) by question type and writer, averaged over readers | [tab-qtype.tex](../results/generated/tab-qtype.tex) |
| Table 32 | 20 | New-version readers with notes written by the old or the new version | [tab-upgrade.tex](../results/generated/tab-upgrade.tex) |
| Table 33 | 20 | Effects of model versions on success (points). | [tab-version.tex](../results/generated/tab-version.tex) |
| Table 34 | 20 | Change in the log odds of success per SD of distance between a note and the reader's own style, one… | [tab-style.tex](../results/generated/tab-style.tex) |
| Table 35 | 20 | Classifier-based style distance (logits per SD) and the self odds ratio in the same model. | [tab-distance.tex](../results/generated/tab-distance.tex) |
| Table 36 | 20 | Product-of-coefficients decomposition of the self-effect on success (points), from linear models… | [tab-mediation.tex](../results/generated/tab-mediation.tex) |
| Table 37 | 21 | Main cause of failure according to the LLM judge (% of failures). | [tab-errors.tex](../results/generated/tab-errors.tex) |
| Table 38 | 21 | MuSiQue handoffs with no search action, and notes that state an answer (%) | [tab-answers.tex](../results/generated/tab-answers.tex) |
| Table 39 | 21 | Content experiment on 106 MuSiQue questions (%, all six readers) | [tab-intervene.tex](../results/generated/tab-intervene.tex) |
| Table 40 | 21 | Paired contrasts in the content experiment (points, two-sided Wilcoxon tests over questions,… | [tab-contrasts.tex](../results/generated/tab-contrasts.tex) |
| Table 41 | 22 | Effect of adding a guess or an open question to the same core (points). | [tab-suffix.tex](../results/generated/tab-suffix.tex) |
| Table 42 | 22 | Accuracy (%) by part of the path | [tab-paths.tex](../results/generated/tab-paths.tex) |
| Table 43 | 22 | Endpoint accuracy (%) by reader, and the share of menu choices that each model left tied as a… | [tab-ctrlreader.tex](../results/generated/tab-ctrlreader.tex) |
| Table 44 | 23 | All graph conditions (240 graphs, 34,560 endpoints each) | [tab-arms.tex](../results/generated/tab-arms.tex) |
| Table 45 | 23 | Accuracy (%) on the path with the hidden link, on the other paths of the same notes, and with… | [tab-missing.tex](../results/generated/tab-missing.tex) |
| Table 46 | 23 | Free notes by word limit (1,440 notes each) | [tab-freediag.tex](../results/generated/tab-freediag.tex) |
| Table 47 | 23 | Jaccard similarity of masked character trigrams between note versions, for the same and different… | [tab-similar.tex](../results/generated/tab-similar.tex) |
| Table 48 | 23 | Changed endpoints out of 34,560 when only the label differs. | [tab-switch.tex](../results/generated/tab-switch.tex) |
| Table 49 | 23 | Change in graph accuracy (points) per unit of familiarity estimated on the handoff tasks, over… | [tab-slopes.tex](../results/generated/tab-slopes.tex) |
| Table 50 | 24 | Self-effects (points) among pairs of 50-word free notes by layout, and for controlled notes on the… | [tab-layout.tex](../results/generated/tab-layout.tex) |
| Table 51 | 24 | Free notes (50 words) and controlled notes on the same graphs (points) | [tab-subsets.tex](../results/generated/tab-subsets.tex) |
| Table 52 | 24 | Number of 240 free notes (50 words) per writer with all IDs, and with all edges verified, by layout. | [tab-verify.tex](../results/generated/tab-verify.tex) |
| Table 53 | 24 | Directions of the 13 swaps: one writer better for both readers, each reader better with its own… | [tab-alldirections.tex](../results/generated/tab-alldirections.tex) |
| Table 54 | 24 | Leaving out one model as both writer and reader (points, 50-word free notes). | [tab-deletions.tex](../results/generated/tab-deletions.tex) |
| Table 55 | 24 | Endpoint accuracy (%) by reader with complete notes and hidden links, and with notes labeled as… | [tab-readers.tex](../results/generated/tab-readers.tex) |
| Table 56 | 24 | Complete facts rendered in each model's own notation | [tab-notation.tex](../results/generated/tab-notation.tex) |
| Table 57 | 25 | Self-effects (points) in the notation experiment under other estimates of each model's notation. | [tab-notationsens.tex](../results/generated/tab-notationsens.tex) |
| Table 58 | 25 | Accuracy on direct three-hop questions (160 graphs). | [tab-layouts.tex](../results/generated/tab-layouts.tex) |
| Table 59 | 26 | Layout effects by topic (points). | [tab-ordertopic.tex](../results/generated/tab-ordertopic.tex) |
| Table 60 | 26 | Layout effects by reader, averaged over connectors (points). | [tab-orderreader.tex](../results/generated/tab-orderreader.tex) |
| Table 61 | 26 | Layout effects by connector, averaged over readers (points). | [tab-orderconn.tex](../results/generated/tab-orderconn.tex) |
| Table 62 | 26 | Gain from using each reader's best connector from the notation experiment instead of the shared one… | [tab-connector.tex](../results/generated/tab-connector.tex) |
| Table 63 | 27 | Predictability and accuracy of graph notes under the neutral heading (N) and the reading prefix (R) | [tab-a1.tex](../results/generated/tab-a1.tex) |
| Table 64 | 27 | Prediction and use of the same 974 handoffs under four scoring contexts (653 clusters) | [tab-a2-context.tex](../results/generated/tab-a2-context.tex) |
| Table 65 | 27 | LongMemEval-O under the original judge, a second non-OpenAI judge, and requiring both to mark an… | [tab-a3.tex](../results/generated/tab-a3.tex) |
| Table 66 | 27 | Most predictable writer (lowest mean standardized NLL) for each reader under each scoring context,… | [tab-a2-best.tex](../results/generated/tab-a2-best.tex) |
| Table 67 | 27 | Judge agreement with the final human labels on the weighted sample (95% stratified question… | [tab-a4-judge.tex](../results/generated/tab-a4-judge.tex) |
| Table 68 | 28 | Human-corrected success on LongMemEval-O (all six readers, weighted by sampling stratum, 95%… | [tab-a4-writer.tex](../results/generated/tab-a4-writer.tex) |
| Table 69 | 29 | Writer means over all six readers on the handoff tasks: predictability (-NLL in reader SD, pooled)… | [tab-writers.tex](../results/generated/tab-writers.tex) |
| Table 70 | 30 | Writer policies, selected and evaluated on disjoint items | [tab-policy.tex](../results/generated/tab-policy.tex) |
| Table 71 | 30 | Best writer on the calibration data for each reader (columns) | [tab-picks.tex](../results/generated/tab-picks.tex) |
| Table 72 | 31 | Gains from picking a writer for each reader (points) | [tab-custom.tex](../results/generated/tab-custom.tex) |
| Table 73 | 31 | Cell means, with writers in rows and readers in columns | [mat-alfworld.tex](../results/generated/mat-alfworld.tex), [mat-b50.tex](../results/generated/mat-b50.tex), [mat-explicit.tex](../results/generated/mat-explicit.tex), [mat-longmemeval.tex](../results/generated/mat-longmemeval.tex), [mat-musique.tex](../results/generated/mat-musique.tex), [mat-nll.tex](../results/generated/mat-nll.tex), [mat-succ.tex](../results/generated/mat-succ.tex) |
| Table 74 | 32 | Status of analyses | [prereg_v1.md](../code/docs/prereg_v1.md), [PLAN_D.md](../code/docs/dialects_v2/PLAN_D.md), [ORDER.md](../code/docs/dialects_v2/ORDER.md), [NOTATION.md](../code/docs/dialects_v2/NOTATION.md), [PLAN_v1_frozen.md](PLAN_v1_frozen.md) |
| Table 75 | 32 | Index of appendix sections by question. | [manual_tables.tsv](index/manual_tables.tsv) |
| Figure 1 | 2 | Predictability and use favor different notes | [fig-assign.dat](../results/generated/fig-assign.dat), [fig-mat-nll.dat](../results/generated/fig-mat-nll.dat), [fig-mat-succ.dat](../results/generated/fig-mat-succ.dat), [numbers.tex](../results/generated/numbers.tex) |
| Figure 2 | 6 | Accuracy on direct three-hop questions when the same facts are laid out differently (160 new… | [fig-order.tex](../results/generated/fig-order.tex) |
| Figure 3 | 8 | What lies behind a positive self-effect | [fig-nll-same.dat](../results/generated/fig-nll-same.dat), [fig-nll-self.dat](../results/generated/fig-nll-self.dat), [fig-free-same.dat](../results/generated/fig-free-same.dat), [fig-free-self.dat](../results/generated/fig-free-self.dat) |
| Figure 4 | 11 | Overview of the handoff experiments | [numbers.tex](../results/generated/numbers.tex) |
| Figure 5 | 16 | Free notes by three models for the same graph, under a 50-word limit | [write_M2.json](../data/results/dialects_v2/test-d/write_M2.json), [write_M3.json](../data/results/dialects_v2/test-d/write_M3.json), [write_M5.json](../data/results/dialects_v2/test-d/write_M5.json) |
