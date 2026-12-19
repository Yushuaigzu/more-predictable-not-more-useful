# Supplementary experiment plan (A1-A5)

Version 1, 2026-12-16. Paper deadline: 2027-01-04 (AoE).
Paths below are relative to `/e/0ACL/02/`. "Repo" means `04_代码/idiolects/`. "Results" means `03_实验数据/project/idiolects/results/`.

## 0. Overview

| ID | Question it answers | New model work | Priority |
|---|---|---|---|
| A1 | Do models find their own graph notes more predictable, above all the controlled ones? | 103,680 scorings, no generation | 1, required |
| A3 | Do the LongMemEval-O results survive a second judge? | 13,536 yes/no judgments | 2, required |
| A2 | Does the prediction advantage hold in the context the reader really sees, and when the history is known? | 105,480 scorings, no generation | 3, strongly recommended |
| A4 | Are the judges right, and equally right for every writer? | Two annotators x 300 answers | 4, strongly recommended, starts after A3 |
| A5 | Within one protocol, how do layout and own wording compare, and do they interact? | 46,080 votes + 322,560 one-token answers | 5, optional |

If time runs short, drop A5 first, then A2 context H2. Do not drop A1 or A3.

**Rules for all experiments**

1. **Freeze before running.** Save this file, its SHA-256 and the date. If something must change later, add a dated note and do not edit the old text. In the paper we call this "specified before the new data were collected", not "preregistered". The handoff and graph results were already known, and we will say so.
2. **Report every result**, whatever its direction. Do not add items, or change the test, after seeing an effect.
3. **Work in a copy of the repo and write to a new folder**, for example `results_supp/`. The results folder is frozen and covered by hashes. Two things would damage it:
   - `scripts/smoke_prompt_logprobs.py` overwrites `E12/prompt_logprobs_smoke_*.json`.
   - Adding a judge to `configs/models.yaml` changes a hash that the frozen graph protocol checks.
4. **Same model settings as before:** the six pinned revisions, vLLM 0.10.2, BF16, seed 13, temperature 0, Qwen thinking off, M3 with its native tokenizer, and at most 8, 8, 1, 4, 1, 2 parallel sequences for M1-M6.
5. **Repeat check** for anything that generates text: 50 prompts run twice, at least 49 identical (the bar used before).
6. **Time a small batch first** (500 requests per model) and extrapolate. Earlier logs give only a rough guide: reading the 240 main graphs took up to about 3 hours per model.

**Inputs: use these exact files**

| Input | Location |
|---|---|
| Handoff items (tasks, histories) | `03_实验数据/project/archives/acl02-v1-20261212-8bc86f2/server.zip`, members `idiolects/data/instances/{alfworld,musique,longmemeval}/test.jsonl` |
| Handoff notes | `Results/E4/summaries.jsonl`, rows with `budget = medium` (6,000; 5,892 after dropping abstention questions) |
| Handoff answers and success | `Results/E4/runs.jsonl`; no-note and full-history answers in `Results/E3/runs.jsonl` |
| Old predictability scores | `Results/E12/xsur.jsonl` |
| Graphs, votes, free notes | `Results/dialects_v2/test-d/`: `cases.json`, `choices_M*.json`, `write_M*.json` |

> **Warning.** `03_实验数据/project/idiolects/data/instances/longmemeval/test.jsonl` has the same name but is the **wrong version** (full history, 8-11 chunks per item). The main experiment used the evidence-only version inside `server.zip` (274 answerable items in one chunk, 8 in two). I checked that the three files in `server.zip` match the `instance_hash` in `Results/E4/protocol_*.json`.

SHA-256 of the three correct files:
- alfworld `33b45f945ad8519c56775a627be2c97f8ced69c08fe27ff8c3b023fd6ec88a14`
- musique `b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7`
- longmemeval `36c814a1b52191e3d1aee29768f76d6b393f97132a2f7efccfcabb87d13f6088`

**The self-effect** is always the estimator of the paper (Equation 1): for each item or graph, fit the 6x6 table with writer, reader, same-family and self terms, and take the self coefficient. `dialects_v2/stats.py` does this (`delta`). For predictability we use -NLL, so **positive always means "own note is better"**.

---

## 1. A1: predictability of the graph notes

**Purpose.** The paper says a prediction advantage does not carry over to use. For the controlled graphs we never showed that the advantage exists. A1 measures it on the same notes whose accuracy we already have.

**Materials.** For each of the 240 graphs and 6 writers:
- 1 controlled note, rebuilt with `design.render(case, code)`, where `code` is `rows[i]["style"]["code"]` in `write_M*.json`;
- 5 free notes, `rows[i]["notes"][b]["note"]` for b50, b30, b20, b10, b5.

That is 8,640 notes, each scored by all 6 readers in 2 contexts = 103,680 scorings.

**Contexts**

| | Text before the note | Why |
|---|---|---|
| N, neutral | `NOTES FROM EARLIER WORK ON THIS TASK:\n` | Same as the handoff measure, so directly comparable. **Primary** |
| R, reading prompt | The exact prompt of the main experiment: rules, then `Notes:\n` | What the reader really sees |

For R, build the complete prompt with `routing.prompt(case, "explicit", note, "02", source)`, using the first source ID. The question comes after the note, so it cannot affect the note's probabilities. Check this on 20 notes by changing the question.

**Scoring**
1. Put the text in a single *user* turn of the reader's chat template.
2. Get the log-probability of every prompt token (`LLM.prompt_logprobs`).
3. Keep only tokens that lie entirely inside the note. Drop a token that merges the note with the text before or after it. `idiolects/surprisal.py` does this for a note at the end of the prompt. For context R it must also handle text *after* the note.
4. Save the **token IDs and log-probabilities of the note**, not just the mean. I need them to separate ID tokens (P94) from wording tokens.

**Analysis**
- NLL = mean over note tokens, standardized within each reader, separately for controlled notes and for each free-note limit.
- Always report raw nats per token as well. Controlled notes differ little, and standardizing can make a tiny difference look large.
- **Primary test (one):** self-effect on predictability, controlled notes, context N. Two-sided one-sample t test over the 240 graphs, alpha .05, 95% CI.
- Secondary, reported with intervals and no claim of confirmation:
  - controlled notes in context R;
  - the five free-note limits in both contexts;
  - wording tokens only, and total instead of mean NLL;
  - own model against the same-family model;
  - swap directions over the 13 pairs;
  - by topic, and leaving out one model at a time;
  - whether predictability differences go with accuracy differences on the same graphs;
  - accuracy if each reader gets the note it finds most predictable, against its own note.
- Intervals: 2,000 bootstrap samples of whole graphs within topic.

**Checks before the full run**
- Rescore the 5 notes in each `E12/prompt_logprobs_smoke_M*.json`. The mean absolute difference should be below 0.01 nats per token. If it is larger, stop and find the cause.
- Every controlled note has 60 words and the 12 correct edges (`design.verify_note`).
- Exactly 8,640 rows per reader and context, no missing values.

**How to read the result**

| Primary result | What we write |
|---|---|
| CI entirely above 0 | Controlled wording gives a real prediction advantage, yet accuracy changes by only +0.67 points. The central claim becomes much stronger |
| CI includes 0 | We did not show that voted wording is more familiar. The controlled result only says that this wording has little effect; the separation of prediction and use then rests on the handoffs |
| CI entirely below 0 | As above, and we state that votes do not reflect predictability |

---

## 2. A2: predictability of the handoff notes in other contexts

**Purpose.** We scored notes without any context. Reviewers ask what happens in the real reading context, and when the reader knows the history, as the theory assumes.

**Materials.** The 5,892 primary notes. For H1 and H2, leave out the 8 LongMemEval items with two chunks, because there the final note was written from earlier notes that differ by writer. That leaves 974 items.

| Context | Where the note is | Scorings |
|---|---|---|
| R, reading prompt | Exact reader prompt, *user* turn. ALFWorld and MuSiQue: agent instructions + task + `NOTES FROM EARLIER WORK ON THIS TASK:\n`. LongMemEval: `reader_lme_default.txt` up to the note | 982 x 36 = 35,352 |
| H1, history known | *User* turn: `TASK:\n{task}\n\nWORK SO FAR:\n{history}\n\nNOTES FROM EARLIER WORK ON THIS TASK:\n{note}`. For LongMemEval: `SESSIONS:\n{sessions}\n\nMEMORY NOTES:\n{note}` | 974 x 36 = 35,064 |
| H2, writing context | *Assistant* turn, right after the exact writer prompt | 974 x 36 = 35,064 |

Build the pieces with the repo code:
- R: `reader.agent_system`, `reader._notes_block` and the message order in `reader.read`. The system text is folded into the user turn.
- History: `task.material(inst)` for ALFWorld and MuSiQue, `task.chunks(inst)[0]` for LongMemEval.
- H2: the writer template, **including the last line added by** `writer._format_writer_prompt` ("Length target: <= ... words [c3_v4]."). Then:

```python
# H2 (sketch, not yet run)
prefix = chat_tokens(reader, [{"role": "user", "content": writer_prompt}])  # with generation prompt
tok    = tokenizer(reader)
body   = tok.encode(note, add_special_tokens=False)
lp     = llm.prompt_logprobs(reader, prefix + body)[len(prefix):]
```

> **Trap: H2 favors the writer by construction.** Notes were written greedily, so under H2 a writer's own note is close to its most probable text. A large self-effect there is **not a discovery** and will not be presented as one. H2 is useful for a different question: even where the prediction advantage is as strong as it can be, use does not improve. H1 is the fairer test.

**Analysis** (all exploratory, no pass/fail)
- For each context: self-effect pooled and by task, own against same-family model, swap directions, rank of all-self among 720 assignments, and the most predictable writer for each reader.
- For H1 and H2, recompute context N and success on the same 974 items, so that all contexts are compared on identical items.
- Sensitivity: drop items where any note was shortened or cut (`first_try_ok` false or `truncated` true).
- Success if each reader gets the note it finds most predictable, against its own note. (In context N this is -1.97 points [-3.42, -0.51].)
- Intervals: 2,000 bootstrap samples of clusters (150 games, 229 MuSiQue groups, LongMemEval questions).

**Checks**
- Prompt plus note must fit in 32,768 tokens. Never cut a history silently; list any item that does not fit.
- H2 control: for every writer, its own notes must have a much lower NLL than in context N, and the lowest among the six readers. If not, the writer prompt was rebuilt wrongly.
- Long prompts return one entry per token. The standard client also stores the whole response in its cache, which can reach many gigabytes. For A2, save only the note's tokens.
- If memory runs out, use `--max-num-batched-tokens 1024`, as in the earlier runs, and fewer parallel sequences.

**How to read the result**

| Result | Consequence |
|---|---|
| Self-effect stays positive in R and H1 | Finding 1 holds in realistic contexts |
| It disappears in R or H1 | Finding 1 is limited to notes seen without context, and the abstract must say so |
| Llama stays the most predictable writer | "The most predictable writer is not the most useful" stands |
| Gemma becomes the most predictable in H1 | That claim must be limited to context-free predictability. This would be a major change |

---

## 3. A3: second judge for LongMemEval-O

**Purpose.** All scores come from gpt-oss-20b. LongMemEval-O decides both the writer ranking and one equivalence result.

**Judge.** Proposal: `zai-org/GLM-4-32B-0414`, in BF16 on two 48 GB GPUs.
- Its family is neither OpenAI's nor one of the four panel families. Avoid Qwen, Mistral, Llama and Gemma, and models distilled from them.
- Its smaller sibling, GLM-4-9B, rewrote notes in one side experiment, but those notes are not judged here.
- Confirm the license and pin the revision when downloading. Name it `J2` in the *copied* `models.yaml`.
- Fallback: another strong model outside these families. Decide before seeing any scores.

**What to judge**
- 10,152 main answers (282 questions x 36 cells; 7,999 distinct question-answer pairs, so reuse duplicates);
- 3,384 no-note and full-history answers from E3, so that Table 1 can be given for both judges.

**Prompt.** The same official templates, by question type: `idiolects/prompts/longmemeval_judge.json`. Fill `{question}` from `meta["question"]`, `{answer}` from `gold_answer[0]`, `{response}` from `answer`. Temperature 0. The judge must not see writer, reader or the first judge's label.

**Gate before the full run** (no effect is looked at)
1. 100 questions, not of the preference type, with the gold answer itself as the response: at least 95 "yes".
2. The same 100 with the gold answer of another question of the same type (skip identical answers): at least 95 "no".
3. 200 real answers judged twice: at least 196 identical.
4. Every output starts with yes or no. Retry a failure once, then list it; never guess a label.

If the judge fails, use the fallback. Do not tune the prompt.

**Analysis**
- Agreement and Cohen's kappa, overall and by writer, reader and question type.
- Under each judge, and counting an answer correct only if both agree: success by writer, best writer per reader, Gemma minus Llama, self-effect with 95% CI (bootstrap over questions) and TOST at +-2 points.
- The mixed logistic model refitted with the second judge.
- Pooled handoff results with the second judge's labels.

The original judge stays the pre-specified primary outcome. The second judge is a robustness check, not a replacement.

**How to read the result**

| Result | Consequence |
|---|---|
| Same best writer, TOST passes with both judges | Report as robust |
| Same best writer, TOST fails with the second judge | Keep the ranking. State that the equivalence depends on the judge, and remove it from the abstract. On the 193 short-answer questions the sign already changes (+0.67 by judge, -0.98 by string match), so this is a real possibility |
| Different best writer | Finding 3's comparison of writers must be rewritten |

---

## 4. A4: blind human check

**Purpose.** Measure how accurate the judges are, and whether they favor some writers.

**Sample: 300 answers**, drawn at random with a fixed seed from the 10,152 main answers after A3:

| Stratum | Per writer | Total |
|---|---|---|
| The two judges disagree | 20 | 120 |
| Both say correct | 15 | 90 |
| Both say wrong | 15 | 90 |

Record for each of the 18 cells how many answers it contains (N) and how many were drawn (n). Each answer gets weight N/n. If a disagreement cell has fewer than 20, take all of them and do not refill from elsewhere.

**Annotators.** Two people who read English well and did not build the sample, plus a third to settle disagreements.

**Sheet columns:** `item_id, question_type, question, question_date, gold_answer, response, label, comment`. Random order, different for each annotator. **Never show** writer, reader, judge labels or stratum; keep them in a separate key file.

**Instructions**
1. Label each response `correct` or `incorrect`, using the same criterion as the judge template for that question type (print the six criteria on one page).
2. Extra correct detail is fine. A partial answer is incorrect. "I don't know" is incorrect.
3. Date questions: an off-by-one count of days, weeks or months is accepted, as in the template.
4. Updated facts: the latest value must be given. Mentioning the old value as well is fine.
5. Preference questions: correct if the response uses the user's preference properly; it need not cover every point.
6. Do not look anything up or discuss items. Write a comment if unsure, but always choose a label.

First practice together on 20 *other* answers, agree on the rules, then work alone. Keep both original label sets. The third person settles disagreements, still blind.

**Analysis**
- Kappa between annotators on the original labels, with CI. If it is below 0.80 (the bar set earlier in the project), report it and treat all judge-accuracy numbers as uncertain.
- For each judge, weighted agreement with the final human label, sensitivity and specificity, overall and by writer.
- Human-corrected success rate per writer, and Gemma minus Llama, with a bootstrap over questions within strata.

**What it can and cannot show.** If the judges disagree on roughly 10% of answers and are about 95% right when they agree, the corrected rate per writer has a margin of about +-7 points, and the Gemma-Llama difference about +-10. That is enough to check a 21.6-point gap. It is **far too coarse for the self-effect**, and we will not claim that humans confirmed the equivalence.

**Ethics.** The paper now says "no human participants". Update it, say who annotated and how they were paid (or that they are authors), and check whether your institution requires approval.

---

## 5. A5 (optional): layout x wording source

**Purpose.** The main experiment varied wording with a fixed layout and two-step reading. The ordering experiment varied layout on other graphs with a direct question. A5 varies both on the same graphs under both reading methods.

**Design: 320 new graphs**, 160 per topic. Use `design.worlds` with a new split name and seed **520131**. I checked that these graphs share none with the eight stored graph sets.

| Factor | Levels |
|---|---|
| Wording source | each of the 6 writers, so own and other are fully crossed |
| Layout | *layered*: edges layer by layer, in the stored order, as in the main experiment. *By path*: the three edges of each path together, paths in the order of the first layer |
| Reading | *two-step* (two-hop + one-hop, combined by program) and *direct* three-hop |
| Reader | 6 |

**Procedure**
1. **Votes.** Each model votes for link phrases and separator exactly as before: 24 votes per graph (six rotations x four menus), same tie rule, `phase_b` code. 320 x 6 x 24 = 46,080 votes.
2. **Build the notes.** Render the 12 edge strings with the writer's choices. End **every** edge with its separator, including the last, so that both layouts contain the same strings. The layouts then differ only in order.
3. **Read.** Per graph and reader: 12 notes plus no note and the standard table = 14 materials. Two-step needs 8 questions each, direct needs 4 (one per start). 14 x 12 = 168 answers, x 6 readers x 320 graphs = 322,560. One token, limited to A-D, as before.
4. The order must never depend on the question. Nothing may tell the reader which layout it has.
5. Save the prompt token count of every request. The two layouts *should* have equal counts, but line-break separators may differ. Report how many pairs are unequal, and repeat the analysis without them.

Two-step prompts: `routing.prompt`. Direct prompts: `design.reader` with each of the four starts in turn and the same four options.

**Tests**
- **Primary (one):** layout x self interaction with two-step reading, i.e. the self-effect by path minus the self-effect layered. Two-sided t test over 320 graphs. If not significant, TOST at +-2 points.
- **Secondary, one Holm family of three:** (a) effect of layout on accuracy, two-step; (b) self-effect averaged over layouts, two-step; (c) the same interaction with direct reading. Also report a +-2 TOST for (b).
- Exploratory: each reader separately, by topic, all-steps-correct accuracy, swap directions, untied votes, and the model in which strong readers gain more from good notes.

**Why 320.** In existing data the per-graph self-effect has an SD of 6.0 points (controlled) and 8.1 (free); their difference has 10.0. With an SD of 10, 320 graphs detect an interaction of 1.6 points with 80% power, and pass TOST with about 95% probability if the true interaction is zero. With 240 graphs these become 1.8 points and 85%.

**Quality report:** accuracy with no note should be at most 40%; with the table, 40-95% for two-step. Direct reading may be near chance in the layered condition, as it was before; that is a finding, not a reason to stop.

**How to read the result**

| Result | Meaning |
|---|---|
| Large layout effect, interaction within +-2 | Organization matters, own wording does not, in one protocol. The cleanest support for Section 8 |
| Interaction clearly positive | Own wording helps when the layout is good. Narrow the claim |
| No layout effect with two-step reading | The 33-point gain is specific to direct questions, and Section 8 must say so |

A5 uses voted wording. If A1 shows that voted wording is *not* more predictable, A5 still tests layout, but its interaction says nothing about familiarity.

---

## 6. What to send back

Please keep these names and fields, one JSON object per line (`.jsonl`):

| File | Fields |
|---|---|
| `A1_scores_{reader}.jsonl` | `uid, writer, arm` (explicit, b50 ... b5), `context` (N, R), `reader, note_sha256, token_ids, logprobs` |
| `A2_scores_{reader}.jsonl` | `task, instance_id, writer, context` (R, H1, H2), `reader, note_sha256, prompt_tokens, token_ids, logprobs` |
| `A3_labels.jsonl` | `source` (E4, E3), `instance_id, writer, reader, condition, answer_sha256, label, raw_output` |
| `A3_gate.json` | the four gate results |
| `A4_sample_key.csv`, `A4_annotator_{1,2}.csv`, `A4_final.csv` | as described in Section 4, with `N` and `n` per stratum in the key |
| `A5_cases.json`, `A5_choices_{model}.json`, `A5_read_{reader}.jsonl` | reading rows: `uid, writer, layout, reading` (two_step, direct), `link, source, raw, prompt_tokens, prompt_sha256` |
| `run_info.json` | model revisions, vLLM version, GPU type, start and end times, repeat checks, the SHA-256 of this plan |
| `deviations.md` | anything done differently, with the date and reason. Write "none" if nothing |

Raw outputs matter more than summaries: I will run all statistics from them. Failed or missing rows should be listed, never filled in.

## 7. Schedule

| Dates | Work |
|---|---|
| Dec 17 | Freeze the plan, copy the repo, extract `server.zip`, run the smoke checks |
| Dec 18-19 | A1. Send the results at once |
| Dec 19-21 | A3: gate, then full run. Recruit the annotators for A4 now |
| Dec 20-23 | A2: R first, then H1, then H2 |
| Dec 21-27 | A4 |
| Dec 23-27 | A5, only if A1-A3 are complete |
| **Dec 28** | **Last day for new results to enter this submission** |
| Dec 29 - Jan 2 | Final text, tables, anonymity check |
| Jan 3-4 | Buffer and submission |

Meanwhile I can do the reanalysis and the rewriting that do not depend on A1-A5.

## 8. Decisions needed before freezing

1. Is the GPU server available, with two 48 GB GPUs at once for the second judge?
2. Do you accept GLM-4-32B as that judge?
3. Who are the two annotators and the third person?
4. Run A5 for this submission, or keep it for the author response?
