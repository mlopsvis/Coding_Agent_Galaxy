# Problem 4: Results

**Test set:** `refactor_eval.jsonl`, 50 held-out CommitPackFT refactoring commits. They were split off at the commit level before any training data was built, so neither SFT nor GRPO saw them (Problem 1, B.3). The harness, tools, sandbox, 30-step limit and greedy decoding are identical for every system.

**Selected setups**
- **In-context learning (Problem 2):** Qwen3-8B, thinking off, plain task + 5 workflow rules + 1 worked demonstration (`base_icl`).
- **Fine-tuning (Problem 3):** Qwen3-8B + SFT LoRA adapter, plain prompt (`adapter`).
- The plain base model (`base`) and the adapter with the ICL prompt (`adapter_icl`) are included as references.

---

## A. Results

| Metric (50 test tasks) | base | **base_icl** (ICL) | **adapter** (SFT) | adapter_icl |
|---|---|---|---|---|
| Tool-call validity | 1.00 | 1.00 | 1.00 | 1.00 |
| Edit success rate | 0.18 | 0.14 | **0.42** | 0.19 |
| Submit rate | 0.66 | 0.80 | **0.98** | 0.90 |
| Changed & compiles | 0.58 | **0.68** | 0.60 | 0.54 |
| Exact match | 2/50 | 2/50 | 2/50 | 2/50 |
| Mean similarity | 0.821 | 0.841 | **0.843** | 0.815 |
| Similarity gain vs. no-op | −0.022 | −0.002 | **−0.000** | −0.028 |
| Tasks with positive gain | 9 | **15** | **15** | 11 |
| Mean steps | 12.5 | 9.6 | **4.0** | 6.9 |
| Mean wall-clock per task | 16.7 s | 19.7 s | **14.0 s** | 17.1 s |

> **Note on GRPO.** The GRPO stage described in Problem 3 (A.8) is a **future extension**. The code (`train_grpo.py`, `run_grpo.sh`) and its reward are implemented, but the stage was not trained or evaluated within the project's time budget. All results here are for SFT and ICL only.

**Uncertainty.** With 50 tasks, the intervals are wide. These are 95% bootstrap confidence intervals, 5,000 resamples:

| | Estimate | 95% CI |
|---|---|---|
| Similarity gain, `base_icl` | −0.002 | [−0.019, +0.021] |
| Similarity gain, `adapter` | −0.000 | [−0.017, +0.020] |
| Paired difference, `adapter − base_icl` | +0.002 | [−0.012, +0.019] |
| Paired difference, `base_icl − base` | +0.020 | [−0.007, +0.050] |
| Changed & compiles, `base_icl` | 0.68 | [0.54, 0.80] |
| Changed & compiles, `adapter` | 0.60 | [0.46, 0.74] |

`adapter_icl` is the only system whose similarity gain is clearly below zero: −0.028, 95% CI [−0.063, −0.002].

**Did the test results go as expected?** Partly.
- **As expected, the process metrics improved a lot.**
  - Prompting made the base model's behaviour more structured: fewer runs hit the step limit (17 → 10), and it ran a compile check in 37/50 episodes versus 0/50 without the prompt.
  - Fine-tuning went much further: edits apply 2.4× more often than with the base model (0.42 vs. 0.18), 49/50 episodes submit, and the agent needs 3× fewer turns than the base model.
  - That is what both methods were designed to teach: the tool format and the view → edit → submit workflow.
- **Not as expected, edit correctness did not improve.**
  - We expected SFT on about 1,265 commit-derived trajectories to also improve *which* edit is made.
  - Instead, exact match is 2/50 for every system.
  - Every system's similarity gain is at or below zero, so no system's final file is closer to the developer's commit than the untouched original was.
  - The `adapter` vs. `base_icl` difference is not statistically distinguishable from zero.
- **Combining the two methods hurts.** `adapter_icl` is worse than either method alone. The extra rules and demo move the prompt away from the training distribution: they bring back the compile step, but cause more no-op edits and more repeat loops (Section C).

**Is there evidence of overfitting?**
- **To the training set: not in the loss, but yes in the behaviour.**
  - Dev loss kept decreasing to the end of the single epoch (0.1808 → 0.1773 → 0.1767). It stayed below the final training loss of about 0.22, so there is no classic overfitting signal.
  - However, the adapter has memorised the *surface* of the CommitPackFT template. A typical episode is exactly view → one `str_replace` → "The refactoring is complete." → submit, which gives the 4.0 mean steps.
  - The template's habits carried over even when they did not fit the task. The adapter makes one edit and stops even on multi-part commits, and it produces no-op edits (7/50, `new_str` identical to `old_str`).
  - It also dropped the template's compile step entirely (0/50).
  - Every training trajectory derived from CommitPackFT contains only *successful* edits, so the adapter never saw an example of recovering from a failed edit. In 10 of the 11 episodes with a failed edit, it immediately re-sent the identical call. It re-viewed the file in only 2 of those 11 episodes.
  - This is overfitting to the *format* of the synthetic trajectories rather than memorisation of specific commits.
- **To the validation set: limited, but with one known bias.**
  - Prompt and model selection compared only 5 prompt variants and 3 models on 40 validation tasks, so selection bias from the validation set is small compared with the test noise.
  - The validation commits **were in the SFT training mix**, so the adapter's validation scores are optimistic.
  - The test set is the only clean, unseen comparison, and on it the adapter's correctness advantage disappears.
- **Test-set reuse.** As stated in Problem 2, `base` and `base_icl` were run once on the test split as a pipeline sanity check before the validation set existed. No decision was based on those numbers, and they are the same runs reported above.

---

## B. Comparing Approaches

| | ICL (`base_icl`) | SFT (`adapter`) |
|---|---|---|
| Edit correctness (exact, similarity gain) | Same: 2/50, −0.002 | Same: 2/50, −0.000 |
| Leaves a changed, compiling file | **0.68** | 0.60 |
| Edits apply without error | 0.14 | **0.42** |
| Finishes (submits) | 0.80 | **0.98** |
| Steps / time per task | 9.6 / 19.7 s | **4.0 / 14.0 s** |
| Runs a compile check before submitting | **37/50** | 0/50 |
| Prompt length | + rules + demo, re-sent on every call | plain |
| Up-front cost | none | ≈ 2.25 GPU-h SFT + data pipeline |

**Which worked best overall?**
- **The SFT adapter, narrowly, and mainly for efficiency and reliability, not accuracy.**
- At equal correctness, it finishes almost every episode, applies edits far more reliably, and costs about 2.4× fewer model calls and about 30% less wall-clock time per task, with a shorter prompt.
- ICL is slightly better at leaving a compiling, changed file, because the demonstration teaches it to run `py_compile`. That difference is within the confidence interval.
- Neither method is substantially better on the outcome that matters, so the choice depends on the deployment conditions.

**When to deploy which**
- **Choose the fine-tuned adapter when:**
  - volume is high and latency or cost matters, since it needs fewer turns and a shorter prompt;
  - the model is self-hosted, so serving a LoRA adapter on vLLM is free;
  - a human reviews every diff, as in our web UI with accept/reject. Because its edits rarely fail and it always terminates, the reviewer gets a concrete proposal quickly.
- **Choose ICL when:**
  - there is no training budget or GPU;
  - the task, tools or language change often, since editing a prompt is instant while SFT needs new data and retraining;
  - the base model will be upgraded soon, since a prompt transfers and an adapter does not;
  - self-verification matters, since only the ICL setup runs the compile check.
- **Never combine them** in their current form. `adapter_icl` is the worst system.
- **Neither is ready for unattended use.** With 4% exact match and no gain over a no-op, both must stay behind human approval. The next step is improving *what* to edit (GRPO with an outcome reward, reasoning-annotated trajectories, test-based verification), not *how* to call tools.

---

## C. Error Analysis

### C.1 Outcome categories (per task)

| Outcome | base_icl | adapter |
|---|---|---|
| Exact match | 2 | 2 |
| Changed, closer to the commit (gain > 0) | 13 | 13 |
| Changed, no closer (gain = 0) | 1 | 0 |
| Changed, further from the commit (gain < 0) | 18 | 15 |
| Changed but does not compile | 0 | 1 |
| No change, submitted | 9 | 18 |
| No change, hit the 30-step limit | 7 | 1 |

### C.2 Behaviour patterns (from the logged calls)

| Pattern | base_icl | adapter |
|---|---|---|
| Episodes with ≥ 1 failed edit (`old_str` not found) | 13 | 11 |
| … of which re-sent the *identical* failing call | 10 | 10 |
| … of which re-viewed the file after the failure | 10 | 2 |
| Edit attempted before viewing the file | 2 | 3 |
| No-op edit (edit applied, file unchanged) | 2 | 7 |
| Ran `py_compile` before submitting | 37 | 0 |
| Hit the step limit | 10 | 1 |

### C.3 Do the two approaches make similar errors?

**Partly. They fail on the same *kind* of task, but through different mechanisms.**

**Shared errors**
- **Task difficulty overlaps.** Both left the file unchanged on the same 8 tasks.
  - These are mostly vague or large requests, such as "Refactor tests to remove duplicate code", "Simplify the province list API" and "Rename locale field to language".
  - Both moved the file closer to the commit on only 6 shared tasks. Each method has 9 more successes that the other misses, so their successes are largely complementary, not nested.
- **Plausible but different edits.** This is the largest category for both: 18 tasks for ICL and 15 for SFT.
  - Both models make a reasonable-looking change that is not the developer's change, for example a different name, a different subset of lines, or extra reformatting.
  - Part of this reflects the metric: there is one reference per task, so valid alternatives are penalised.
- **Brittle `str_replace` matching.** Both fail when `old_str` must reproduce tabs, trailing whitespace or long multi-line blocks exactly. Both then tend to retry the same string instead of adjusting it.

**Different errors**

| ICL (`base_icl`) | SFT (`adapter`) |
|---|---|
| **Persists too long.** It re-views and re-tries, but often with the same wrong string, until the 30-step limit (10 episodes). | **Gives up too early.** After one edit, or one failed edit, it submits. |
| Verifies with `py_compile`, so it never submitted a broken file. | Never verifies, so 1 broken file was submitted. |
| Rarely edits without viewing. | Occasionally writes a guessed `old_str` without viewing, or emits an over-long call as plain text that is never executed. |
| Occasional imitation of the demo's *size*: a single small edit. | No-op edits (7): it copies the viewed block into both `old_str` and `new_str`. It learned the *format* of an edit without the *content* of a change. |

### C.4 Qualitative examples

**1. SFT succeeds and ICL does nothing.** `68014f6`, "Move NumPy dependency to optional rastertoolz dependency".
- *adapter* (3 steps, **exact match**): view `setup.py` → one `str_replace` that removes `'numpy>=1.8.0'` from `install_requires` and adds it to the `extras_require['rastertoolz']` list → "The refactoring is complete." → submit. This is the training template executed perfectly.
- *base_icl:* viewed the file and submitted with no net change.

**2. ICL succeeds and SFT skips the work.** `a5f3c2c`, "Rename it to Hermes2D GUI".
- *base_icl* (4 steps, **exact match**): view → `str_replace` → `python -m py_compile` → submit. It reproduced the demonstration's workflow one-to-one.
- *adapter* (2 steps, no change): without viewing the file, it wrote one giant `str_replace` whose `old_str` was a *guessed* file header (`import sys\nimport os\nimport numpy as np …`). The call was emitted as plain text, so it was never executed. The adapter then called `submit` anyway.

**3. SFT repeat loop with no recovery.** `d343ba2`, "Move Weapon durability hits to Attack.after()".
- *adapter:* viewed `rules.py`, then sent the **identical** `str_replace` (old: `class WeaponRules: base_events = [ Attack(FRIENDLY_HERO).on(Hit(SELF, 1)) ]`) **27 times**.
- Each call returned "old_str matched 0 times". It never re-viewed the file, then submitted an unchanged file.
- This is a direct consequence of training data that contains only successful edits.

**4. ICL repeat loop that "knows" it is stuck.** `7c0c349`, "Clean up the argument parsing".
- *base_icl:* 29 failed edits, repeatedly prefaced by "Let me try a different approach by focusing on the specific lines … I'll make sure to match the exact string", followed by the *same* non-matching `old_str`. It hit the 30-step limit.
- *adapter:* made one applied edit and submitted (gain −0.019).
- The ICL model's self-talk describes the right fix but does not change its action. The rule "if an edit fails, view again" was followed in words only.

**5. Both fail, differently.** `2352f18`, "Add links to profiles and clean up chart options".
- *adapter* (3 steps): replaced a large block of the chart code in one edit and submitted **without compiling**. The file no longer compiles (gain −0.148).
- *base_icl* (30 steps): tried to collapse a multi-line `pygal.HorizontalStackedBar(...)` call whose continuation lines are **tab-indented**. Its `old_str` never matched the tabs, so it made 25 failed attempts (gain −0.150).

**6. No-op edit (SFT only).** `7417c91`, "Store cleaned phone number for use in SQL extracts".
- *adapter:* view → `str_replace` on the `_compute_mobile_clean` method with `new_str` identical to `old_str`. The tool reported success, the file was unchanged, and the adapter said "The refactoring is complete."
- The model reproduces the *shape* of the training trajectories without deciding on a change.

**7. SFT closer to the intent.** `c39a64c`, "Split user settings test into two tests".
- *adapter:* split `test_settings` into two methods in one edit (**+0.103**, the best single-task gain of the adapter apart from `4a6f768`).
- *base_icl:* made one compiling edit that moved the file away from the commit (−0.179).

### C.5 Takeaways
1. **Both methods solved the "how" problem.** Every tool call parses, and edits apply far more often in SFT.
2. **Neither solved the "what" problem.** Both approaches' remaining errors are about choosing the right change, which neither imitation of a template nor a single demonstration teaches.
3. **The failure modes are complementary.** ICL over-persists and verifies; SFT under-persists and does not verify. That points to concrete fixes:
   - add failed-edit-then-recover and compile-check steps to the SFT trajectories;
   - reject no-op edits in the tool;
   - use an outcome-based reward (the GRPO extension, Problem 3 A.8) to target edit content.
