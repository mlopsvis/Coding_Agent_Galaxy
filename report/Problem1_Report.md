# Final Project Report: A Small Agentic Refactoring Model

**Project:** Fine-tuning a compact open model (Qwen3-8B) to perform code refactoring through a tool-using agent loop (view → edit → verify → submit), as a small-scale analogue of frontier coding agents (GPT Codex, Claude). Part 2 of the project (separate report section) builds a web UI on top of the same agent loop.

**Code:** `github.com/mlopsvis/Coding_Agent_Galaxy` (`prepare_data.py`, `train_sft.py`, `agent_eval.py`, `train_grpo.py`)

---

## Problem 1: Selecting a Task and Dataset

### A. Task Description and Motivation

**Task.** Given a Python repository mounted at `/testbed` and a natural-language refactoring request (e.g. *"Refactor /testbed/setup.py: Move NumPy dependency to optional rastertoolz dependency"*), the language model must act as an **agent**: it does not see the file up front, and it cannot answer in free text. Instead it must call tools in a loop:

| Tool | Purpose |
|---|---|
| `str_replace_editor(view)` | Read the file (returned as `cat -n` output) |
| `str_replace_editor(str_replace, old_str, new_str)` | Replace a snippet; `old_str` must match the file **exactly once** |
| `str_replace_editor(create / insert / undo_edit)` | Other file edits |
| `bash(command)` | Run a shell command (e.g. `python -m py_compile file.py`) in a sandbox |
| `submit()` | Declare the task finished |

The episode ends when the model calls `submit` or after 30 turns. The final state of the file is the model's answer.

**Why this task is interesting.**
1. **It is how modern coding assistants actually work.** Products like Codex, Claude Code, Cursor and SWE-agent all operate as tool-calling loops over a repository, not as one-shot code generators. Most open research on code LMs still evaluates single-shot generation (HumanEval-style); the agentic setting is much less studied at small model scales.
2. **Refactoring is a narrow but realistic slice of software engineering.** It is frequent in real commit histories, its intent is usually stated in one line (a commit subject), and its correctness can be checked automatically (the code must still compile and should match the developer's change). This makes it a tractable target for a two-day fine-tuning budget, unlike full issue resolution (SWE-bench), which needs large models and long contexts.
3. **Small models fail at agent loops in characteristic ways** — malformed tool calls, edits whose `old_str` does not match, rewriting whole files, never submitting, looping. These failure modes are measurable and are exactly what fine-tuning should fix, so the task gives a clear signal of what supervised fine-tuning (SFT) can and cannot teach.
4. **Privacy and cost.** A capable 8B model can run on a single GPU on-premise, which matters for companies that cannot send source code to an external API.

**Capabilities required.**
- **Code understanding:** reading a file, locating definitions and their usages, understanding Python semantics well enough to preserve behaviour.
- **Instruction grounding:** mapping a terse, often ambiguous commit subject ("Clean up utils") to concrete edits.
- **Structured output / tool use:** emitting syntactically valid JSON tool calls that match the tool schema, every turn.
- **Exact copying:** `old_str` must reproduce the file text character-for-character, including indentation, without the `cat -n` line-number prefixes.
- **Multi-step planning and state tracking:** deciding the order of edits, remembering what has already been changed, and recovering from tool errors.
- **Verification and termination:** checking the result (compilation) and knowing when to stop, instead of under-editing (submitting early) or over-editing (rewriting the file).
- **Minimality:** changing only what the request requires.

---

### B. Data Description

We combine two public datasets: one teaches the **agent workflow** on real software tasks, the other supplies **refactoring-specific** examples. Both are used only through Hugging Face `datasets`.

#### B.1 Source datasets

| Dataset | What it contains | How we use it |
|---|---|---|
| **SWE-smith trajectories** (`SWE-bench/SWE-smith-trajectories`, `tool` split; Yang et al., 2025) | Complete multi-turn agent runs (SWE-agent with a strong proprietary model) that fix synthetic bugs in real Python repositories, in OpenAI tool-calling format with `bash`, `str_replace_editor`, `submit` | Teaches general agent behaviour: tool-call syntax, viewing before editing, running commands, submitting |
| **CommitPackFT, Python subset** (`bigcode/commitpackft`; Muennighoff et al., 2023, *OctoPack*) | ~56k real GitHub commits with permissive licenses, each with `old_contents`, `new_contents` of one file and the commit `subject`/`message` | Source of refactoring tasks: converted into agent trajectories (training) and held-out tasks (test) |

#### B.2 Filtering

**SWE-smith:** keep only runs where `resolved == True` (the agent actually fixed the bug), normalise the message format, render with the Qwen3 chat template and keep runs of ≤ 16,384 tokens. A random sample of **2,500** runs is kept (seed 42) so that SWE-smith does not completely dominate the refactoring data.

**CommitPackFT** (all must hold):
1. Commit subject matches a refactoring regex:
   `refactor | rename | extract | simplif | clean ?up | restructur | reorganiz | dedup | split…into | move…to` (case-insensitive).
2. `200 < len(old_contents) < 12,000` characters (non-trivial but fits in context).
3. `new_contents` compiles with Python's `compile()`.
4. The diff consists of 1–6 hunks (`difflib` grouped opcodes, 2 lines of context).
5. Every hunk can be expressed as a `str_replace` whose `old_str` occurs **exactly once** in the current file, and applying all hunks in order reproduces `new_contents` exactly.

Commits that pass are shuffled (seed 42). The **first 50** become the test set; the rest become training trajectories (≤ 16,384 tokens).

#### B.3 Splits

| Split | Size | Composition | Purpose |
|---|---|---|---|
| **Train** | **3,689** trajectories | ≈ 2,450 SWE-smith + ≈ 1,240 CommitPackFT refactoring (mixed and shuffled) | LoRA SFT |
| **Dev** | **76** trajectories | Random 2% of the same mix (`train_test_split(test_size=0.02, seed=42)`) | `eval_loss` during training (every 50 steps) |
| **Test** | **50** refactoring tasks | First 50 filtered CommitPackFT commits; never converted into trajectories or seen in training | Agentic evaluation (Section E) |

Total: 3,765 SFT examples + 50 test tasks (> 1,500 required).

**How the splits were chosen.**
- The **test set is separated at the commit level before any training data is built**, so no test commit (and no trajectory derived from it) appears in training. The GRPO stage (Section E.5) additionally excludes these 50 commit hashes explicitly.
- The **dev set is an in-distribution random split**; it tracks whether the model is learning the trajectory format without overfitting.
- The test set is small (50) because each test item is a full agent episode (up to 30 model calls plus sandboxed execution), and we evaluate 4–5 model/prompt variants; 50 tasks × 5 variants = 250 episodes keeps evaluation within the compute budget. We acknowledge the resulting statistical uncertainty (±~7 percentage points standard error at p ≈ 0.5).

#### B.4 Example (one test item from `refactor_eval.jsonl`)

```json
{
  "commit": "68014f6e907df3711f14bae7e949a47081f5a0d0",
  "new_file": "setup.py",
  "subject": "Move NumPy dependency to optional rastertoolz dependency",
  "old_contents": "...\n    install_requires=[\n        'gdal>=1.8.0',\n        'numpy>=1.8.0',\n        'pandas>=0.13.1',\n        'psycopg2>=2.5',\n\n    ],\n    extras_require={\n        'rastertoolz': ['rasterio>=0.12', 'rasterstats>=0.4',\n                        'shapely>=1.3.2']\n    }\n)\n",
  "new_contents": "...\n    install_requires=[\n        'gdal>=1.8.0',\n        'pandas>=0.13.1',\n        'psycopg2>=2.5',\n\n    ],\n    extras_require={\n        'rastertoolz': ['numpy>=1.8.0', 'rasterio>=0.12', 'rasterstats>=0.4',\n                        'shapely>=1.3.2']\n    }\n)\n",
  "lang": "Python", "license": "bsd-3-clause", "repos": "SANDAG/spandex,UDST/spandex"
}
```
(`old_contents`/`new_contents` abbreviated; the full file is 39 lines.) The intended change is two edits: remove `numpy` from `install_requires` and add it to the `rastertoolz` extra.

---

### C. Ethical Considerations

**Bias from data collection.**
- *Language and ecosystem bias:* only Python, only GitHub, only English commit messages. The model will be weaker on other languages, on non-English codebases and on proprietary coding styles.
- *Selection bias from our filters:* the regex keeps commits whose authors *called* them refactorings; real refactorings with uninformative subjects ("wip", "fix") are excluded, and some matched commits also change behaviour. Our "≤ 6 hunks, unique `old_str`" filter favours small, local changes, so the model is under-exposed to large cross-file refactorings.
- *Teacher bias:* SWE-smith trajectories were produced by a proprietary frontier model. Our model inherits that model's habits (and possibly errors); the training data contains only *successful* runs, so the model sees few examples of recovering from mistakes.
- *Label noise:* a single historical commit is treated as ground truth, although many correct refactorings exist. This biases evaluation against valid alternative solutions (see E).

**Sensitive information.** Commit data contains real developer names, e-mail addresses and URLs inside code (the example above contains `author_email='...@synthicity.com'`). A fine-tuned model can memorise and reproduce such strings. We did not scrub PII; mitigations are that the data is already public, the model is not released publicly, and outputs are restricted to editing user-supplied files. A production version should apply PII filtering (e.g. e-mail/key regexes) to training data and outputs. Secrets (API keys) can also appear in public commits; the same mitigation applies.

**Licensing.** CommitPackFT includes only permissively licensed repositories (MIT, BSD, Apache, …) and records the license per example; SWE-smith is released for research use. Generated code may still resemble licensed training code; users should treat outputs like any third-party contribution.

**Risks of an autonomous coding agent.**
- *Executing model-generated commands* can damage the host or leak data. Our evaluation runs every `bash` call in a Docker container with no network, 1 GB memory, 1 CPU, a process limit, a non-root user and a 60 s timeout; file paths outside `/testbed` are rejected. The web UI (Part 2) adds human approval of diffs before changes are applied.
- *Silent behaviour changes:* a refactoring that compiles can still change behaviour. Over-reliance on the agent without tests or code review could introduce bugs into production software. We report compilation and similarity, not semantic equivalence, and state this limitation.
- *Dual use:* a coding agent can help write malicious code. Our model is a small, task-specific refactoring assistant and is far less capable than publicly available frontier systems, so the marginal risk is low.
- *Labour and skills:* automating routine refactoring could reduce opportunities for junior developers to learn; we position the tool as an assistant with a human in the loop.

**Environmental cost.** Training used one A100-80GB Spot GPU for a few hours (LoRA updates ~1% of parameters), far less than full fine-tuning or pre-training.

**Contamination.** Qwen3 was pre-trained on public GitHub data, so test commits may have been seen during pre-training. This affects base and fine-tuned models equally, so the *comparison* between them remains meaningful, but absolute scores may be optimistic.

---

### D. Formulation of Training Data

**Task type.** Conditional **generation** of a multi-turn conversation with structured tool calls (causal language modelling). At inference the model generates one assistant turn at a time; the environment executes the tool call and appends the result; this repeats until `submit`.

**Model and method.** Qwen3-8B, **LoRA SFT** (rank 32, α = 64, dropout 0, all attention and MLP projections; ≈ 87M trainable parameters ≈ 1.06%). Unsloth + TRL `SFTTrainer`, bf16, max length 16,384 tokens, batch size 1 × gradient accumulation 16, 1 epoch (239 optimizer steps), learning rate 1e-4 with cosine schedule and 3% warm-up, seed 42.

**Inputs and targets.** Each example is a full trajectory rendered with Qwen3's chat template, *including the tool schemas* (`tools=[bash, str_replace_editor, submit]`), so the model sees the same prompt format at training and inference time:

- **Input (context, loss-masked):** the system prompt (tool definitions + *"You are a helpful assistant that can interact with a computer to solve tasks."*), the user task, and every tool result (Qwen3 wraps tool results in `user` turns with `<tool_response>` tags).
- **Target (loss computed):** every **assistant** turn — the short text and the `<tool_call>{json}</tool_call>` block. Implemented with Unsloth's `train_on_responses_only` (instruction marker `<|im_start|>user\n`, response marker `<|im_start|>assistant\n`). The model is therefore trained only to produce actions, never to predict file contents or tool outputs.

**Preprocessing.**
1. *SWE-smith:* parse `messages` JSON; flatten list-type contents to text; parse tool-call `arguments` from string to dict (drop the run if any are malformed JSON); render with the chat template; count tokens; filter and sample (B.2).
2. *CommitPackFT → synthetic agent trajectories* (`commit_traj` in `prepare_data.py`):
   1. `view` call → tool result is `cat -n` of `old_contents` (exact format of the real editor tool).
   2. One `str_replace` call per diff hunk (`difflib.SequenceMatcher(...).get_grouped_opcodes(n=2)`): `old_str` = old hunk lines including 2 lines of context, `new_str` = new hunk lines. We verify each `old_str` is unique in the current file and that applying all edits yields exactly `new_contents`; otherwise the commit is dropped.
   3. `bash("python -m py_compile <file>")` → success message.
   4. `submit()`.
3. Mix both sources, shuffle, split train/dev (B.3), save with `datasets.save_to_disk`.

**Example input/target pair.** Built from the commit in B.4 (shown for illustration; in the actual split this commit is a *test* item, and training items have exactly the same structure). The diff has two hunks, so there are two `str_replace` calls. Rendered text, abbreviated; **bold = context (no loss)**, *plain code blocks after `assistant` = targets (loss)*:

**[system]** — tool JSON schemas for `bash`, `str_replace_editor`, `submit` + *"You are a helpful assistant that can interact with a computer to solve tasks."*

**[user]**
```
<uploaded_files>
/testbed
</uploaded_files>
I've uploaded a python code repository in the directory /testbed. Refactor /testbed/setup.py: Move NumPy dependency to optional rastertoolz dependency
Make minimal changes and preserve behavior.
```

**[assistant] → target**
```
Let me look at the file first.
<tool_call>
{"name": "str_replace_editor", "arguments": {"command": "view", "path": "/testbed/setup.py"}}
</tool_call>
```

**[tool result]**
```
Here's the result of running `cat -n` on /testbed/setup.py:
     1	import os.path
   ...
    28	    install_requires=[
    29	        'gdal>=1.8.0',
    30	        'numpy>=1.8.0',
    31	        'pandas>=0.13.1',
   ...
    36	        'rastertoolz': ['rasterio>=0.12', 'rasterstats>=0.4',
   ...
```

**[assistant] → target**
```
<tool_call>
{"name": "str_replace_editor", "arguments": {"command": "str_replace", "path": "/testbed/setup.py",
 "old_str": "    install_requires=[\n        'gdal>=1.8.0',\n        'numpy>=1.8.0',\n        'pandas>=0.13.1',\n        'psycopg2>=2.5',\n",
 "new_str": "    install_requires=[\n        'gdal>=1.8.0',\n        'pandas>=0.13.1',\n        'psycopg2>=2.5',\n"}}
</tool_call>
```

**[tool result]** `The file /testbed/setup.py has been edited.`

**[assistant] → target**
```
<tool_call>
{"name": "str_replace_editor", "arguments": {"command": "str_replace", "path": "/testbed/setup.py",
 "old_str": "    ],\n    extras_require={\n        'rastertoolz': ['rasterio>=0.12', 'rasterstats>=0.4',\n                        'shapely>=1.3.2']\n    }\n",
 "new_str": "    ],\n    extras_require={\n        'rastertoolz': ['numpy>=1.8.0', 'rasterio>=0.12', 'rasterstats>=0.4',\n                        'shapely>=1.3.2']\n    }\n"}}
</tool_call>
```

**[tool result]** `The file /testbed/setup.py has been edited.`

**[assistant] → target**
```
Let me verify the file compiles.
<tool_call>
{"name": "bash", "arguments": {"command": "python -m py_compile /testbed/setup.py"}}
</tool_call>
```

**[tool result]** `Your command ran successfully and did not produce any output.`

**[assistant] → target**
```
The refactoring is complete.
<tool_call>
{"name": "submit", "arguments": {}}
</tool_call>
```

**Inference formulation.** Identical prompt (system + tools + user task). The model is served with vLLM (base model and LoRA adapter from the same server; Hermes tool-call parser), `temperature = 0`, `max_tokens = 2048` per turn, Qwen3 "thinking" disabled (training trajectories contain no reasoning blocks). The harness parses each tool call, executes it in the sandbox, appends the result as a `tool` message, and repeats (≤ 30 turns). If the model replies without a tool call, it is prompted once to continue; a second such reply ends the episode.

---

### E. Method for Evaluation

#### E.1 What model output is used
We use the **generated sequences only** (no logits): the assistant turns produced during an agent episode, parsed into tool calls by vLLM. These calls are *executed*, and the **final contents of the target file** after the episode is the model's answer. All per-turn tool calls, tool results and the full conversation are logged (`results/<mode>.jsonl`) for error analysis.

#### E.2 Comparison with ground truth
For each of the 50 test tasks, the final file `F` is compared with the developer's committed version `N = new_contents` (and the original `O = old_contents`):

| Metric | Definition | Correct when |
|---|---|---|
| **Exact match** | `F.rstrip() == N.rstrip()` | the agent reproduced the real commit exactly (primary "correct/incorrect" label) |
| **Changed & compiles** | `F != O` and `compile(F)` succeeds | the agent made *some* change and kept the code syntactically valid |
| **Similarity** | `difflib.SequenceMatcher(F, N).ratio()` ∈ [0, 1] | graded closeness to the real commit |
| **Similarity gain vs. no-op** | `sim(F, N) − sim(O, N)` | positive only if the agent moved the file *closer* to the commit than doing nothing (refactorings are small, so an untouched file already scores ≈ 0.9; this corrects for that) |

**Process metrics** (agent behaviour, computed from the logged calls):

| Metric | Definition |
|---|---|
| **Tool-call validity** | fraction of calls with a known tool name and JSON-parsable arguments |
| **Edit success rate** | fraction of edit calls (`str_replace`, `insert`, `create`, …) that applied without error (e.g. `old_str` matched exactly once) |
| **Submit rate** | fraction of episodes that end with `submit` (vs. hitting the turn limit or stopping) |
| **Mean steps** | average number of model turns per episode (efficiency) |
| **Episodes with error** | API/context errors that ended an episode |

Additionally, **dev-set `eval_loss`** (mean token-level cross-entropy on assistant tokens) is tracked during SFT to monitor learning and overfitting.

#### E.3 Systems compared
All variants run on the same 50 tasks, the same tools, sandbox, turn limit and decoding settings:

| Mode | Model | Prompt |
|---|---|---|
| `base` | Qwen3-8B | plain |
| `base_icl` | Qwen3-8B | + 5 workflow rules + 1 hand-written demonstration (in-context learning) |
| `adapter` | Qwen3-8B + SFT LoRA | plain |
| `adapter_icl` | Qwen3-8B + SFT LoRA | + rules + demonstration |
| `grpo` | Qwen3-8B + SFT LoRA + GRPO | plain (Section E.5) |

The key comparison is **`adapter` vs. `base_icl`**: does fine-tuning give gains beyond what prompting alone achieves?

#### E.4 Motivation
- **Execution-based, agentic evaluation** follows SWE-bench (Jimenez et al., 2024) and SWE-agent (Yang et al., 2024): what matters for a coding agent is the *resulting code state*, not the likelihood of a reference string. Our tool interface (`str_replace_editor`, `bash`, `submit`) is the SWE-agent/OpenHands interface used by SWE-smith, so training and evaluation share one action space.
- **Exact match + similarity** follow code-editing benchmarks built on commit data (e.g. OctoPack's CommitPackFT/HumanEvalFix and later edit benchmarks), where the committed change serves as the reference. Exact match is strict; similarity gives partial credit; the **gain vs. no-op** guards against a known pitfall where tiny edits make an unchanged file look "99% similar".
- **Compilation** is a cheap, language-level correctness check available for every task; repository test suites are not available for single-file CommitPackFT commits.
- **Process metrics** directly measure the failure modes that motivated the project (invalid calls, failed edits, not submitting, looping), so they show *what* fine-tuning changed even when end-task accuracy does not move.
- **Limitations (stated up front):** one reference per task under-counts valid alternative refactorings; compilation does not prove behaviour preservation; 50 tasks give wide confidence intervals. A planned extension is an LLM-judge or test-based check of whether the requested change was made.

#### E.5 Extension: reinforcement learning (GRPO)
To target *which* edit to make, we add a single-step GRPO stage (Shao et al., 2024) on top of the SFT adapter (`train_grpo.py`): the prompt is a training-format trajectory up to the `view` result; the model samples 4 candidate next turns; each is scored by applying the `str_replace` to `old_contents` (reward −1 malformed call, −0.5 non-matching edit or non-compiling result, normalised similarity gain ∈ [−1, 1], +2 for an exact match). It uses ~800 single-hunk CommitPackFT commits with the 50 test commits excluded. The resulting adapter is evaluated with the same harness (`grpo` mode).

#### E.6 Results so far (50 test tasks)

| Metric | base | base_icl | adapter | adapter_icl |
|---|---|---|---|---|
| Tool-call validity | 1.00 | 1.00 | 1.00 | 1.00 |
| Edit success rate | 0.18 | 0.14 | **0.42** | 0.19 |
| Submit rate | 0.66 | 0.80 | **0.98** | 0.90 |
| Changed & compiles | 0.58 | **0.68** | 0.60 | 0.54 |
| Exact match | 0.04 | 0.04 | 0.04 | 0.04 |
| Mean similarity | 0.821 | 0.841 | **0.843** | 0.815 |
| Similarity gain vs. no-op | −0.022 | −0.002 | **−0.000** | −0.028 |
| Mean steps | 12.5 | 9.6 | **4.0** | 6.9 |

**Interpretation.** LoRA SFT clearly taught the **agent workflow**: edits apply 2.4× more often, the agent almost always submits, and it needs 3× fewer turns — gains that prompting (`base_icl`) does not reach. It did **not** improve *which* edit is made: exact match stays at 2/50 and no variant beats the no-op on similarity. Error analysis shows the adapter skips the `py_compile` step and occasionally submits without editing. Adding ICL to the adapter hurts, because the prompt departs from the training distribution. These results motivate the GRPO stage (E.5) and training on reasoning-annotated trajectories as future work.

---

### References
- Hu, E. et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Jimenez, C. et al. (2024). *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR.
- Muennighoff, N. et al. (2023). *OctoPack: Instruction Tuning Code Large Language Models.* (CommitPack / CommitPackFT.)
- Qwen Team (2025). *Qwen3 Technical Report.*
- Shao, Z. et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* (GRPO.)
- Yang, J. et al. (2024). *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering.* NeurIPS.
- Yang, J. et al. (2025). *SWE-smith: Scaling Data for Software Engineering Agents.*
