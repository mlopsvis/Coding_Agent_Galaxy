# Problem 2: In-Context Learning

**Task (recap):** agentic refactoring. A model receives a refactoring request for a Python file in `/testbed` and must solve it by calling tools (`str_replace_editor`, `bash`, `submit`) in a loop. The final file is compared against the developer's real commit (Problem 1, Section E).

**Protocol for this problem**
- **Few-shot examples come from the train split only:** `fewshot_train.jsonl`, 3 short CommitPackFT training commits (≤ 1,500 characters, ≤ 2 edits).
- **Configuration selection uses the validation split only:** `refactor_dev.jsonl`, 40 CommitPackFT refactoring tasks with the same filters as the test set and disjoint from the 50 test commits (built by `make_dev_set.py`, which also verifies zero overlap).
- **The test split (`refactor_eval.jsonl`) is not used for any decision here.**
- *Transparency note:* before the validation set existed, a pipeline sanity check ran `base` and `base_icl` on the test split. Those numbers are **not** used for any prompt or model choice below. All selection is redone on the validation set, and the test split is next used in Problem 4.
- **All runs:** greedy decoding (`temperature = 0`), max 30 turns per episode, Docker sandbox, identical tool schemas, served with vLLM.

**Selection criterion, fixed before running.** Exact match is too sparse to rank configurations (expected 0–3 hits on 40 tasks), so configurations are ranked by:
1. **Primary:** mean similarity gain vs. no-op (does the agent move the file *towards* the real commit?).
2. **Secondary:** changed-and-compiles rate.
3. **Tie-breakers:** edit success rate, then fewer mean steps.

> Cells marked `[…]` are to be filled from `results_dev*/summary.json` after running the commands in the Appendix.

---

## A. Final Prompt

The model is prompted in the **chat + tool-calling format** of the OpenAI API, rendered by each model's own chat template. There is no class "verbalizer", because the output is not a label. The equivalent of a verbalizer is the **tool-call protocol**: the model must emit a JSON function call, which vLLM's tool parser extracts and the harness executes. An answer is "readable" only if it parses into a valid call of one of the three tools.

The prompt has five components. Components 1, 2 and 5 are always present; 3 and 4 depend on the strategy.

**1. Tool schemas (the output format / "verbalizer")**, passed as `tools=[…]` and injected into the system turn by the chat template:
```json
[{"type":"function","function":{"name":"bash","description":"Run a bash command in the repository.",
   "parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}},
 {"type":"function","function":{"name":"str_replace_editor",
   "description":"View, create and edit files. str_replace needs old_str to match exactly once.",
   "parameters":{"type":"object","properties":{
     "command":{"type":"string","enum":["view","create","str_replace","insert","undo_edit"]},
     "path":{"type":"string"},"file_text":{"type":"string"},"old_str":{"type":"string"},
     "new_str":{"type":"string"},"insert_line":{"type":"integer"},
     "view_range":{"type":"array","items":{"type":"integer"}}},"required":["command","path"]}}},
 {"type":"function","function":{"name":"submit","description":"Finish the task and submit the changes.",
   "parameters":{"type":"object","properties":{},"required":[]}}}]
```
For Qwen models this is rendered as a `# Tools … <tools>…</tools>` block, and calls are expected as `<tool_call>{"name": …, "arguments": …}</tool_call>` (Hermes format).

**2. System prompt**
```
You are a helpful assistant that can interact with a computer to solve tasks.
```

**3. Workflow rules** (appended to the system prompt in the `rules`, `icl1`, `fewshot` and `think` strategies)
```
Follow this workflow strictly:
1. ALWAYS view a file with str_replace_editor(command="view") before editing it.
2. Make minimal edits with str_replace. Copy old_str EXACTLY from the view output (without the
   line-number prefix), including indentation. It must match exactly once.
3. Never rewrite whole files and never put code in chat; use the tools.
4. After editing, verify with bash: python -m py_compile <file>.
5. When done, call submit. Preserve existing behavior.
```

**4. Demonstrations** (`icl1`: 1 hand-written; `fewshot`: k from the train split). Each demonstration is a *complete prior episode* given as real chat turns: a user task, then assistant tool calls with their tool results. It follows the training-trajectory format exactly: `view` → one `str_replace` per hunk → `bash py_compile` → `submit`. The hand-written demo:
```
user:      Refactor /testbed/shapes.py: Reuse area() inside describe()
assistant: Let me look at the file first.  → str_replace_editor(view, /testbed/shapes.py)
tool:      Here's the result of running `cat -n` on /testbed/shapes.py: …
assistant: → str_replace_editor(str_replace, old_str="    return 'area=' + str(w * h)\n",
                                             new_str="    return 'area=' + str(area(w, h))\n")
tool:      The file /testbed/shapes.py has been edited.
assistant: Let me verify the file compiles. → bash("python -m py_compile /testbed/shapes.py")
tool:      Your command ran successfully and did not produce any output.
assistant: The refactoring is complete. → submit()
tool:      Submitted.
```

**5. Task prompt** (the actual query)
```
<uploaded_files>
/testbed
</uploaded_files>
I've uploaded a python code repository in the directory /testbed. Refactor /testbed/{file}: {commit subject}
Make minimal changes and preserve behavior.
```

**Final (best) configuration on the validation set:** model **`[…]`**, strategy **`[…]`** (components 1 + 2 + `[…]` + 5), `enable_thinking = [...]`, `temperature = 0`.
Validation score: similarity gain `[…]`, changed & compiles `[…]`, edit success `[…]`, exact match `[…]/40`.

---

## B. Strategy for Prompt Development

**Approach: start minimal, add one component at a time, and analyse errors between steps.** Each strategy adds exactly one component to the previous one, so any change in validation score can be traced to that component.

| Step | Strategy | Added component | Hypothesis (what it should fix) |
|---|---|---|---|
| 1 | `zero` | system prompt + tools + task | Baseline: does the model understand the tool protocol at all? |
| 2 | `rules` | + 5 workflow rules | Explicit instructions fix *procedural* errors: editing without viewing, copying line-number prefixes into `old_str`, rewriting files, not submitting |
| 3 | `icl1` | + 1 hand-written demo | Showing the exact call sequence and argument format is clearer than describing it |
| 4 | `fewshot` (k = 2) | demos from **real training commits** instead | Real, in-domain examples (real code, real commit subjects, multi-hunk edits) transfer better than a toy example |
| 5 | `think` | rules + chain-of-thought (Qwen3 thinking mode) | Reasoning before acting should improve *which* edit is chosen and help recover from failed edits |

**Error analysis between steps.** After each run, failed episodes were grouped by the error messages returned to the model and by their final state:
- malformed call;
- `old_str` matched 0 times (copy error) or several times (not unique);
- file rewritten with `create`;
- submitted without editing;
- loop until the turn limit;
- edit that applies but differs from the commit.

The next prompt component was chosen to target the most frequent category.

**Validation results (40 tasks, Qwen3-8B)**

| Strategy | Sim. gain vs no-op | Changed & compiles | Edit success | Submit rate | Exact | Mean steps |
|---|---|---|---|---|---|---|
| `zero` | […] | […] | […] | […] | […] | […] |
| `rules` | […] | […] | […] | […] | […] | […] |
| `icl1` | […] | […] | […] | […] | […] | […] |
| `fewshot` (k=2) | […] | […] | […] | […] | […] | […] |
| `think` | […] | […] | […] | […] | […] | […] |

**What we observed in early runs (qualitative, from the pipeline sanity check and smoke tests)**
- Without guidance, Qwen3-8B used the tools in valid JSON (validity 1.0) but often **over-edited**: many turns, repeated `str_replace` attempts, sometimes rewriting large parts of the file, which can make the result *less* similar to the commit than doing nothing.
- The dominant failure was **`old_str` not matching**: whitespace or indentation differences, or `cat -n` line numbers copied into `old_str`. Rule 2 targets this directly.

**Strategies we expected to work well but that didn't (or helped less than expected)** — to be confirmed on validation:
- **Workflow rules mostly changed *process*, not *outcome*.** In the sanity run, rules plus a demo made the agent submit more often and take fewer steps, but edit success did not improve and exact match did not move. Telling the model to "copy `old_str` exactly" does not make it copy exactly. Validation: `[confirm / refute]`.
- **A hand-written demo can be copied too literally.** With one tiny demo, the model tends to imitate its *shape*: exactly one edit, then submit. On multi-hunk tasks that means under-editing. Real multi-hunk train demos (`fewshot`) were introduced to counter this. Validation: `[…]`.
- **More demos cost context.** Each real demo adds a full file listing. With k = 2–3, prompts grow by several thousand tokens, and on long files the task file is pushed further from the instructions. `[k = 1 vs 2 vs 3 if run]`.
- **Chain-of-thought (`think`)** was expected to help most, because the remaining errors are about *what* to change. Risks: long reasoning output, slower episodes, and occasionally reasoning without emitting a tool call. Validation: `[…]`.
- **ICL on top of a fine-tuned model** (Problem 3/4 preview): adding rules and a demo to the LoRA-tuned model is expected to *hurt*, because it moves the prompt away from the training distribution. This is reported in Problem 4.

---

## C. Model Selection

**Constraints**
1. **Must run on one GPU** (A100-80GB) for both inference and later LoRA fine-tuning, so 7–8B parameters.
2. **Native tool-calling support**, with a chat template and a tool-call parser in vLLM, so that the *same* agent harness works unchanged.
3. **Context of at least 32k tokens**: files, demos and multi-turn history add up quickly.
4. **Strong code ability** and a **permissive license** (Apache-2.0 preferred).

**Candidates evaluated (validation set, same harness)**

| Model | Family | Why considered | vLLM tool parser |
|---|---|---|---|
| **Qwen3-8B** | Qwen3 (general, hybrid thinking) | Strong general and code reasoning at 8B; native tool calling; thinking can be switched on or off per request; Apache-2.0 | `hermes` |
| **Qwen2.5-Coder-7B-Instruct** | Qwen2.5 (code-specialised) | Code-specialised pre-training; tests whether code specialisation beats general reasoning in an *agentic* setting | `hermes` |
| **Llama-3.1-8B-Instruct** | Llama 3 (different family) | Tests prompt portability across model families | `llama3_json` |

**Model comparison (validation, 40 tasks)** — each model with `zero`, `rules` and the best strategy found on Qwen3-8B

| Model | `zero` sim gain | `rules` sim gain | best-strategy sim gain | Edit success (best) | Submit rate (best) |
|---|---|---|---|---|---|
| Qwen3-8B | […] | […] | […] | […] | […] |
| Qwen2.5-Coder-7B-Instruct | […] | […] | […] | […] | […] |
| Llama-3.1-8B-Instruct | […] | […] | […] | […] | […] |

**Decision.** Qwen3-8B was selected as the base model for fine-tuning (Problem 3) because `[best validation score / tool-call reliability / thinking toggle …]`. A second, independent reason: the SWE-smith training trajectories use the same Hermes-style tool format that Qwen models are natively trained on, so fine-tuning does not have to teach a new output syntax.

**How model-specific is the prompt?** The prompt has two layers.
- **Portable layer:** system prompt, workflow rules, demonstrations and task template. These are plain chat messages in the OpenAI format and carry over unchanged to any chat model with tool support. We expect, and test, the *relative* ordering of strategies (`zero` < `rules` ≤ demos) to transfer across families: `[confirmed / not confirmed]`.
- **Model-specific layer:** how tools and tool calls are serialised.
  - Qwen renders tools in `<tools>` and expects `<tool_call>` JSON (Hermes).
  - Llama 3.1 uses its own JSON tool-call format with a different parser.
  - Qwen3's `enable_thinking` switch has no equivalent in the other models, so the `think` strategy is Qwen3-specific.

  This layer is handled by the chat template and the vLLM parser, not by the prompt text, which is why one harness serves all models.
- **Where portability breaks:**
  - Models trained on a different editing interface (for example, whole-file rewrites or unified diffs) imitate the `str_replace` demonstrations less faithfully.
  - Smaller or less tool-tuned models more often answer in prose instead of calling a tool.

  Observed: `[e.g. Llama emits more no-tool turns / malformed calls …]`.

---

## Appendix: Reproducing the Problem 2 runs

**VM (build the validation set and few-shot pool, then push):**
```bash
cd ~/refactor-agent/Coding_Agent_Galaxy && git pull
source ../.venv-train/bin/activate && HF_HOME=~/refactor-agent/hf_cache python make_dev_set.py
git add refactor_dev.jsonl fewshot_train.jsonl && git commit -m "Add ICL dev set and few-shot pool" && git push
```

**VM (serve one model at a time; example for the second family):**
```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --served-model-name qwen25-coder-7b --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes --port 8000
vllm serve meta-llama/Llama-3.1-8B-Instruct --served-model-name llama31-8b --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser llama3_json --port 8000   # gated: needs HF access token
```

**Laptop (Command Prompt, tunnel open):**
```cmd
git pull
python agent_eval.py --eval-file refactor_dev.jsonl --model qwen3-8b-base --prompts zero rules icl1 fewshot think --out results_dev_qwen3
python agent_eval.py --eval-file refactor_dev.jsonl --model qwen25-coder-7b --prompts zero rules fewshot --out results_dev_coder
python agent_eval.py --eval-file refactor_dev.jsonl --model llama31-8b --prompts zero rules fewshot --out results_dev_llama
```
(For the other models, replace `fewshot` with whichever strategy wins on Qwen3-8B.)
