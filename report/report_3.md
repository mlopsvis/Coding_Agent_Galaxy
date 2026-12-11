# Problem 3: Fine-tuning an LLM for Agentic Refactoring

**Summary.** We fine-tuned **Qwen3-8B** with **LoRA supervised fine-tuning (SFT)** on 3,689 agent trajectories (SWE-smith tool-use runs plus CommitPackFT refactoring commits converted into agent runs). As a second stage we add **GRPO** (reinforcement learning) on single-edit refactoring tasks.

| Split | Used for |
|---|---|
| Train | Training only |
| Validation | Monitoring and picking the configuration: dev loss on 76 held-out trajectories, plus agent metrics on `refactor_dev.jsonl` |
| Test | Not used here (Problem 4) |

Code: `prepare_data.py`, `train_sft.py`, `run_train.sh`, `train_grpo.py`, `run_grpo.sh`, `agent_eval.py`.

> Cells marked `[…]` are filled from `trainer_state.json` and `results_dev*/summary.json`. Commands are in the Appendix.

---

## A. Method for Fine-tuning

### A.1 Constraints that shaped every decision
- **Compute:** one NVIDIA A100-SXM4-80GB on a GCP **Spot** VM (it can be preempted at any time). 96 GB disk, about 49 GB free.
- **Time:** about two days end to end, covering data, training, evaluation, the web UI and the report.
- **Workload:** sequences are long. Agent trajectories contain full file listings and command outputs, and many exceed 8k tokens.

So the setup had to fit on one GPU at 16k context, finish one run in a few hours, and survive interruptions. We could not afford a hyperparameter sweep. Each choice below is either a well-established default for LoRA on 7–8B models, or was driven by a measured property of our data.

### A.2 Model size and family
- **Size 7–8B.** It is the largest size that allows LoRA training at 16k context on a single 80 GB GPU in bf16 (weights ≈ 16 GB, plus activations with gradient checkpointing). It can also be served on the same GPU with vLLM, including the adapter, for evaluation and for the web UI (Part 2).
- **Family: Qwen3-8B.** Chosen in Problem 2 on the validation set, for three reasons:
  1. It has native tool-calling in the **same Hermes `<tool_call>` JSON format** as our training trajectories, so fine-tuning does not have to teach a new output syntax.
  2. It has strong code and general reasoning at this size.
  3. Thinking mode can be switched on or off, which allows training without reasoning now and adding it later.

  Qwen2.5-Coder-7B-Instruct was the main alternative: code-specialised, but weaker at general reasoning and planning.
- **No quantisation (no QLoRA).** The A100 has enough memory for bf16 weights, and 4-bit quantisation can reduce quality, especially when the model has to copy strings exactly, which `str_replace` requires.

### A.3 Parameter-efficient vs. full fine-tuning
We chose **LoRA** over full fine-tuning:
- **Memory:** full fine-tuning of 8B parameters with AdamW needs about 16 bytes per parameter (weights, gradients and two optimiser states), roughly 130 GB, before activations. That doesn't fit on one A100-80GB without heavy sharding or offloading.
- **Risk of forgetting:** our dataset is small (about 3.7k examples) and narrow. LoRA keeps the base weights frozen, which limits damage to the model's general code knowledge.
- **Deployment:** one vLLM server holds the base model and serves several adapters by name (`refactor`, `refactor_grpo`). That makes base-vs-adapter comparisons and the web UI simple.
- **Speed and backup:** the adapter is about 350 MB, so it is quick to save as a checkpoint during Spot interruptions and easy to back up as a GitHub Release.

**LoRA hyperparameters**

| Setting | Value | Reasoning |
|---|---|---|
| Rank `r` | 32 | Enough capacity for a *behavioural* change (tool-use format, workflow) without overfitting 3.7k examples. Ranks 8–16 are common for style or format tuning; we went higher because the task also needs new, structured editing behaviour. |
| `lora_alpha` | 64 | The standard `alpha = 2r` scaling. |
| Target modules | `q,k,v,o,gate,up,down` (all linear layers) | Adapting all linear layers, including the MLP, matches full fine-tuning better than attention-only LoRA (QLoRA, Dettmers et al., 2023). |
| Dropout | 0 | Only one epoch, so little risk of overfitting; dropout 0 also enables Unsloth's fast kernels. |
| Trainable parameters | ≈ 87M (≈ 1.06%) | |

### A.4 Data mixture and formulation
- **Two sources:**
  - **2,500 SWE-smith** tool-use runs: the agent workflow on real repositories.
  - **≈ 1,265 CommitPackFT refactoring runs**: refactoring-specific behaviour.

  We **capped SWE-smith at 2,500** so that refactoring examples make up about one third of the training data and are not drowned out.
- **Loss on assistant turns only** (`train_on_responses_only`). The model learns to *act*: choose tools, arguments and when to submit. It is not trained to predict tool outputs or file contents, which would waste capacity and could teach it to "hallucinate" command results.
- **Thinking disabled** in training and evaluation, because the trajectories contain no reasoning blocks. Mixing the two modes would create a mismatch between training and inference.
- **The prompt format is identical at training and inference:** same tool schemas, system prompt and task template (Problem 1, D).

### A.5 Sequence length, batch size, learning rate, schedule

| Setting | Value | Reasoning |
|---|---|---|
| Max sequence length | 16,384 | Covers most resolved SWE-smith runs while keeping memory in budget. Longer runs are dropped, not truncated: a truncated agent run teaches nothing about finishing. |
| Packing | on (Unsloth default): 3,689 examples → 2,149 packed rows of ≤ 16,384 tokens | Short CommitPackFT runs (a few hundred tokens) are packed together with long SWE-smith runs, so little GPU time is wasted on padding. |
| Batch | requested 1 × gradient accumulation 16. Because of packing, Unsloth lowered accumulation to **9 packed rows ≈ 15.4 examples per optimiser step** | Only one 16k-token row fits per forward pass. About 16 examples per update gives stable gradients and **239 optimiser steps** per epoch (231 without packing). |
| Learning rate | 1e-4 | Usual LoRA range is 1e-4 to 2e-4. We took the lower end because every sequence contributes many loss tokens and we ran only one epoch, so stability mattered more than speed. |
| Schedule | cosine, 3% warm-up | Standard. The warm-up avoids large early updates while the randomly initialised LoRA `B` matrices are still near zero. |
| Precision | bf16 | Native on A100. |
| Optimiser | AdamW (TRL default) | |
| Gradient checkpointing | Unsloth | Required for 16k context. |
| Seed | 42 | Used for data sampling, splits and training. |

### A.6 Number of epochs and steps
We trained for **1 epoch (239 optimiser steps)**:
- **Data:** the CommitPackFT runs are *generated from a template* (view, edits, compile, submit, with fixed wording). They are easy to memorise, and a second epoch would mostly teach the template text, not better edits.
- **Time:** about 28–31 s per step. The run was **interrupted twice**, by SSH/tmux disconnects at steps 66 and 105, and resumed from checkpoints 50 and 100. Wall-clock training time was about 2.25 GPU-hours (35 + 29.5 + 70.5 min), including about 21 recomputed steps. A second epoch would have doubled the exposure to Spot interruptions for little expected gain.
- **Monitoring:** dev loss on 76 held-out runs (2% of the same mix) every 50 steps, plus training loss every 5 steps.

**Loss curve** (from `train.log`; loss is the mean token cross-entropy on assistant tokens)

| Step | Train loss | Dev loss |
|---|---|---|
| 5 | 0.744 | |
| 10 | 0.419 | |
| 25 | 0.316 | |
| 50 | 0.268 | [*] |
| 100 | 0.210 | [*] |
| 150 | 0.224 | 0.1808 |
| 200 | 0.216 | 0.1773 |
| 235 | 0.228 | |
| 239 (end) | – | **0.1767** |

[*] The dev evaluations at steps 50 and 100 ran, but their log lines were lost when the run was killed before the log was flushed. They are kept in `trainer_state.json` (Appendix command).

**Reading the curve**
- Training loss drops sharply in the first ~25 steps, from 0.74 to 0.32. That is the model picking up the tool-call format and the template structure.
- It then declines slowly to about 0.21–0.23 and flattens over the second half, as the cosine schedule decays.
- Dev loss kept falling slightly through the end of the epoch (0.1808 → 0.1773 → 0.1767), with no sign of overfitting. So the final checkpoint was used, and more epochs would bring diminishing returns.
- Dev loss is below training loss because the dev evaluations come later in the schedule than most training losses, and the mean is taken over different packed rows.

**A note on the reported `train_loss = 0.129`.** The trainer's end-of-run summary is misleading here. After resuming, it only sums the losses since the last restart (steps 101–239) but divides by all 239 steps, roughly 0.22 × 139 / 239 ≈ 0.13. The true training loss at the end of the epoch is about 0.22.

Checkpoints every 25 steps (keeping the last two) made both interruptions cheap: at most 16 steps were lost each time.

### A.7 Picking the configuration on the validation split
Dev loss only shows that the model imitates the trajectories. It does not show whether the agent works. So the candidates were also compared on the **agent validation set** (`refactor_dev.jsonl`, 40 tasks, same harness as test, disjoint from test):

| Configuration (validation, 40 tasks) | Sim. gain vs no-op | Changed & compiles | Edit success | Submit rate | Exact | Mean steps |
|---|---|---|---|---|---|---|
| Best ICL config from Problem 2 (base) | […] | […] | […] | […] | […] | […] |
| SFT adapter, plain prompt | […] | […] | […] | […] | […] | […] |
| SFT adapter + rules/demo (ICL) | […] | […] | […] | […] | […] | […] |
| SFT adapter + GRPO, plain prompt | […] | […] | […] | […] | […] | […] |

**What the validation analysis told us, and how it changed the setup**
- **SFT changed *process* metrics, as intended:** edit success rate, submit rate and the number of steps.
- **It did not reliably improve *which* edit is made.** Error analysis of episodes shows three patterns:
  - the adapter follows view → edit → submit but skips the `py_compile` check, which is under-represented relative to SWE-smith patterns;
  - it occasionally submits without editing;
  - most edits that apply are still not the developer's edit.
- **Adding ICL rules and demos to the adapter hurts.** The prompt then differs from the training distribution, so the plain training-format prompt is used with fine-tuned models.
- **Conclusion:** more SFT epochs on the same template data would not fix edit *choice*. This led to the second stage.

### A.8 Second stage: GRPO on top of the SFT adapter
To target *which* edit to make, we add a short reinforcement learning stage, GRPO (Shao et al., 2024), starting from the SFT adapter:
- **Task:** single step. The prompt is a training-format run up to the `view` result; the model must produce the next turn, a single `str_replace` call. We use about 800 CommitPackFT training commits that need exactly one edit, with all test commits excluded.
- **Reward,** computed by applying the edit to `old_contents`:

  | Outcome | Reward |
  |---|---|
  | Malformed call or wrong tool | −1 |
  | Edit doesn't apply, or result doesn't compile | −0.5 |
  | Applies and compiles | normalised similarity gain, (sim − sim_noop)/(1 − sim_noop), clipped to [−1, 1] |
  | Exact match with the commit | +2 |

  This reward pays for correctness, not just valid format, which SFT already provides.
- **Settings:**

  | Setting | Value | Reasoning |
  |---|---|---|
  | Group size | 4 samples per prompt | |
  | Batch | 4 prompts per step | |
  | Learning rate | 1e-5 | 10× lower than SFT; RL updates are noisy, and we only want to adjust an already-working policy. |
  | KL penalty `β` | 0 | Saves the memory and compute of a reference model; the low learning rate and short run limit drift. |
  | Sampling temperature | 0.9 | Gives the group enough diversity for useful relative advantages. |
  | Max completion length | 512 tokens | |
  | Steps | 150 | Fixed by the time budget. |

- **Selection:** checkpoints every 25 steps; the final adapter is compared with the SFT adapter on the validation set (table above). The training signal to watch is the mean reward and its standard deviation within each group.

### A.9 Known limitations of this setup
- **The validation commits overlap the SFT training data.** All CommitPackFT commits that pass the filters, apart from the 50 test commits, were used for SFT. The validation scores of fine-tuned models are therefore *optimistic*. For base models with ICL (Problem 2) this doesn't matter. A cleaner setup would hold out a separate dev set before building the training data.
- **No sweeps over learning rate, rank or epochs.** One run, one seed, so we cannot attribute small differences to specific hyperparameters.
- **The refactoring runs are generated from a template, with no reasoning.** This caps what SFT can teach about *what* to change (see B).

---

## B. Scaling: What Would Change With Very Large Compute

1. **Better data first, then a bigger model.** The bottleneck we observed is data, not capacity: the model learned the workflow but not edit choice.
   - Generate **tens of thousands of teacher trajectories with reasoning** using a strong model (e.g. a frontier model or Qwen3-235B) running the same agent loop.
   - Use **rejection sampling**: keep only runs whose final code matches the commit or passes the repository's tests.
   - Train on these instead of template trajectories. This is how SWE-smith and SWE-agent-LM were built, but at much larger scale and specifically for refactoring.
   - **Use execution-verified, multi-file refactoring tasks:** containerised repositories with test suites, so that "behaviour preserved" is checked by tests rather than approximated by text similarity.
2. **Larger base models and full fine-tuning.**
   - Move to **Qwen3-32B or a code MoE such as Qwen3-Coder-30B-A3B.** Larger models choose *what* to change much better.
   - Do **full-parameter fine-tuning**, sharded with FSDP or DeepSpeed ZeRO-3 across many GPUs. With enough data (≥ 50k runs), full fine-tuning usually beats LoRA and removes the rank bottleneck.
   - **Longer context (64k–128k)**, so the agent can see several files and long test logs.
3. **Proper hyperparameter search on a clean validation set.**
   - Sweep learning rate, LoRA rank or full fine-tuning, number of epochs, and the data mixture ratio (SWE-smith vs refactoring).
   - Select on agent validation metrics, not dev loss.
   - Use **multiple seeds** to report variance.
   - Evaluate every checkpoint on a larger validation set (hundreds of tasks) for early stopping.
4. **Full multi-turn online RL** instead of our single-step GRPO.
   - GRPO or PPO over **complete agent episodes** in parallel sandboxes (thousands of containers), with rewards from **test execution** (behaviour preserved, plus the requested change made), as in SWE-RL (Wei et al., 2025) and DeepSWE (2025).
   - Larger groups (8–16 samples), a KL penalty to the SFT policy, and curriculum learning from single-edit to multi-file refactors.
5. **Distil back to a small model.** Use the large RL-trained model as a teacher to produce reasoning-annotated runs, and re-train the 8B model on them, keeping on-premise deployment practical.
6. **Stronger evaluation.**
   - **Several hundred to thousands of test tasks** for tight confidence intervals.
   - **Test-based correctness checks.**
   - An **LLM judge** that checks whether the requested refactoring was made, which credits valid solutions that differ from the reference commit.
   - Inference-time scaling: **best-of-n sampling with a verifier**, i.e. run tests and pick the passing patch.

---

## Appendix: Commands to fill the `[…]` cells

**Dev loss at steps 50 and 100 (VM):**
```bash
cd ~/refactor-agent/Coding_Agent_Galaxy
python3 - <<'EOF'
import json, glob
ck = sorted(glob.glob("qwen3-8b-refactor-lora/checkpoint-*"), key=lambda p: int(p.split("-")[-1]))[-1]
for h in json.load(open(f"{ck}/trainer_state.json"))["log_history"]:
    if "loss" in h or "eval_loss" in h:
        print(h["step"], h.get("loss", ""), h.get("eval_loss", ""))
EOF
```

**Validation runs (laptop, Command Prompt, tunnel open; vLLM serving `refactor` and `refactor_grpo`):**
```cmd
python agent_eval.py --eval-file refactor_dev.jsonl --modes adapter adapter_icl grpo --out results_dev_ft
```

### References
- Dettmers, T. et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
- Hu, E. et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Shao, Z. et al. (2024). *DeepSeekMath.* (GRPO.)
- Wei, Y. et al. (2025). *SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution.*
- Yang, J. et al. (2025). *SWE-smith: Scaling Data for Software Engineering Agents.*
