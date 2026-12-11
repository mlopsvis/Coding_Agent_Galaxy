"""Single-step GRPO on top of the SFT adapter.

Prompt = training-format trajectory up to (and including) the `view` result.
Completion = the model's next turn, expected to be one str_replace tool call.
Reward = apply the edit to old_contents and compare with the real commit (new_contents).
Uses CommitPackFT commits that need exactly one edit; the 50 eval commits are excluded.
"""
import difflib, json, os, re
import torch
from datasets import Dataset, load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

MODEL = os.environ.get("MODEL_PATH", "Qwen/Qwen3-8B")
SFT_ADAPTER = os.environ.get("SFT_ADAPTER", "qwen3-8b-refactor-lora/final")
OUT = "qwen3-8b-refactor-grpo"
SEED, N_PROMPTS, MAX_PROMPT_TOKENS = 42, 800, 3072
SYSTEM = "You are a helpful assistant that can interact with a computer to solve tasks."
S = {"type": "string"}

def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}

TOOLS = [  # identical to prepare_data.py / agent_eval.py
    fn("bash", "Run a bash command in the repository.", {"command": S}, ["command"]),
    fn("str_replace_editor", "View, create and edit files. str_replace needs old_str to match exactly once.",
       {"command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
        "path": S, "file_text": S, "old_str": S, "new_str": S, "insert_line": {"type": "integer"},
        "view_range": {"type": "array", "items": {"type": "integer"}}}, ["command", "path"]),
    fn("submit", "Finish the task and submit the changes.", {}, []),
]
RX = re.compile(r"\b(refactor|rename|extract|simplif|clean ?up|restructur|reorganiz|dedup|split\b.*\binto|move\b.*\bto)", re.I)

tok = AutoTokenizer.from_pretrained(MODEL)


def cat_n(path, s):
    body = "\n".join(f"{i:6}\t{l}" for i, l in enumerate(s.splitlines(), 1))
    return f"Here's the result of running `cat -n` on {path}:\n{body}"


def build_prompt(ex):
    path = "/testbed/" + ex["new_file"]
    task = (f"<uploaded_files>\n/testbed\n</uploaded_files>\nI've uploaded a python code repository in the "
            f"directory /testbed. Refactor {path}: {ex['subject']}\nMake minimal changes and preserve behavior.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task},
            {"role": "assistant", "content": "Let me look at the file first.",
             "tool_calls": [{"type": "function", "function": {
                 "name": "str_replace_editor", "arguments": {"command": "view", "path": path}}}]},
            {"role": "tool", "content": cat_n(path, ex["old_contents"])}]
    return tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def single_edit(ex):
    """True if the commit compiles and is reachable with exactly one unique str_replace."""
    old, new = ex["old_contents"], ex["new_contents"]
    try:
        compile(new, "x.py", "exec")
    except (SyntaxError, ValueError):
        return False
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    groups = list(difflib.SequenceMatcher(None, a, b).get_grouped_opcodes(n=2))
    if len(groups) != 1:
        return False
    g = groups[0]
    o = "".join(a[g[0][1]:g[-1][2]])
    return bool(o) and old.count(o) == 1


with open("refactor_eval.jsonl", encoding="utf-8") as f:
    eval_commits = {json.loads(l)["commit"] for l in f}

cpf = load_dataset("json", data_files="hf://datasets/bigcode/commitpackft/data/python/data.jsonl", split="train")
cpf = cpf.filter(lambda ex: bool(RX.search(ex["subject"])) and 200 < len(ex["old_contents"]) < 6000
                 and ex["commit"] not in eval_commits)
rows = []
for ex in cpf.shuffle(seed=SEED):
    if not single_edit(ex):
        continue
    prompt = build_prompt(ex)
    if len(tok(prompt).input_ids) > MAX_PROMPT_TOKENS:
        continue
    rows.append({"prompt": prompt, "old": ex["old_contents"], "new": ex["new_contents"],
                 "path": "/testbed/" + ex["new_file"]})
    if len(rows) >= N_PROMPTS:
        break
train_ds = Dataset.from_list(rows)
print("GRPO prompts:", len(train_ds))

# ---------- Reward ----------
TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_edit(text, path):
    m = TC.search(text)
    body = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        call = json.loads(body)
        args = call.get("arguments", {})
        args = json.loads(args) if isinstance(args, str) else args
    except (json.JSONDecodeError, AttributeError):
        return None
    if (call.get("name") != "str_replace_editor" or args.get("command") != "str_replace"
            or args.get("path") != path or not isinstance(args.get("old_str"), str)):
        return None
    return args["old_str"], args.get("new_str") or ""


def refactor_reward(prompts, completions, old, new, path, **kwargs):
    out = []
    for c, o, nw, p in zip(completions, old, new, path):
        text = c if isinstance(c, str) else c[0]["content"]
        edit = parse_edit(text, p)
        if edit is None:
            out.append(-1.0)  # malformed / wrong tool
            continue
        old_str, new_str = edit
        if not old_str or o.count(old_str) != 1:
            out.append(-0.5)  # edit would not apply
            continue
        final = o.replace(old_str, new_str, 1)
        try:
            compile(final, p, "exec")
        except (SyntaxError, ValueError):
            out.append(-0.5)
            continue
        if final.rstrip() == nw.rstrip():
            out.append(2.0)  # exact match with the real commit
            continue
        s0 = difflib.SequenceMatcher(None, o, nw).ratio()
        s = difflib.SequenceMatcher(None, final, nw).ratio()
        out.append(max(-1.0, min(1.0, (s - s0) / max(1e-6, 1 - s0))))  # normalized gain vs no-op
    return out


# ---------- Model: base + SFT adapter (trainable) ----------
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
model = PeftModel.from_pretrained(model, SFT_ADAPTER, is_trainable=True)
model.enable_input_require_grads()
model.print_trainable_parameters()

cfg = dict(
    output_dir=OUT, seed=SEED, learning_rate=1e-5, lr_scheduler_type="cosine", warmup_steps=5,
    per_device_train_batch_size=4, gradient_accumulation_steps=4, num_generations=4,
    max_prompt_length=MAX_PROMPT_TOKENS, max_completion_length=512, temperature=0.9,
    beta=0.0, num_train_epochs=1, max_steps=int(os.environ.get("MAX_STEPS", 150)),
    bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=1, save_strategy="steps", save_steps=25, save_total_limit=2, report_to="none")
fields = GRPOConfig.__dataclass_fields__
print("GRPOConfig: ignoring unsupported keys:", [k for k in cfg if k not in fields])
args = GRPOConfig(**{k: v for k, v in cfg.items() if k in fields})

trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[refactor_reward],
                      args=args, train_dataset=train_ds)
last = get_last_checkpoint(OUT) if os.path.isdir(OUT) else None
print("Resuming from:", last)
trainer.train(resume_from_checkpoint=last)
trainer.save_model(f"{OUT}/final")
tok.save_pretrained(f"{OUT}/final")
print("Saved GRPO adapter to", f"{OUT}/final")
