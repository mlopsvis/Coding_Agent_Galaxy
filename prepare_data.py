import difflib, json, random, re
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

MODEL, MAX_TOKENS, N_SWE, N_EVAL, SEED = "Qwen/Qwen3-8B", 16384, 2500, 50, 42
random.seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL)
SYSTEM = "You are a helpful assistant that can interact with a computer to solve tasks."
S = {"type": "string"}

def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}

TOOLS = [
    fn("bash", "Run a bash command in the repository.", {"command": S}, ["command"]),
    fn("str_replace_editor", "View, create and edit files. str_replace needs old_str to match exactly once.",
       {"command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
        "path": S, "file_text": S, "old_str": S, "new_str": S, "insert_line": {"type": "integer"},
        "view_range": {"type": "array", "items": {"type": "integer"}}}, ["command", "path"]),
    fn("submit", "Finish the task and submit the changes.", {}, []),
]

def render(msgs):
    text = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False)
    return text, len(tok(text).input_ids)

def text_of(c):
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""

def norm_msgs(raw):
    out = []
    for m in json.loads(raw):
        msg = {"role": m["role"], "content": text_of(m.get("content"))}
        calls = []
        for tc in m.get("tool_calls") or []:
            args = tc["function"]["arguments"]
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                return None
            calls.append({"type": "function", "function": {"name": tc["function"]["name"], "arguments": args}})
        if calls:
            msg["tool_calls"] = calls
        out.append(msg)
    return out

def swe_row(ex):
    msgs = norm_msgs(ex["messages"])
    if not msgs:
        return {"text": "", "n": 10**9}
    text, n = render(msgs)
    return {"text": text, "n": n}

swe = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool").filter(lambda ex: ex["resolved"])
print("SWE-smith resolved:", len(swe))
swe = swe.map(swe_row, num_proc=8, remove_columns=swe.column_names)
swe = swe.filter(lambda ex: ex["n"] <= MAX_TOKENS).shuffle(seed=SEED)
swe = swe.select(range(min(N_SWE, len(swe))))
print("SWE-smith kept:", len(swe))

RX = re.compile(r"\b(refactor|rename|extract|simplif|clean ?up|restructur|reorganiz|dedup|split\b.*\binto|move\b.*\bto)", re.I)

def call(name, args, text=""):
    return {"role": "assistant", "content": text,
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}

def cat_n(path, s):
    body = "\n".join(f"{i:6}\t{l}" for i, l in enumerate(s.splitlines(), 1))
    return f"Here's the result of running `cat -n` on {path}:\n{body}"

def commit_traj(ex):
    old, new, path = ex["old_contents"], ex["new_contents"], "/testbed/" + ex["new_file"]
    try:
        compile(new, path, "exec")
    except (SyntaxError, ValueError):
        return None
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    groups = list(difflib.SequenceMatcher(None, a, b).get_grouped_opcodes(n=2))
    if not groups or len(groups) > 6:
        return None
    task = (f"<uploaded_files>\n/testbed\n</uploaded_files>\nI've uploaded a python code repository in the "
            f"directory /testbed. Refactor {path}: {ex['subject']}\nMake minimal changes and preserve behavior.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task},
            call("str_replace_editor", {"command": "view", "path": path}, "Let me look at the file first."),
            {"role": "tool", "content": cat_n(path, old)}]
    cur = old
    for g in groups:
        o, n = "".join(a[g[0][1]:g[-1][2]]), "".join(b[g[0][3]:g[-1][4]])
        if not o or cur.count(o) != 1:
            return None
        cur = cur.replace(o, n, 1)
        msgs += [call("str_replace_editor", {"command": "str_replace", "path": path, "old_str": o, "new_str": n}),
                 {"role": "tool", "content": f"The file {path} has been edited."}]
    if cur != new:
        return None
    msgs += [call("bash", {"command": f"python -m py_compile {path}"}, "Let me verify the file compiles."),
             {"role": "tool", "content": "Your command ran successfully and did not produce any output."},
             call("submit", {}, "The refactoring is complete.")]
    return msgs

cpf = load_dataset("json", data_files="hf://datasets/bigcode/commitpackft/data/python/data.jsonl", split="train")
cpf = cpf.filter(lambda ex: bool(RX.search(ex["subject"])) and 200 < len(ex["old_contents"]) < 12000)
print("CommitPackFT candidates:", len(cpf))
pairs = [(ex, t) for ex in cpf.shuffle(seed=SEED) if (t := commit_traj(ex))]
Dataset.from_list([ex for ex, _ in pairs[:N_EVAL]]).to_json("refactor_eval.jsonl")

rows = [{"text": r["text"], "source": "swe"} for r in swe]
for _, t in pairs[N_EVAL:]:
    text, n = render(t)
    if n <= MAX_TOKENS:
        rows.append({"text": text, "source": "cpf"})
print("CommitPackFT kept:", sum(r["source"] == "cpf" for r in rows))
random.shuffle(rows)
ds = Dataset.from_list(rows).train_test_split(test_size=0.02, seed=SEED)
ds.save_to_disk("sft_data")
print(ds)
print(next(r["text"] for r in rows if r["source"] == "cpf")[:2500])
