"""Build the ICL validation set and few-shot pool (Problem 2).

refactor_dev.jsonl     : 40 refactoring tasks for prompt/model selection (never the test commits)
fewshot_train.jsonl    : 3 short training commits used as few-shot demonstrations
Same filters as prepare_data.py; the 50 test commits in refactor_eval.jsonl are excluded.
"""
import difflib, json, re
from datasets import Dataset, load_dataset

SEED, N_DEV, N_SHOTS = 42, 40, 3
RX = re.compile(r"\b(refactor|rename|extract|simplif|clean ?up|restructur|reorganiz|dedup|split\b.*\binto|move\b.*\bto)", re.I)


def n_hunks(ex):
    """Number of str_replace edits needed, or 0 if the commit fails the prepare_data.py filters."""
    old, new = ex["old_contents"], ex["new_contents"]
    try:
        compile(new, "x.py", "exec")
    except (SyntaxError, ValueError):
        return 0
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    groups = list(difflib.SequenceMatcher(None, a, b).get_grouped_opcodes(n=2))
    if not groups or len(groups) > 6:
        return 0
    cur = old
    for g in groups:
        o, n = "".join(a[g[0][1]:g[-1][2]]), "".join(b[g[0][3]:g[-1][4]])
        if not o or cur.count(o) != 1:
            return 0
        cur = cur.replace(o, n, 1)
    return len(groups) if cur == new else 0


with open("refactor_eval.jsonl", encoding="utf-8") as f:
    test_commits = {json.loads(l)["commit"] for l in f}

cpf = load_dataset("json", data_files="hf://datasets/bigcode/commitpackft/data/python/data.jsonl", split="train")
cpf = cpf.filter(lambda ex: bool(RX.search(ex["subject"])) and 200 < len(ex["old_contents"]) < 12000)

dev, shots = [], []
for ex in cpf.shuffle(seed=SEED):
    if ex["commit"] in test_commits:
        continue
    k = n_hunks(ex)
    if not k:
        continue
    if len(dev) < N_DEV:
        dev.append(ex)
    elif len(ex["old_contents"]) <= 1500 and k <= 2 and len(shots) < N_SHOTS:
        shots.append(ex)
    if len(dev) == N_DEV and len(shots) == N_SHOTS:
        break

Dataset.from_list(dev).to_json("refactor_dev.jsonl")
Dataset.from_list(shots).to_json("fewshot_train.jsonl")
print(f"dev={len(dev)} shots={len(shots)}; overlap with test: "
      f"{len({e['commit'] for e in dev + shots} & test_commits)}")
for s in shots:
    print("few-shot:", s["new_file"], "|", s["subject"])
