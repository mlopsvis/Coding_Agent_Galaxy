"""Agent loop + evaluation: base vs LoRA adapter, with/without in-context learning (ICL).

Usage (vLLM server must be running on --base-url):
    python agent_eval.py --modes base adapter base_icl adapter_icl --sandbox docker
"""
import argparse, difflib, json, os, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

DOCKER_IMAGE = "python:3.12-slim"
MAX_OBS_CHARS = 10000
SYSTEM = "You are a helpful assistant that can interact with a computer to solve tasks."
ICL_RULES = """

Follow this workflow strictly:
1. ALWAYS view a file with str_replace_editor(command="view") before editing it.
2. Make minimal edits with str_replace. Copy old_str EXACTLY from the view output (without the line-number prefix), including indentation. It must match exactly once.
3. Never rewrite whole files and never put code in chat; use the tools.
4. After editing, verify with bash: python -m py_compile <file>.
5. When done, call submit. Preserve existing behavior."""

MODES = {  # mode -> (served model name, use ICL)
    "base": ("qwen3-8b-base", False),
    "base_icl": ("qwen3-8b-base", True),
    "adapter": ("refactor", False),
    "adapter_icl": ("refactor", True),
    "grpo": ("refactor_grpo", False),
}

# ---------- Tools: identical to the training data (prepare_data.py) ----------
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
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


def task_prompt(path, subject):
    return (f"<uploaded_files>\n/testbed\n</uploaded_files>\nI've uploaded a python code repository in the "
            f"directory /testbed. Refactor {path}: {subject}\nMake minimal changes and preserve behavior.")


def cat_n(path, text, start=1, end=None):
    lines = text.splitlines()
    end = len(lines) if end in (None, -1) else min(end, len(lines))
    body = "\n".join(f"{i:6}\t{lines[i - 1]}" for i in range(max(1, start), end + 1))
    return f"Here's the result of running `cat -n` on {path}:\n{body}"


# ---------- ICL: one hand-written demonstration (not from the eval set) ----------
def _icl_example():
    path = "/testbed/shapes.py"
    old = "def area(w, h):\n    return w * h\n\n\ndef describe(w, h):\n    return 'area=' + str(w * h)\n"

    def call(i, name, args, text):
        return {"role": "assistant", "content": text, "tool_calls": [
            {"id": f"ex{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}

    def out(i, content):
        return {"role": "tool", "tool_call_id": f"ex{i}", "content": content}

    return [
        {"role": "user", "content": task_prompt(path, "Reuse area() inside describe()")},
        call(1, "str_replace_editor", {"command": "view", "path": path}, "Let me look at the file first."),
        out(1, cat_n(path, old)),
        call(2, "str_replace_editor", {"command": "str_replace", "path": path,
                                       "old_str": "    return 'area=' + str(w * h)\n",
                                       "new_str": "    return 'area=' + str(area(w, h))\n"}, ""),
        out(2, f"The file {path} has been edited."),
        call(3, "bash", {"command": f"python -m py_compile {path}"}, "Let me verify the file compiles."),
        out(3, "Your command ran successfully and did not produce any output."),
        call(4, "submit", {}, "The refactoring is complete."),
        out(4, "Submitted."),
    ]

ICL_EXAMPLE = _icl_example()


# ---------- Sandbox: per-task temp dir mounted as /testbed ----------
class ToolError(Exception):
    pass


class Sandbox:
    def __init__(self, files, mode):
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="refactor_eval_"))
        self.mode = mode
        self.history = {}
        for rel, content in files.items():
            p = self.host("/testbed/" + rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            self.write(p, content)

    def host(self, path):
        if not isinstance(path, str) or not path.startswith("/testbed"):
            raise ToolError("path must be an absolute path under /testbed")
        real = os.path.realpath(os.path.join(self.root, os.path.relpath(path, "/testbed")))
        if real != self.root and not real.startswith(self.root + os.sep):
            raise ToolError("path escapes /testbed")
        return real

    def read(self, p):
        with open(p, encoding="utf-8", newline="") as f:
            return f.read()

    def write(self, p, text):
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)

    def editor(self, a):
        cmd, vpath = a.get("command"), a.get("path")
        p = self.host(vpath)
        if cmd == "view":
            if os.path.isdir(p):
                files = sorted(os.path.relpath(os.path.join(d, f), self.root)
                               for d, _, fs in os.walk(p) for f in fs if "__pycache__" not in d)
                return "Files under " + vpath + ":\n" + "\n".join("/testbed/" + f for f in files)
            rng = a.get("view_range") or [1, -1]
            return cat_n(vpath, self.read(p), int(rng[0]), int(rng[1]))
        if cmd == "create":
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if os.path.exists(p):
                self.history.setdefault(p, []).append(self.read(p))
            self.write(p, a.get("file_text", ""))
            return f"File created successfully at: {vpath}"
        if cmd == "str_replace":
            text, old = self.read(p), a.get("old_str") or ""
            n = text.count(old) if old else 0
            if n != 1:
                raise ToolError(f"No replacement was performed. old_str matched {n} times in {vpath}; "
                                "it must match exactly once.")
            self.history.setdefault(p, []).append(text)
            self.write(p, text.replace(old, a.get("new_str") or "", 1))
            return f"The file {vpath} has been edited."
        if cmd == "insert":
            text = self.read(p)
            lines, k = text.splitlines(keepends=True), int(a["insert_line"])
            new = a.get("new_str") or ""
            new = new if new.endswith("\n") else new + "\n"
            self.history.setdefault(p, []).append(text)
            self.write(p, "".join(lines[:k]) + new + "".join(lines[k:]))
            return f"The file {vpath} has been edited."
        if cmd == "undo_edit":
            if not self.history.get(p):
                raise ToolError(f"No edit history found for {vpath}.")
            self.write(p, self.history[p].pop())
            return f"Last edit to {vpath} undone successfully."
        raise ToolError(f"Unknown command: {cmd}")

    def bash(self, a):
        cmd = a["command"]
        if self.mode == "docker":
            user = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "1000:1000"  # Windows has no uid
            argv = ["docker", "run", "--rm", "--network", "none", "--memory", "1g", "--cpus", "1",
                    "--pids-limit", "256", "--user", user,
                    "-v", f"{self.root}:/testbed", "-w", "/testbed", DOCKER_IMAGE, "bash", "-c", cmd]
            cwd, env = None, None
        else:  # local: NOT isolated -- only use on a disposable VM
            argv = ["bash", "-c", cmd.replace("/testbed", self.root)]
            cwd, env = self.root, {"PATH": os.environ.get("PATH", ""), "HOME": self.root}
        try:
            r = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=60)
        except subprocess.TimeoutExpired:
            return "Command timed out after 60 seconds."
        out = (r.stdout + r.stderr).replace(self.root, "/testbed")
        if not out.strip():
            out = ("Your command ran successfully and did not produce any output." if r.returncode == 0
                   else f"Command failed with exit code {r.returncode}.")
        return out

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)


# ---------- Agent loop ----------
def dispatch(sb, call, m):
    name = call.function.name
    try:
        args = json.loads(call.function.arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        return "Error: tool arguments are not valid JSON."
    if name not in TOOL_NAMES:
        return f"Error: unknown tool '{name}'. Available tools: {sorted(TOOL_NAMES)}."
    m["valid_calls"] += 1
    is_edit = name == "str_replace_editor" and args.get("command") in ("str_replace", "insert", "create")
    m["edits"] += is_edit
    try:
        if name == "submit":
            m["submitted"] = True
            return "Submitted."
        out = sb.bash(args) if name == "bash" else sb.editor(args)
        m["edits_ok"] += is_edit
        return out
    except KeyError as e:
        return f"Error: missing required argument {e}."
    except Exception as e:  # any tool failure is reported back to the model, not fatal
        return f"Error: {e}"


def compiles(text):
    try:
        compile(text, "<eval>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def run_task(client, model, icl, sandbox_mode, max_steps, ex):
    rel, old, new = ex["new_file"], ex["old_contents"], ex["new_contents"]
    sb = Sandbox({rel: old}, sandbox_mode)
    messages = [{"role": "system", "content": SYSTEM + (ICL_RULES if icl else "")}]
    if icl:
        messages += ICL_EXAMPLE
    messages.append({"role": "user", "content": task_prompt("/testbed/" + rel, ex["subject"])})

    m = dict(commit=ex["commit"], steps=0, calls=0, valid_calls=0, edits=0, edits_ok=0,
             submitted=False, no_tool_turns=0, error=None)
    t0 = time.time()
    try:
        for _ in range(max_steps):
            r = client.chat.completions.create(
                model=model, messages=messages, tools=TOOLS, temperature=0, max_tokens=2048,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            msg = r.choices[0].message
            calls = msg.tool_calls or []
            m["steps"] += 1
            entry = {"role": "assistant", "content": msg.content or ""}
            if calls:
                entry["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                    "name": c.function.name, "arguments": c.function.arguments}} for c in calls]
            messages.append(entry)
            if not calls:
                m["no_tool_turns"] += 1
                if m["no_tool_turns"] >= 2:
                    break
                messages.append({"role": "user", "content": "Continue using the tools. Call submit when done."})
                continue
            for c in calls:
                m["calls"] += 1
                obs = dispatch(sb, c, m)
                messages.append({"role": "tool", "tool_call_id": c.id, "content": obs[:MAX_OBS_CHARS]})
            if m["submitted"]:
                break
    except Exception as e:  # API errors (e.g. context overflow) end the episode but are recorded
        m["error"] = f"{type(e).__name__}: {e}"[:300]

    try:
        final = sb.read(sb.host("/testbed/" + rel))
    except OSError:
        final = ""
    sb.cleanup()
    sim = difflib.SequenceMatcher(None, final, new).ratio()
    sim_noop = difflib.SequenceMatcher(None, old, new).ratio()
    m.update(changed=final != old, compiles=compiles(final), exact=final.rstrip() == new.rstrip(),
             similarity=round(sim, 4), sim_gain=round(sim - sim_noop, 4),
             seconds=round(time.time() - t0, 1), trajectory=messages)
    return m


def summarize(rows):
    n = len(rows)
    tot = lambda k: sum(r[k] for r in rows)
    mean = lambda k: round(tot(k) / n, 4)
    return {
        "tasks": n,
        "tool_call_validity": round(tot("valid_calls") / max(1, tot("calls")), 4),
        "edit_success_rate": round(tot("edits_ok") / max(1, tot("edits")), 4),
        "submit_rate": mean("submitted"),
        "changed_and_compiles": round(sum(r["changed"] and r["compiles"] for r in rows) / n, 4),
        "exact_match": mean("exact"),
        "mean_similarity": mean("similarity"),
        "mean_sim_gain_vs_noop": mean("sim_gain"),
        "mean_steps": mean("steps"),
        "episodes_with_error": sum(1 for r in rows if r["error"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--eval-file", default="refactor_eval.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    with open(args.eval_file, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f][: args.limit]
    if args.sandbox == "docker":
        subprocess.run(["docker", "pull", "-q", DOCKER_IMAGE], check=True)
    else:
        print("WARNING: --sandbox local runs model-generated commands WITHOUT isolation.")
    os.makedirs(args.out, exist_ok=True)
    client = OpenAI(base_url=args.base_url, api_key="not-needed", timeout=300)

    summaries = {}
    for mode in args.modes:
        model, icl = MODES[mode]
        print(f"\n=== {mode}: model={model} icl={icl} tasks={len(tasks)} ===", flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(lambda ex: run_task(client, model, icl, args.sandbox, args.max_steps, ex), tasks))
        with open(f"{args.out}/{mode}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summaries[mode] = summarize(rows)
        print(json.dumps(summaries[mode], indent=2), flush=True)

    with open(f"{args.out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    keys = list(next(iter(summaries.values())))
    print("\n" + "metric".ljust(24) + "".join(m.ljust(14) for m in summaries))
    for k in keys:
        print(k.ljust(24) + "".join(str(summaries[m][k]).ljust(14) for m in summaries))


if __name__ == "__main__":
    main()
