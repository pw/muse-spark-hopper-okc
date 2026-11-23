"""Stand-ins for timing SGLang's chat prompt path on a CPU box, with the checkpoint's own tokenizer and template.

load_ppe(path) imports the REAL python/sglang/srt/entrypoints/openai/parallel_prompt_encode.py from a worktree with
a two-attribute stand-in for sglang.srt.environ.envs (the module reads nothing else from sglang).
conversation(...) builds an agentic-coding-shaped chat: system + tools + one long first user turn of real source
code, then (assistant with a tool call, tool result) pairs. Judge shape 2026-11-12: first 74160 tokens, 753 new per
turn, 13 turns, 220 output tokens.
"""
import glob
import importlib.util
import os
import random
import sys
import types


class _Env:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def load_ppe(worktree, min_chars=32768, enabled=True, name="ppe"):
    envs = types.SimpleNamespace(
        SGLANG_PARALLEL_PROMPT_ENCODE=_Env(enabled),
        SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS=_Env(min_chars),
    )
    for mod in ("sglang", "sglang.srt"):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    env_mod = types.ModuleType("sglang.srt.environ")
    env_mod.envs = envs
    sys.modules["sglang.srt.environ"] = env_mod
    path = os.path.join(worktree, "python/sglang/srt/entrypoints/openai/parallel_prompt_encode.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tokenizer(ckpt, template_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ckpt)
    with open(template_path) as f:
        tok.chat_template = f.read()
    return tok


def source_text(repo, seed=0):
    files = sorted(glob.glob(os.path.join(repo, "python/sglang/srt/**/*.py"), recursive=True))
    random.Random(seed).shuffle(files)
    for path in files:
        with open(path, errors="replace") as f:
            yield os.path.relpath(path, repo), f.read()


TOOLS = [
    {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(props)[:1]}}}
    for name, desc, props in [
        ("read_file", "Read a file from the repository.", {"path": {"type": "string"}, "start": {"type": "integer"}}),
        ("write_file", "Write a file.", {"path": {"type": "string"}, "content": {"type": "string"}}),
        ("run_shell", "Run a shell command and return its output.", {"command": {"type": "string"}}),
        ("grep", "Search the repository.", {"pattern": {"type": "string"}, "path": {"type": "string"}}),
        ("apply_patch", "Apply a unified diff.", {"diff": {"type": "string"}}),
    ]
]


def take_tokens(tok, pieces, n_tokens):
    """Concatenate (name, text) pieces until the text holds about n_tokens tokens; returns the text."""
    out, have = [], 0
    for name, text in pieces:
        block = f"### {name}\n```python\n{text}\n```\n"
        ids = tok.encode(block, add_special_tokens=False)
        if have + len(ids) > n_tokens:
            block = tok.decode(ids[: max(0, n_tokens - have)])
            out.append(block)
            break
        out.append(block)
        have += len(ids)
    return "".join(out)


def conversation(tok, repo, first=74160, new=753, turns=13, seed=0, tools=True):
    """Returns (messages_per_turn, tools): messages_per_turn[t] is the request body's messages at turn t."""
    src = source_text(repo, seed)
    system = "You are a coding agent working in a repository. Use the tools. Think step by step, then act."
    first_text = "Here is the repository state. Fix the failing test.\n\n" + take_tokens(tok, src, first - 400)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": first_text}]
    per_turn = [list(msgs)]
    rng = random.Random(seed + 1)
    for t in range(1, turns):
        thought = take_tokens(tok, src, 150)
        call_id = f"call_{seed}_{t}"
        if tools:
            msgs.append({"role": "assistant", "content": "I will look at this next.\n" + thought, "tool_calls": [
                {"id": call_id, "type": "function", "function": {
                    "name": "read_file", "arguments": {"path": "src/file_%d.py" % t, "start": rng.randrange(900)}}}]})
            msgs.append({"role": "tool", "tool_call_id": call_id, "content": take_tokens(tok, src, new - 60)})
        else:
            msgs.append({"role": "assistant", "content": "I will look at this next.\n" + thought})
            msgs.append({"role": "user", "content": take_tokens(tok, src, new - 60)})
        per_turn.append(list(msgs))
    return per_turn, (TOOLS if tools else None)
