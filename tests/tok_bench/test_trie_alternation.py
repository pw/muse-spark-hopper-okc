"""The trie-shaped _alternation (candidate worktree) must find exactly the spans of the flat longest-first
alternation (base module) on every text. Token sets: the checkpoint's 1,818 added tokens; synthetic sets with nested
prefixes, shared suffixes, regex metacharacters, one-character tokens, unicode. Texts: fuzz built from the tokens,
their pieces and filler. Control: a trie that ends a token BEFORE trying its children (shortest match) must differ.
usage: test_trie_alternation.py <candidate_worktree> <base_ppe.py> <ckpt_dir> <chat_template.jinja>   exit 1 on a diff
"""
import importlib.util
import random
import re
import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common

cand = common.load_ppe(sys.argv[1], name="ppe_cand")
spec = importlib.util.spec_from_file_location("ppe_base", sys.argv[2])
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
tok = common.load_tokenizer(sys.argv[3], sys.argv[4])
real = [t.content for t in tok._tokenizer.get_added_tokens_decoder().values() if t.content]
SETS = {
    "checkpoint": real,
    "nested": ["<a>", "<a><b>", "<a", "<", "<ab", "<abc>", "bc>", "c", "<a><b><c>"],
    "meta": ["a.b", "a*b", "(x)", "[y]", "a|b", "\\n", "^", "$", "a+", "?", "{1}", " ", "\n", "\t", "-", "]"],
    "single": list("abc<|>"),
    "unicode": ["<|é|>", "日本", "日本語", "🙂", "é", "é", "<|", "|>", "<|x|>"],
    "one": ["<|only|>"],
    "dupes": ["<x>", "<x>", "<xy>", "<x>"],
}
rng = random.Random(11)
fails = checks = 0


def spans(pattern, text):
    return [m.span() for m in pattern.finditer(text)]


def shortest_first(tokens):   # the control: end a token before trying its children
    trie = {}
    for token in tokens:
        node = trie
        for ch in token:
            node = node.setdefault(ch, {})
        node[""] = None

    def build(node):
        branches = ([""] if "" in node else []) + [re.escape(c) + build(k) for c, k in node.items() if c]
        return branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    return re.compile(build(trie))


for name, tokens in SETS.items():
    old, new, ctl = base._alternation(tokens), cand._alternation(tokens), shortest_first(tokens)
    pieces = list(tokens) + [t[:i] for t in tokens for i in range(1, len(t))] + [t[i:] for t in tokens for i in range(1, len(t))]
    filler = ["x", " ", "\n", "<", "|", ">", "ab", "é", "日", "(", ".", "def f():", "<|", "|>"]
    diff_ctl = 0
    n = 3000 if name != "checkpoint" else 6000
    for _ in range(n):
        text = "".join(rng.choice(pieces) if rng.random() < 0.6 else rng.choice(filler) for _ in range(rng.randrange(0, 40)))
        a, b = spans(old, text), spans(new, text)
        checks += 1
        if a != b:
            fails += 1
            if fails <= 5:
                print("DIFF", name, repr(text[:120]), a[:6], b[:6])
        if spans(ctl, text) != a:
            diff_ctl += 1
    for t in tokens:   # every token alone and doubled matches whole
        for text in (t, t + t, "x" + t + "y"):
            checks += 1
            if spans(old, text) != spans(new, text):
                fails += 1; print("DIFF token", name, repr(t))
    nested = any(a != b and b.startswith(a) for a in set(tokens) for b in set(tokens))
    print(f"{name}: {len(set(tokens))} tokens, control (shortest-first) differs on {diff_ctl} texts"
          + ("" if diff_ctl or not nested else "  <-- CONTROL DID NOT FIRE"))
    if nested and not diff_ctl:
        fails += 1
# the real rendered conversations, and the two-pass _added_spans
per_turn, tools = common.conversation(tok, sys.argv[1], seed=5)
text = tok.apply_chat_template(per_turn[-1], tokenize=False, add_generation_prompt=True, tools=tools, return_dict=False)
pb, pc = base._build_plan(tok), cand._build_plan(tok)
checks += 1
if base._added_spans(text, pb[2], pb[3]) != cand._added_spans(text, pc[2], pc[3]):
    fails += 1; print("DIFF _added_spans on a rendered conversation")
t0 = time.perf_counter(); [base._added_spans(text, pb[2], pb[3]) for _ in range(5)]; t_old = (time.perf_counter() - t0) / 5 * 1e3
t0 = time.perf_counter(); [cand._added_spans(text, pc[2], pc[3]) for _ in range(5)]; t_new = (time.perf_counter() - t0) / 5 * 1e3
print(f"scan of {len(text)} chars, {len(cand._added_spans(text, pc[2], pc[3]))} matches: flat {t_old:.2f} ms, trie {t_new:.2f} ms; pattern {len(pc[2].pattern)} chars")
print(f"{checks} checks, {fails} failed")
sys.exit(1 if fails else 0)
