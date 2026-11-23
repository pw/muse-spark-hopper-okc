import sys, re, threading, importlib.util
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); import common; m = common.load_ppe(sys.argv[1], name="ppe_t")
flat = lambda toks: re.compile("|".join(re.escape(t) for t in sorted(set(toks), key=len, reverse=True)))
def deep(n, f):            # run f with ~n frames already on the stack
    return f() if n == 0 else deep(n - 1, f)
cases = {
  "single128": ["x" * 128], "single129": ["y" * 129], "single2000": ["z" * 2000],
  "chain128": ["a" * k for k in range(1, 129)], "chain129": ["b" * k for k in range(1, 130)],
  "chain600": ["c" * k for k in range(1, 601)], "mixed": ["<|t%d|>" % i for i in range(500)] + ["d" * 127, "d" * 128],
}
def check(name, toks):
    pat = deep(300, lambda: m._alternation(toks))
    text = "".join(toks) + " zz " + "".join(reversed(toks))
    a = [x.span() for x in pat.finditer(text)]; b = [x.span() for x in flat(toks).finditer(text)]
    return name, a == b, len(a)
with ThreadPoolExecutor(4) as ex:
    for name, ok, n in ex.map(lambda kv: check(*kv), cases.items()):
        print(f"{name:12s} spans_equal={ok} matches={n}")
