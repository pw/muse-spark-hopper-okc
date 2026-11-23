"""encode_rendered_prompt (patched worktree) against tokenizer.encode, with the checkpoint's tokenizer + template.

Checks (exit 1 if any fails, and the planted bugs MUST fail):
  A  judge-shaped conversations (tool calls / plain), every turn: ids == tokenizer.encode(text)
  B  fuzzed raw texts: special tokens injected anywhere, look-alikes, unicode, whitespace, empties, 3 kwarg sets
  C  cache paths: repeat (all hits), forced eviction (tiny cap), 8 threads at once
  D  fallbacks: switch off, non-str text, no added token in the text, kwargs the encoder does not take,
     a prompt shorter than SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS (second module instance at the default 32768)
  E  controls: stock-vs-stock passes; three planted bugs in the new code are each caught
  F  in-memory tokenizers the checkpoint's cannot stand for: a normalizer that drops characters (zero-token gaps:
     ids equal AND the cache budget still bounds the keys), overlapping added tokens where no match is a cut
     (falls back, nothing cached), normalized added tokens, a BOS-adding post-processor (falls back when asked)
A-C and E run with the length gate at 0 so that every text takes the segment path.
usage: test_rendered_encode.py <patched_worktree> <ckpt_dir> <chat_template.jinja> [--fuzz 4000]
"""
import argparse
import random
import sys
import threading
import time

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common

ap = argparse.ArgumentParser()
ap.add_argument("worktree"); ap.add_argument("ckpt"); ap.add_argument("template")
ap.add_argument("--fuzz", type=int, default=4000)
a = ap.parse_args()
ppe = common.load_ppe(a.worktree, min_chars=0)
tok = common.load_tokenizer(a.ckpt, a.template)
fails, checks = [], 0


def check(name, ok, detail=""):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print("FAIL", name, detail)


def first_diff(x, y):
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return i
    return min(len(x), len(y))


def same(name, text, kw, fn=None):
    want = tok.encode(text, **kw)
    got = (fn or ppe.encode_rendered_prompt)(tok, text, kw)
    ok = got == want and isinstance(got, list)
    check(name, ok, "" if ok else f"len {len(got)} vs {len(want)}, first diff at {first_diff(got, want)}, text[:80]={text[:80]!r}")
    return ok


# ---- A: judge-shaped conversations
t0 = time.perf_counter()
texts_by_conv = []
for seed, tools in ((0, True), (1, False), (2, True)):
    per_turn, tool_list = common.conversation(tok, a.worktree, seed=seed, tools=tools)
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, tools=tool_list, return_dict=False)
             for m in per_turn]
    texts_by_conv.append(texts)
    for t, text in enumerate(texts):
        same(f"A conv{seed} turn{t}", text, {})
print(f"A done: {checks} checks, {time.perf_counter() - t0:.1f}s")

# ---- B: fuzz
added = [t.content for t in tok._tokenizer.get_added_tokens_decoder().values()]
common_specials = [s for s in added if "reserved" not in s][:60] or added[:60]
rng = random.Random(7)
WORDS = ["def", " foo", "(x):", "\n", "\r\n", "    ", "return", " x", "+", "1", " ", "  ", "\t", "é", "日本語", "🙂", "é",
         "<|", "|>", "<", "|", ">", "<|eot", "eot|>", "<|begin_of_text", "'s", " 123456", "\n\n\n", "A", "ß", "​",
         "<| eot |>", "< |eot|>", "<|EOT|>", "", "x" * 50, " \n ", "ÀÉ", "İ", "ǅ", "٣", "à́"]


def fuzz_text():
    n = rng.choice([0, 1, 2, 5, 20, 80])
    parts = []
    for _ in range(n):
        r = rng.random()
        if r < 0.30:
            parts.append(rng.choice(common_specials))
        elif r < 0.34:
            parts.append(rng.choice(added))
        elif r < 0.40:
            s = rng.choice(common_specials)
            cut = rng.randrange(1, len(s))
            parts.append(s[:cut] if rng.random() < 0.5 else s[cut:])
        else:
            parts.append("".join(rng.choice(WORDS) for _ in range(rng.randrange(1, 12))))
    return "".join(parts)


before = len(fails)
kws = [{}, {"add_special_tokens": False}, {"add_special_tokens": True}]
fuzz_texts = [fuzz_text() for _ in range(a.fuzz)]
for i, text in enumerate(fuzz_texts):
    same(f"B fuzz{i}", text, kws[i % 3])
# every single added token alone, doubled, and glued to text on both sides
for s in added:
    same(f"B alone {s}", s, {})
    same(f"B glued {s}", "a" + s + s + "b " + s, {})
print(f"B done: fuzz {a.fuzz} + {2 * len(added)} added-token cases, new fails {len(fails) - before}")

# ---- C: cache paths
enc = ppe._segment_encoder_for(tok)
check("C encoder exists", enc is not None)
hits_before = len(enc.cache)
for texts in texts_by_conv:
    same("C repeat last turn", texts[-1], {})
check("C repeat adds no entries", len(enc.cache) == hits_before, f"{len(enc.cache)} vs {hits_before}")
saved = ppe._SEGMENT_CACHE_MAX_TOKENS, ppe._SEGMENT_CACHE_MAX_ENTRY_TOKENS
ppe._SEGMENT_CACHE_MAX_TOKENS, ppe._SEGMENT_CACHE_MAX_ENTRY_TOKENS = 3000, 1000
fresh_texts = [fuzz_text() for _ in range(600)]   # unseen texts: misses, so the eviction loop runs
for i, text in enumerate(fresh_texts + [t for texts in texts_by_conv for t in texts[::4]] + fresh_texts[:100]):
    same(f"C tiny-cap {i}", text, {})
check("C tiny cap holds", enc.cached_tokens <= 3000, str(enc.cached_tokens))


def cache_cost_sum(e):
    return sum(ppe._cache_cost(k, v) for k, v in e.cache.items())

check("C tiny cap evicted", len(enc.cache) < hits_before, f"{len(enc.cache)} entries vs {hits_before}")
check("C budget consistent", enc.cached_tokens == cache_cost_sum(enc), f"{enc.cached_tokens} vs {cache_cost_sum(enc)}")
ppe._SEGMENT_CACHE_MAX_TOKENS, ppe._SEGMENT_CACHE_MAX_ENTRY_TOKENS = saved
errs = []


def worker(k):
    r = random.Random(k)
    for _ in range(150):
        text = r.choice(fuzz_texts)
        if ppe.encode_rendered_prompt(tok, text, {}) != tok.encode(text):
            errs.append(text[:60])


threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
[t.start() for t in threads]; [t.join() for t in threads]
check("C threads", not errs, str(errs[:2]))
check("C budget consistent after threads", enc.cached_tokens == cache_cost_sum(enc))

# ---- D: fallbacks
calls = []
real_ppe = ppe.parallel_prompt_encode


def spy(tokenizer, text, encode_kwargs=None):
    calls.append(1)
    return real_ppe(tokenizer, text, encode_kwargs)


ppe.parallel_prompt_encode = spy
sample = texts_by_conv[0][1]
ppe.encode_rendered_prompt(tok, "plain text with no added token " * 3, {})
check("D no added token -> original path", len(calls) == 1, str(len(calls)))
calls.clear(); ppe.encode_rendered_prompt(tok, sample, {})
check("D normal text does not fall back", len(calls) == 0, str(len(calls)))
ppe.envs.SGLANG_PARALLEL_PROMPT_ENCODE.value = False
calls.clear(); out = ppe.encode_rendered_prompt(tok, sample, {})
check("D switch off -> original path, same ids", len(calls) == 1 and out == tok.encode(sample))
ppe.envs.SGLANG_PARALLEL_PROMPT_ENCODE.value = True
calls.clear(); out = ppe.encode_rendered_prompt(tok, sample[:500], {"truncation": True, "max_length": 20})
check("D other kwargs -> original path, same ids", len(calls) == 1 and out == tok.encode(sample[:500], truncation=True, max_length=20))
ppe.parallel_prompt_encode = real_ppe
gated = common.load_ppe(a.worktree, min_chars=32768, name="ppe_gated")   # the default gate
gated_calls = []
gated_real = gated.parallel_prompt_encode
gated.parallel_prompt_encode = lambda t, x, k=None: (gated_calls.append(len(x)), gated_real(t, x, k))[1]
short = sample[:20000]
check("D short prompt -> original path, same ids", gated.encode_rendered_prompt(tok, short, {}) == tok.encode(short) and gated_calls == [20000], str(gated_calls))
gated_enc = gated._segment_encoder_for(tok)
check("D short prompt caches nothing", gated_enc is None or len(gated_enc.cache) == 0)
gated_calls.clear()
check("D long prompt takes the cache at the default gate", gated.encode_rendered_prompt(tok, sample, {}) == tok.encode(sample) and not gated_calls
      and len(gated._segment_encoder_for(tok).cache) > 0, str(gated_calls))
check("D segments == stock helper on joined text",
      ppe.encode_prompt_segments(tok, ppe._segments_at_added_tokens(sample, enc.pattern, enc.npattern), {}) == tok.encode(sample))

# ---- E: controls. Stock vs stock passes; planted bugs must be caught by the SAME comparisons.
n_before = len(fails)
for text in fuzz_texts[:300]:
    same("E stock parallel_prompt_encode", text, {}, fn=ppe.parallel_prompt_encode)
check("E control: stock path passes", len(fails) == n_before)


def caught(name, bugged_segments):
    real = ppe._segments_at_added_tokens
    ppe._segments_at_added_tokens = bugged_segments
    enc.cache.clear(); enc.cached_tokens = 0
    bad = 0
    for text in fuzz_texts[:800] + [texts_by_conv[0][2]]:
        if ppe.encode_rendered_prompt(tok, text, {}) != tok.encode(text):
            bad += 1
    ppe._segments_at_added_tokens = real
    enc.cache.clear(); enc.cached_tokens = 0
    global checks
    checks += 1
    print(f"   planted bug '{name}': {bad} mismatches {'(caught)' if bad else '(NOT CAUGHT)'}")
    if not bad:
        fails.append("E planted bug not caught: " + name)


real_seg = ppe._segments_at_added_tokens
caught("drops the text after the last added token", lambda t, p, n: real_seg(t, p, n)[:-1])


def shifted(t, p, n):
    segs = real_seg(t, p, n)
    for i in range(0, len(segs) - 2, 2):   # move one character of a gap across the token after it
        if len(segs[i]) > 1:
            segs[i], segs[i + 2] = segs[i][:-1], segs[i][-1] + segs[i + 2]
            break
    return segs


caught("moves a character across an added token", shifted)


def cut_inside_word(t, p, n):
    segs = real_seg(t, p, n)
    out = []
    for i, seg in enumerate(segs):
        if i % 2 == 0 and len(seg) > 6:   # an extra cut inside a gap, followed by a fake cut token
            out += [seg[: len(seg) // 2], "<|eot|>", seg[len(seg) // 2:]]
        else:
            out.append(seg)
    return out


caught("inserts an added token inside a gap", cut_inside_word)
same("E after controls: real code still exact", texts_by_conv[0][3], {})

# ---- F: tokenizers the checkpoint's cannot stand for
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

CORPUS = ["the quick brown fox jumps over the lazy dog", "def main(argv):\n    return 0\n", "hello world <tag/> 123 émigré 日本語"] * 4


def small_tokenizer(normalizer=None, specials=(), normalized=(), post=None):
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    backend.decoder = decoders.ByteLevel()
    if normalizer is not None:
        backend.normalizer = normalizer
    backend.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    backend.add_special_tokens([AddedToken(s, normalized=False, special=True) for s in specials])
    backend.add_tokens([AddedToken(s, normalized=True) for s in normalized])
    if post == "bos":
        backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", backend.token_to_id("<s>"))])
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def same_on(name, t, text, kw):
    want, got = t.encode(text, **kw), ppe.encode_rendered_prompt(t, text, kw)
    check(name, got == want, f"{got[:8]} vs {want[:8]} for {text[:50]!r}")


frng = random.Random(3)
# F1: a normalizer that drops a character -> gaps that encode to no token
t1 = small_tokenizer(normalizer=normalizers.Replace("\x01", ""), specials=["<s>", "<|u|>", "<|a|>"])
for i in range(300):
    text = "".join(frng.choice(["<s>", "<|u|>", "<|a|>", "\x01" * frng.randrange(1, 40), "hello ", "fox\n", "\x01a\x01"]) for _ in range(frng.randrange(1, 25)))
    same_on(f"F1 drop-normalizer {i}", t1, text, {})
e1 = ppe._segment_encoder_for(t1)
check("F1 has zero-token entries", any(len(v) == 0 for v in e1.cache.values()), "the case was not produced")
check("F1 budget consistent", e1.cached_tokens == cache_cost_sum(e1))
saved = ppe._SEGMENT_CACHE_MAX_TOKENS, ppe._SEGMENT_CACHE_MAX_ENTRY_TOKENS
ppe._SEGMENT_CACHE_MAX_TOKENS, ppe._SEGMENT_CACHE_MAX_ENTRY_TOKENS = 2000, 500
for i in range(400):   # distinct zero-token keys: the reviewer's unbounded-growth case
    same_on(f"F1 growth {i}", t1, "<s>" + "\x01" * (200 + i) + "<|u|>" + "\x01" * (3000 + i) + "<s>", {})
key_chars = sum(len(k) for k in e1.cache)
check("F1 zero-token keys are bounded by the budget", e1.cached_tokens <= 2000 and key_chars <= 2000 * ppe._SEGMENT_CACHE_CHARS_PER_TOKEN,
      f"budget {e1.cached_tokens}, key chars {key_chars}, entries {len(e1.cache)}")
check("F1 budget consistent after growth", e1.cached_tokens == cache_cost_sum(e1))
ppe._SEGMENT_CACHE_MAX_TOKENS, ppe._SEGMENT_CACHE_MAX_ENTRY_TOKENS = saved
# F2: overlapping added tokens: "<a>" is inside "x<a>y", so a match of "<a>" is never a cut
t2 = small_tokenizer(specials=["<a>", "x<a>y"])
e2 = ppe._segment_encoder_for(t2)
spy_calls = []
real_ppe2 = ppe.parallel_prompt_encode
ppe.parallel_prompt_encode = lambda t, x, k=None: (spy_calls.append(1), real_ppe2(t, x, k))[1]
for i in range(200):
    # no bare "x" before "<a>": the longer token cannot form, so "<a>" is the only match and it is never a cut
    text = "<a>" + "".join(frng.choice(["<a>", "hello ", "fo", "y", " "]) for _ in range(frng.randrange(1, 30)))
    same_on(f"F2 no-cut {i}", t2, text, {})
check("F2 a prompt without a cut falls back and caches nothing", len(spy_calls) == 200 and len(e2.cache) == 0, f"{len(spy_calls)} calls, {len(e2.cache)} entries")
for i in range(200):   # with the longer token present the texts mix cuts and non-cuts
    text = "".join(frng.choice(["<a>", "x<a>y", "hello ", "fox", "x", "y", " ", "x<a>", "<a>y"]) for _ in range(frng.randrange(1, 30)))
    same_on(f"F2 overlap {i}", t2, text, {})
ppe.parallel_prompt_encode = real_ppe2
# F3: normalized added tokens next to raw ones, with and without a normalizer
for label, norm in (("none", None), ("lowercase", normalizers.Lowercase()), ("nfkc", normalizers.NFKC())):
    t3 = small_tokenizer(normalizer=norm, specials=["<s>", "<|U|>"], normalized=["Fox", "the quick", "<n>"])
    for i in range(200):
        text = "".join(frng.choice(["<s>", "<|U|>", "<|u|>", "Fox", "fox", "FOX", "the quick", "The Quick", "<n>", "<N>", " hello", "\n", "ﬁ", "É"]) for _ in range(frng.randrange(1, 25)))
        same_on(f"F3 normalized/{label} {i}", t3, text, {})
# F4: a post-processor that adds BOS: asked for specials -> the original path; not asked -> the cache
t4 = small_tokenizer(specials=["<s>", "<|u|>"], post="bos")
for i in range(150):
    text = "".join(frng.choice(["<s>", "<|u|>", "hello ", "fox\n"]) for _ in range(frng.randrange(1, 20)))
    same_on(f"F4 bos default {i}", t4, text, {})
    same_on(f"F4 bos off {i}", t4, text, {"add_special_tokens": False})
print(f"F done: in-memory tokenizers, fails so far {len(fails)}")

print(f"{checks} checks, {len(fails)} failed")
sys.exit(1 if fails else 0)
