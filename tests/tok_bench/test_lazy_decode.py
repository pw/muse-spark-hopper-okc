"""Part 2 (v12zp): the chat path skips decoding the rendered prompt when the engine gets ids. Differential test.

Builds the REAL OpenAIServingChat from one source tree (as e2e_real_class.py does: upstream's own mocks, the
checkpoint's tokenizer + Jinja template, multimodal, Jinja path) and records, per scenario, what
`_convert_to_internal_request` / `_process_messages` hand back (kind, sha256, length) plus how many times the tokenizer's
decode ran. Run it on stock and on the patched tree, then compare:
  test_lazy_decode.py run <tree> <ckpt_dir> <chat_template.jinja> <out.json> --text-repo <dir>
  test_lazy_decode.py compare <stock.json> <patched.json>
compare exits 0 when every scenario's output is identical on both trees AND the patched tree's decode counts are the
expected ones (0 where the engine gets ids, 1 where it needs the text); 1 on any difference; 2 if the runs were not fed
the same requests.
Scenarios: text-only turns 0/1/6 of a tool-calling conversation and of a plain one; the same turn twice (template
cache hit); an image request; a forced "needs the text after all" (prompt-id reuse refused after rendering, so the
fallback decode runs); continue_final_message (the assistant-prefix branch) with and without the forced fallback;
explicit input_ids; then the cache interplay: a text-only turn stores ids without text, and a later default-decode
`_process_messages` call on the same messages must still return the text (and stock's text).
"""
import hashlib
import importlib.util
import json
import os
import sys


def build(tree, ckpt, template):
    tree = os.path.abspath(tree)
    sys.path.insert(0, os.path.join(tree, "python"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common

    spec = importlib.util.spec_from_file_location(
        "upstream_test_serving_chat", os.path.join(tree, "test/registered/unit/entrypoints/openai/test_serving_chat.py"))
    ut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ut)
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.parser.jinja_template_utils import detect_jinja_template_content_format

    tok = common.load_tokenizer(ckpt, template)
    ut.reset_context()
    ut.publish(ut.ServerArgs(model_path="dummy", default_chat_template_kwargs=None), role="tokenizer")
    tm = ut._MockTokenizerManager()
    tm.model_config.is_multimodal = True
    tm.model_config.hf_config.architectures = ["MuseSparkForConditionalGeneration"]
    tm.tokenizer = tok
    tmpl = ut._MockTemplateManager()
    tmpl.chat_template_name = None
    tmpl.jinja_template_content_format = detect_jinja_template_content_format(tok.chat_template)
    chat = OpenAIServingChat(tm, tmpl)
    return chat, tok, common


class DecodeCounter:
    """Counts tokenizer.decode calls (the tokenizer object is shared, so wrap the bound method on the instance)."""

    def __init__(self, tok):
        self.n = 0
        inner = tok.decode

        def counted(*a, **k):
            self.n += 1
            return inner(*a, **k)
        tok.decode = counted


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def run(tree, ckpt, template, out, text_repo):
    chat, tok, common = build(tree, ckpt, template)
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    counter = DecodeCounter(tok)
    recs, bodies = {}, []

    def req_of(body):
        bodies.append(body)
        return ChatCompletionRequest.model_validate_json(body)

    def body_of(messages, tools=None, **extra):
        msgs = []
        for m in messages:
            m = dict(m)
            if "tool_calls" in m:
                m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"])))
                                   for c in m["tool_calls"]]
            msgs.append(m)
        body = dict(model="x", messages=msgs, max_tokens=220, temperature=0, **extra)
        if tools:
            body["tools"] = tools
        return json.dumps(body)

    def convert(name, body, force_text=False):
        req = req_of(body)
        saved = chat._can_reuse_text_only_prompt_ids
        if force_text:   # the request turns out to need the text after rendering
            chat._can_reuse_text_only_prompt_ids = lambda *a, **k: False
        before = counter.n
        try:
            adapted, _ = chat._convert_to_internal_request(req)
            if adapted.input_ids is not None:
                kind, payload = "input_ids", json.dumps(list(adapted.input_ids))
            else:
                kind, payload = "text", adapted.text
            recs[name] = dict(kind=kind, sha=sha(payload), n=len(payload), decodes=counter.n - before)
        except Exception as e:
            recs[name] = dict(kind="error", sha=repr(e)[:300], n=0, decodes=counter.n - before)
        finally:
            chat._can_reuse_text_only_prompt_ids = saved

    for label, tools_on in (("tools", True), ("plain", False)):
        per_turn, tools = common.conversation(tok, text_repo, seed=7, tools=tools_on)
        for t in (0, 1, 6):
            convert(f"{label}-turn{t}", body_of(per_turn[t], tools))
        convert(f"{label}-turn6-again", body_of(per_turn[6], tools))          # template cache hit
        convert(f"{label}-turn1-forced-text", body_of(per_turn[1], tools), force_text=True)
        # cache interplay: turn 3 converts text-only first (stores ids, maybe without text), then the default path
        convert(f"{label}-turn3", body_of(per_turn[3], tools))
        req = req_of(body_of(per_turn[3], tools))
        before = counter.n
        pm = chat._process_messages(req, True)
        recs[f"{label}-turn3-process-default"] = dict(kind="prompt", sha=sha(pm.prompt), n=len(pm.prompt),
                                                      ids_sha=sha(json.dumps(list(pm.prompt_ids))),
                                                      text_is_decode_of_ids=pm.prompt == tok.decode(list(pm.prompt_ids)),
                                                      decodes=counter.n - before - 1)
        convert(f"{label}-turn3-after-default", body_of(per_turn[3], tools))   # cache now holds the text

    # continue_final_message: the assistant-prefix branch
    per_turn, tools = common.conversation(tok, text_repo, seed=8, tools=False)
    cont = list(per_turn[1]) + [{"role": "assistant", "content": "Let me look at"}]
    extra = dict(continue_final_message=True, add_generation_prompt=False)
    convert("continue-final", body_of(cont, None, **extra))
    convert("continue-final-forced-text", body_of(cont, None, **extra), force_text=True)

    # an image request: the engine prompt is the text on both trees
    img = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                         {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]
    convert("image", json.dumps(dict(model="x", messages=img, max_tokens=8)))
    # explicit input_ids
    convert("input-ids", json.dumps(dict(model="x", messages=[{"role": "user", "content": "hi"}],
                                         input_ids=[1, 2, 3, 4], max_tokens=8)))

    info = dict(tree=os.path.abspath(tree), bodies_sha=sha("".join(bodies)))
    json.dump(dict(info=info, recs=recs), open(out, "w"), indent=1)
    for k, v in recs.items():
        print(f"{k:34s} {v['kind']:9s} n={v['n']:8d} decodes={v['decodes']}")


# Patched-tree decode counts: 0 where the engine takes ids (and no default-path call needs text), 1 where the
# request needs the text (forced fallback, image). The image request keeps stock's path, so its count is stock's.
EXPECTED_PATCHED_DECODES = {
    "turn0": 0, "turn1": 0, "turn6": 0, "turn6-again": 0, "turn1-forced-text": 1, "turn3": 0,
    "turn3-process-default": 1, "turn3-after-default": 0,
}


def compare(a, b):
    ra, rb = json.load(open(a)), json.load(open(b))
    if ra["info"]["bodies_sha"] != rb["info"]["bodies_sha"]:
        print("CANNOT COMPARE: the runs were not fed the same requests")
        return 2
    bad = []
    for k in sorted(set(ra["recs"]) | set(rb["recs"])):
        x, y = ra["recs"].get(k), rb["recs"].get(k)
        if x is None or y is None:
            bad.append((k, "missing"))
            continue
        fields = ("kind", "sha", "n") + (("ids_sha", "text_is_decode_of_ids") if "ids_sha" in x else ())
        if any(x.get(f) != y.get(f) for f in fields):
            bad.append((k, "output differs"))
        if x.get("text_is_decode_of_ids") is False or y.get("text_is_decode_of_ids") is False:
            bad.append((k, "default-path prompt is not decode(ids)"))
        suffix = k.split("-", 1)[1] if k.startswith(("tools-", "plain-")) else None
        if suffix in EXPECTED_PATCHED_DECODES and y["decodes"] != EXPECTED_PATCHED_DECODES[suffix]:
            bad.append((k, f"patched decodes {y['decodes']} != {EXPECTED_PATCHED_DECODES[suffix]}"))
        if k == "image" and y["decodes"] != x["decodes"]:
            bad.append((k, f"image decodes {x['decodes']} -> {y['decodes']}"))
        if k == "continue-final" and y["decodes"] != 0:
            bad.append((k, f"patched decodes {y['decodes']} != 0"))
        if k == "continue-final-forced-text" and y["decodes"] != 1:
            bad.append((k, f"patched decodes {y['decodes']} != 1"))
    stock_decodes = sum(v["decodes"] for v in ra["recs"].values())
    new_decodes = sum(v["decodes"] for v in rb["recs"].values())
    print(f"{len(ra['recs'])} scenarios; decode calls stock {stock_decodes} -> patched {new_decodes}; "
          f"{len(bad)} problems" + (": " + "; ".join(f"{k}: {why}" for k, why in bad[:6]) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], os.path.abspath(sys.argv[sys.argv.index("--text-repo") + 1]))
