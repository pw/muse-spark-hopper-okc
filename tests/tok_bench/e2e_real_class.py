"""The REAL OpenAIServingChat from a source tree, with the checkpoint's tokenizer and Jinja template, on
judge-shaped chat requests: what does `_convert_to_internal_request` hand the engine, and how long does it take?

The serving object is built the way upstream's own unit tests build it (their _MockTokenizerManager /
_MockTemplateManager from <tree>/test/registered/unit/entrypoints/openai/test_serving_chat.py), with the tokenizer
replaced by the real one, the model marked multimodal with Muse's architecture name, and the Jinja path selected
(chat_template_name None, content format detected from the template as the server does).
Writes one row per (shape, conversation, turn): kind (input_ids | text), sha256 of what is sent, its length, ms for
request validation and for the conversion. Run it on two trees and compare the files with --compare.
  e2e_real_class.py run <tree> <ckpt_dir> <chat_template.jinja> <out.json> --text-repo <dir> [--convs 3]
      --text-repo: where the conversations' source-code text comes from. It must be the SAME directory for the two
      trees being compared (the tree under test itself differs between them, so it cannot be the text source).
  e2e_real_class.py compare <a.json> <b.json>      exit 0 = same kinds and hashes everywhere, 1 = a difference
Needs a venv with CPU torch + SGLang's light dependencies.
"""
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time


def run(tree, ckpt, template, out, convs, text_repo):
    tree = os.path.abspath(tree)
    sys.path.insert(0, os.path.join(tree, "python"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common

    spec = importlib.util.spec_from_file_location(
        "upstream_test_serving_chat", os.path.join(tree, "test/registered/unit/entrypoints/openai/test_serving_chat.py"))
    ut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ut)
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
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
    info = dict(tree=tree, content_format=tmpl.jinja_template_content_format, lossy=chat._prompt_text_round_trip_is_lossy,
                auto_specials=chat._tokenizer_auto_adds_specials, spec=chat.chat_encoding_spec)
    print("serving object:", info)

    def request_body(messages, tools):
        msgs = []
        for m in messages:
            m = dict(m)
            if "tool_calls" in m:   # the wire format carries arguments as a JSON string
                m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"])))
                                   for c in m["tool_calls"]]
            msgs.append(m)
        body = dict(model="x", messages=msgs, stream=True, max_tokens=220, temperature=0)
        if tools:
            body["tools"] = tools
        return json.dumps(body)

    rows = []
    shapes = [("long-first", dict(tools=True)), ("long-first-plain", dict(tools=False))]
    for shape, kw in shapes:
        for c in range(convs):
            per_turn, tools = common.conversation(tok, text_repo, seed=100 + c, **kw)
            for t, messages in enumerate(per_turn):
                body = request_body(messages, tools)
                t0 = time.perf_counter(); req = ChatCompletionRequest.model_validate_json(body); t_val = (time.perf_counter() - t0) * 1e3
                t0 = time.perf_counter(); adapted, _ = chat._convert_to_internal_request(req); t_conv = (time.perf_counter() - t0) * 1e3
                if adapted.input_ids is not None:
                    kind, payload, n = "input_ids", json.dumps(list(adapted.input_ids)), len(adapted.input_ids)
                else:
                    kind, payload, n = "text", adapted.text, len(adapted.text)
                rows.append(dict(shape=shape, conv=c, turn=t, kind=kind, n=n, sha=hashlib.sha256(payload.encode()).hexdigest(),
                                 validate_ms=round(t_val, 2), convert_ms=round(t_conv, 2), body_bytes=len(body),
                                 body_sha=hashlib.sha256(body.encode()).hexdigest()))
    # one request WITH an image: the engine prompt must be the text
    img = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                         {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]
    try:
        req = ChatCompletionRequest.model_validate_json(json.dumps(dict(model="x", messages=img, max_tokens=8)))
        adapted, _ = chat._convert_to_internal_request(req)
        kind = "input_ids" if adapted.input_ids is not None else "text"
        payload = json.dumps(list(adapted.input_ids)) if kind == "input_ids" else adapted.text
        rows.append(dict(shape="image", conv=0, turn=0, kind=kind, n=len(payload), sha=hashlib.sha256(payload.encode()).hexdigest(),
                         validate_ms=0, convert_ms=0, body_bytes=0))
    except Exception as e:   # the same on both trees or the comparison shows it
        rows.append(dict(shape="image", conv=0, turn=0, kind="error", n=0, sha=repr(e)[:200], validate_ms=0, convert_ms=0, body_bytes=0))
    info["bodies_sha"] = hashlib.sha256("".join(r.pop("body_sha") for r in rows if "body_sha" in r).encode()).hexdigest()
    json.dump(dict(info=info, rows=rows), open(out, "w"), indent=0)
    later = [r for r in rows if r["turn"] > 0 and r["shape"] != "image"]
    first = [r for r in rows if r["turn"] == 0 and r["shape"] != "image"]
    print(f"{len(rows)} rows; kinds {sorted(set(r['kind'] for r in rows))}; "
          f"first turn convert median {statistics.median(r['convert_ms'] for r in first):.0f} ms, "
          f"later turns convert median {statistics.median(r['convert_ms'] for r in later):.1f} ms "
          f"(validate {statistics.median(r['validate_ms'] for r in later):.1f} ms, body {later[0]['body_bytes']} B)")


def compare(a, b):
    ra, rb = json.load(open(a)), json.load(open(b))
    key = lambda r: (r["shape"], r["conv"], r["turn"])
    if ra["info"]["bodies_sha"] != rb["info"]["bodies_sha"]:
        print("CANNOT COMPARE: the two runs were not sent the same request bodies")
        return 2
    da, db = {key(r): r for r in ra["rows"]}, {key(r): r for r in rb["rows"]}
    bad = [k for k in sorted(set(da) | set(db)) if k not in da or k not in db or (da[k]["kind"], da[k]["sha"], da[k]["n"]) != (db[k]["kind"], db[k]["sha"], db[k]["n"])]
    print(f"{len(da)} vs {len(db)} rows, {len(bad)} differ" + (f": first {bad[:3]}" if bad else ""))
    for name in ("first", "later"):
        sel = (lambda r: r["turn"] == 0) if name == "first" else (lambda r: r["turn"] > 0)
        ma = statistics.median(r["convert_ms"] for r in ra["rows"] if sel(r) and r["shape"] != "image")
        mb = statistics.median(r["convert_ms"] for r in rb["rows"] if sel(r) and r["shape"] != "image")
        print(f"  {name} turns, convert median: {ma:.1f} ms -> {mb:.1f} ms")
    return 1 if bad or len(da) != len(db) else 0


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    convs = int(sys.argv[sys.argv.index("--convs") + 1]) if "--convs" in sys.argv else 3
    run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], convs, os.path.abspath(sys.argv[sys.argv.index("--text-repo") + 1]))
