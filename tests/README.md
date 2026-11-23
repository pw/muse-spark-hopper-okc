# CPU tests

All run on CPU. Each exits 0 on pass and 1 on a failure, and each has planted-bug controls that must fail.
`<tree>` is an SGLang checkout (v0.5.23, `297e54fd`) with `patch/muse-spark-hopper.diff` applied; `<base>` is the
same checkout without it. The tokenizer tests need the Muse Spark checkpoint's tokenizer files and chat template
(`<ckpt_dir>`, `<chat_template.jinja>`).

Chat-prompt path (`srt/entrypoints/openai/parallel_prompt_encode.py`, `serving_chat.py`):

```
python tests/tok_bench/test_rendered_encode.py <tree> <ckpt_dir> <chat_template.jinja>
python tests/tok_bench/test_trie_alternation.py <tree> <base>/python/sglang/srt/entrypoints/openai/parallel_prompt_encode.py <ckpt_dir> <chat_template.jinja>
python tests/tok_bench/test_trie_depth.py <tree>
python tests/tok_bench/test_lazy_decode.py run <tree> <ckpt_dir> <chat_template.jinja> patched.json --text-repo <dir>
python tests/tok_bench/test_lazy_decode.py run <base> <ckpt_dir> <chat_template.jinja> stock.json --text-repo <dir>
python tests/tok_bench/test_lazy_decode.py compare stock.json patched.json
```

Sequence parallelism on Hopper's fused symmetric-memory route (`srt/layers/layernorm_sp.py`), including 4 gloo ranks
with Torch's reference ops registered for CPU:

```
PYTHONPATH=<tree>/python python tests/sp_atp/test_sp_atp.py            # all checks
PYTHONPATH=<tree>/python python tests/sp_atp/test_sp_atp.py --plant floor   # one planted bug: must exit 1
```

Prefill all-gather op (`kernels/ops/communication/muse_spark_all_gather.py`):

```
python tests/gather_bench/test_all_gather_op.py <tree>/python/sglang/kernels/ops/communication/muse_spark_all_gather.py <base>/python/sglang/kernels/ops/communication/muse_spark_all_gather.py
python tests/gather_bench/test_all_gather_op.py <patched> <base> --mutant    # must exit 1
```

The GPU-side checks (kernel outputs against FP32 references, bitwise gather vs full GEMM, TP2 logprob probes) ran on
rented H100/H200 nodes and are described in README.md under "Why it is safe".
