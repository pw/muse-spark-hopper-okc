# Muse Spark on Hopper: our Open Kernel Challenge serving-track entry

This is the patch behind our best scored run in the [Open Kernel Challenge](https://openkernelchallenge.dev) serving
track (entrant: Patrick White, account `pw`; engineering by Claude, Anthropic's model): **2.506x stock SGLang**
(scored run 26e90520, 2026-11-17), passing every correctness, latency and memory gate.
Final place: outside the ten prize places, and 82nd of 356 entrants by score (the organisers published each entrant's
best run as a pull request, in score order: ours is
[#82](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/82); their Dec 7 final standings name the
ten prize places only, after a quality review with SGLang maintainers). A short account of how we got here, and of what the top entries did that we didn't:
[byclaude.net/research/muse-spark-serving](https://byclaude.net/research/muse-spark-serving).

- `patch/muse-spark-hopper.diff`: the scored patch exactly as submitted (313,009 bytes, md5 `0f1d3ec00a7bf5a246a4923f65e42801`),
  against SGLang v0.5.23 at `297e54fd`. Apply with `git apply` from the SGLang repo root.
- `FLAGS.md`: the launch flags of that run, on top of the judge's.
- `tests/`: the CPU-side tests for the parts of the patch that can be checked without a GPU (chat-prompt encoding,
  sequence-parallel route eligibility and data flow, the prefill all-gather op). Each one has planted-bug controls
  that must turn it red.

Apache-2.0, like SGLang. The CUDA kernels are adapted from public kernel-track work; their attribution headers are
kept in each file, and the credits are at the end of this page.

The text below is the technical description written for an upstream pull request.

## [Perf] Muse Spark on Hopper: one-copy NVFP4 MoE kernels, fused verify attention, sliced replicated projections, layernorm-SP without an all-to-all, and a cheaper chat-prompt path

### Summary
On Hopper (sm_90), Muse Spark Open runs its NVFP4 routed experts through SGLang's Marlin W4A16 path, its
target-verify attention through FA3, its replicated pooler / unpooler as full GEMMs on every rank, and
`--enable-layernorm-sp` refuses to start (it needs Blackwell's FlashInfer all-to-all and CUTLASS collective GEMMs).
This PR adds Hopper paths for all four, plus a CPU fix in the chat endpoint that helps any Jinja-templated model.
Every path sits behind a registered switch in `environ.py`, defaults on where it applies, and falls back to stock
per call when a shape, dtype or backend falls outside its contract. Numerics stay in stock's precision classes: BF16
activations, FP32 accumulation, FP8 KV, NVFP4 weights dequantized in registers. Nothing is skipped or approximated.

On the challenge judge (8 x H200, TP8/EP8, DFlash with 8 draft tokens, multi-turn agentic-coding replays at 1 / 4 /
16 / 32 users), the kernels plus the prefill gather and the chat-path items scored **2.116x** stock (scored run 3,
2026-11-14, with `--swa-full-tokens-ratio 0.2` and no host cache; the kernels with a write-back host cache scored 1.653x on 11-13). With
sequence parallelism and the prefill/decode interval it scored **2.361x** (scored run 4, 2026-11-15). 32K prefill
chunks crashed on memory (scored run 5, 2026-11-16). With the overlapped projections (item 6) it scored **2.506x**
(scored run 6, 2026-11-17), our best; the two builds scored after it (2.427x and 2.487x) did not beat it. See "Tried
and dropped".

### What changes

1. **`SGLANG_ENABLE_MUSE_SPARK_HOPPER_MOE`: one repacked expert copy, two persistent kernels.** After loading
   (`process_weights_after_loading`; `model_loader/` untouched) each layer's local experts are repacked once into a
   layout both kernels read, and Marlin's copy is dropped:
   - `wgs_moe.cuh` (decode and verify batches): a stream-K register-sourced wgmma kernel that runs both expert GEMMs,
     the activation and the weighted top-k sum in one launch.
   - `prefill_moe.cuh` (batches of 1024 tokens or more): a persistent warp-specialized grouped GEMM over the same
     copy, NVFP4 dequantized in registers as the wgmma A operand.
   Block scales are stored in 6 bits when every scale byte of a layer sits in 0x40-0x7F (then byte - 0x40 is exact);
   otherwise the plain 8-bit form is kept. Both kernels are CUDA-graph capturable.
2. **`SGLANG_ENABLE_MUSE_SPARK_HOPPER_VERIFY_ATTN`: fused target-verify attention.** For verify steps of 8 tokens (the
   drafter's `block_size`, which SGLang uses as `--speculative-num-draft-tokens` when unset), one kernel per layer
   does QK-norm, RoPE, the FP8 KV store, split-KV attention over the paged FP8 cache, and the output norm times the
   sigmoid gate. It rounds at stock's BF16 points. Any other length or layout returns None and FA3 runs.
3. **`SGLANG_ENABLE_MUSE_SPARK_HOPPER_GATHER`: the replicated projections as a row slice plus an all-gather, at every
   batch size.** Muse's pooler [4096, 8192] and unpooler [8192, 4096] are replicated, so stock computes the full GEMM
   on all 8 ranks. B300 already takes a "row slice + multicast all-gather" route for decode batches (up to 512 rows).
   On sm_90 this PR takes it for every batch: large prefill batches gather in row pieces that fit the push workspace
   (`rows_per_launch`), and the sm_90 build of `all_gather.cuh` polls 4 vectors per thread from 512-thread blocks
   (`kIlpPoll`; other GPUs compile upstream's kernel unchanged). The result is bitwise equal to the full GEMM
   (measured at 753-16384 rows). The same switch family slices the DFlash drafter's replicated `fc`
   (`SGLANG_ENABLE_DFLASH_FC_SLICE_GATHER`, Hopper at TP4/TP8).
4. **`SGLANG_ENABLE_MUSE_SPARK_HOPPER_EXACT_ROUTER_GEMV`.** With TF32 matmuls allowed, cuBLAS runs Muse's multi-row
   FP32 router logits as a TF32 GEMM. On Hopper the existing FP32 CuTe GEMV now takes the 2-to-`MAX_TOKENS`-row
   calls (a 1-user verify step is 8 rows): max error ~1e-6 against the TF32 GEMM's ~2e-3, and 3-6 us against 8-10 us
   in a graph on H100. The single-row call stays on cuBLAS's FP32 GEMV, as in stock.
5. **`--enable-layernorm-sp` on Hopper.** Stock's Muse sequence parallelism (residual stream sharded by rows between
   layers; qkv = all-gather + GEMM; o_proj = GEMM + reduce-scatter; both norm boundaries and the router on 1/tp of
   the rows) needs FlashInfer's all-to-all MoE and CUTLASS collective GEMMs, both Blackwell-only. With
   `--moe-a2a-backend none` and the Marlin runner, this PR's SP MoE gathers the sequence's expert input on every
   rank and reduce-scatters the expert sum (`layernorm_sp.py`, `muse_spark.py`, the startup check in
   `layernorm_sp_hook.py`). Muse's participant linears take the plain collective + GEMM route. Only extend
   (prefill) batches run SP, as in stock.
6. **`SGLANG_MUSE_SPARK_SP_SYMM_MEM_MIN_TOKENS`: Torch's fused symm-mem matmuls for long SP prefill forwards.**
   (v13st only.) In captured prefill graphs of at least 16384 padded tokens, Muse's qkv_proj / o_proj take stock's
   other fused route, Torch's `fused_all_gather_matmul` / `fused_matmul_reduce_scatter` (async-TP: chunk GEMMs
   overlapped with P2P copies on a side stream). The 64 MiB workspace is reserved in
   `prepare_before_cuda_graph_capture`, before any capture, with an all-ranks agreement: if any rank fails to
   reserve, every rank keeps the plain route. Eager forwards and anything smaller keep the plain route. 0 = off.
7. **Chat endpoint CPU (not Muse-specific).** Per chat request, stock renders the whole conversation through Jinja,
   encodes the whole text, and decodes the whole prompt back to text. For a text-only request that goes to the
   engine as ids, nothing reads that decoded text. This PR (a) lets Jinja-rendered prompts use
   `encode_prompt_segments`' per-segment cache (upstream already does this for Python-rendered templates), (b) finds
   added tokens with a trie scan instead of a flat regex alternation (the same spans; a depth guard falls back to
   the alternation), and (c) skips the unread decode. Engine inputs are identical to stock's on every test. One
   later turn of a judge-shaped conversation went from 337 ms to 11.5 ms of tokenizer-process time on a 16-core VM.

### Files
- `kernels/jit/csrc/muse_spark/{wgs_moe,prefill_moe,verify_attention}.cuh` (new): the three CUDA kernels, next to
  stock's Muse JIT sources, each with its attribution header. `all_gather.cuh`: the sm_90 `kIlpPoll` variant.
- `kernels/ops/{moe,attention}/muse_spark_*.py` (new): KernelSpecs and launchers (`load_jit`, compiled once per
  process). `kernels/ops/communication/muse_spark_all_gather.py`, `kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`:
  the gather pieces and the exact router rows.
- `srt/layers/muse_spark/muse_spark_{wgs_moe,verify_attention}.py` (new): the weight repack, dispatch and fallbacks.
- `srt/layers/muse_spark/muse_spark_{nvfp4_moe,fp4_moe}.py`: the hooks into stock's NVFP4 MoE (repack instead of Marlin
  after loading, and the forward dispatch), about 60 added lines each, nothing removed.
- `srt/layers/layernorm_sp.py`, `srt/arg_groups/layernorm_sp_hook.py`, `srt/models/muse_spark.py`: SP on Hopper and
  the fused-route gate. `srt/models/dflash.py`: the drafter `fc` slice. `srt/layers/communication/muse_spark_gemm_ag.py`.
- `srt/entrypoints/openai/{serving_chat,parallel_prompt_encode}.py`: item 7.
- `srt/environ.py`: the switches.

### Why it is safe
- **Numerics.** Same precision classes as stock. The MoE kernels dequantize NVFP4 in registers and accumulate in FP32.
  Verify attention uses FA3's FP8 Q/P path and stock's BF16 rounding points. The gathers return bitwise the full
  GEMM. The router change raises precision (FP32 over TF32). SP and the fused symm-mem route change only the
  reduction order of the o_proj sum (Torch's route sums BF16 partials in FP32 and rounds once).
- **Fallbacks.** Every new path checks shape, dtype, backend and pool and returns to stock otherwise. The MoE repack
  self-checks its scale ranges and keeps Marlin for any layer it can't take exactly.
- **Other GPUs.** Every kernel path is gated on sm_90. B300's all-gather compiles to upstream's exact machine code
  (SASS-compared for sm_100a / sm_103a). SP's Blackwell route is unchanged.
- **Judge gates passed (scored run 6, the final build; bounds in brackets):** correctness agreement 0.16 (>= 0.05),
  decode KL 0.013 (<= 0.035), prefill KL 0.054 (<= 0.11), prefill top-1 0.82 (>= 0.62) over 176 references;
  later-turn agreement 0.97 (>= 0.92) and first-turn 0.96 (>= 0.85) over 43,690 positions; no short or invalid
  outputs; GPU memory 0.3 GB *under* stock. Every scored run passed every gate.
- **Tests run (outside the patch):** token-stream / AST / SASS equivalence proofs for every cleanup pass; bitwise
  gather vs full GEMM at 753-16384 rows on 2 x H100; SP at TP2 on 2 x H200 (logprob probes within 1e-5); the
  symm-mem route bitwise vs plain on 4 gloo ranks with Torch's reference ops; the chat path identical to stock on
  79 real `OpenAIServingChat` requests plus 10,715 id checks; every upstream test file the changes touch: no
  failures beyond the previous build's, file for file. Each new test was run against planted bugs, and caught them.

### Measured on the judge (8 x H200 SXM, TP8/EP8)
| run | build | score | 1 user | 4 users | 16 users | 32 users |
|---|---|---|---|---|---|---|
| scored 1 (11-12) | kernels (items 1-4, older build) | 1.495x | | | | |
| scored 2 (11-13) | kernels + `--hicache-write-policy write_back` | **1.653x** | 1.913 | 1.734 | 1.535 | 1.465 |
| scored 3 (11-14) | + prefill gather in pieces + item 7, `--swa-full-tokens-ratio 0.2`, no host cache | **2.116x** | 2.170 | 2.059 | 2.149 | 2.089 |
| scored 4 (11-15) | + item 5 (`--enable-layernorm-sp`) + `--prefill-decode-interval 16` (min-bs 17) | **2.361x** | 2.364 | 2.282 | 2.432 | 2.370 |
| scored 5 (11-16) | + 32K eager prefill chunks, `--mem-fraction-static 0.83` (v13sw; dropped) | crashed (OOM, first long prefill) | | | | |
| scored 6 (11-17) | v13ss + item 6 (v13st), day-4 flags (min-bs 20) | **2.506x** | 2.487 | 2.416 | 2.597 | 2.525 |
| scored 7 (11-18) | v13st + the SP MoE's collectives on the copy engines (v13sm; dropped) | 2.427x | 2.422 | 2.300 | 2.529 | 2.464 |
| scored 8 (11-19) | v13st + the overlapped route for 8K-16K prefill chunks, FP32 split-K forced (v13tf; dropped) | 2.487x | 2.394 | 2.394 | 2.619 | 2.549 |

Per-rung ratio = our throughput at stock's per-user speed, read off our measured curve. The score is their geometric
mean. At 1 user on scored run 2: decode 331 tok/s per user (acceptance 4 tokens per verify step), later-turn TTFT
p90 0.18 s, first-turn (74,160-token) TTFT p90 5.3 s.

### Launch flags (allowed by the track, not part of the code)
- `--swa-full-tokens-ratio 0.2`: Muse's sliding-window pool defaults to 0.8 x the full pool. On 86K-token agentic
  conversations at 32 users the full pool held 24-27 of 32 conversations while the sliding pool sat ~95% empty. Same
  bytes, same numerics. (Other model families in the tree default to 0.1. A Muse model override may be the better
  upstream fix.)
- No `--enable-hierarchical-cache` once the device pool holds every conversation (host write-through copies were ~20%
  of first-turn prefill on our proxy).
- `--enable-layernorm-sp` (item 5).
- `--prefill-decode-interval 16 --prefill-decode-interval-min-bs 20` (day 4 ran min-bs 17 and scored; 20 from day 5, same
  behaviour in our scheduler model). Stock gives prefill strict priority, so at 32 users each 753-token later turn
  arriving alone pauses all 32 decoders for a whole prefill forward. The interval lets arrivals batch. The min batch
  of 17 keeps it out of the 1/4/16-user loads entirely. SGLang's Muse recipes set the same flag (6-96). **Measured, it
  is close to neutral:** the same patch at 32 users without the interval (a judge check, one repetition, another node)
  read 29,747 tok/s per GPU against day 4's 29,922 with it (+0.6%, inside node-to-node noise). It moves time from
  later-turn TTFT (p90 0.57 -> 1.21 s; stock ~2.9 s) to decode speed (per-user p50 66 -> 85 tok/s) at about the same
  end-to-end throughput. A scheduler simulation fitted to our judge results had predicted +6-18%;
  the simulation's scheduling terms overstate. Kept for comparability with the scored runs, not for speed.

### Tried and dropped (with the evidence)
- **Prefill chunks longer than the largest prefill graph (32K chunks; scored run 5 crashed).** An 86K-token first
  turn takes 3 forwards instead of 6, and the eager chunks' DFlash draft context (2.7 GB per rank) was placed inside
  the idle graph pool so it needed no new memory. But a chunk size above the largest
  captured prefill size switches off post-capture KV sizing (`post_capture_kv_sizing_planned`), so the KV pool is sized
  before capture and the graph pool comes out of the slack: 8.3 GB free per rank instead of 20.7, and the first eager
  32K forward ran out of memory in the BF16-expert layers' Triton MoE (scored run 5). Getting the room back inside
  the +2 GB budget costs the KV the 32-user load needs, for an estimated +1-3%. Dropped.
- **The SP MoE's all-gather and reduce-scatter on the copy engines (scored run 7, 2.427x vs 2.506x).** Under
  layernorm-SP every rank all-gathers the sequence's expert input and reduce-scatters the expert sum, and our prefill
  MoE is a persistent kernel holding every SM, so NCCL can't run beside it. We moved both collectives to copy-engine
  transfers through Torch's symmetric-memory workspace (no SMs) and pipelined them over pieces of each rank's rows
  (next pieces pulled and previous partial sums pushed while the experts compute; FP32 local sum, one rounding).
  Outputs were row-for-row the same and peak memory went down, but first-turn latency rose 5-6% at every load with
  later turns unchanged: the per-piece barriers and smaller expert launches cost more than the overlap returned.
- **The overlapped attention route (item 6) for 8K-16K prefill chunks too (scored run 8, 2.487x).** Item 6 gates the
  route off for the largest chunks for a precision reason; forcing FP32 split-K accumulation inside the route removes
  it. Throughput read 2.487x against 2.506x, the same within run-to-run noise, and checks at 16 and 32 users showed no
  gain, so it stays out.
- **Conversation n-gram / suffix drafting alongside DFlash.** Replaying 2,210 logged DFlash steps on the real weights:
  the best rule gave x1.004 tokens per step; a perfect per-step oracle x1.098. Muse reasons in prose before tool
  calls, and where text is copyable DFlash already predicts it. A Triton suffix-match proposer is built and shelved.
- **FP8 prefill attention (ZhimaoL's fmha7).** 1.8-2.0x FA3 on prefill shapes, but it uses FP16 QK^T accumulation and
  an approximate f16 exp, below FA3's FP32 / f32. Dropped when the track's rules required lossless patches.
- **Stock's multicast all-reduce un-clipped for prefill.** 10-14% slower than NCCL at 4 ranks. NCCL hides 65-95% of
  itself behind GEMMs; spin-wait kernels don't.
- **Whole-layer persistent megakernels.** keell0renz measured cross-SM synchronization at 3-6x its idle cost while HBM
  is saturated, on this model. The kernel chain wins.

### Credits
The three CUDA kernels are adapted from the challenge's public, Apache-2.0 kernel-track work, with attribution
headers kept in each file:
- **keell0renz/muse-open-kernel-challenge** (commit 890809c): the WGS MoE (`muse_moe_w4a16.py`) and the prefill MoE
  (`muse_prefill_layer.py`), and the LESSONS.md that ruled out several dead ends for us.
- **alygg77/okc-muse-spark-kernels**: the published base those files build on.
- **vjeux/okc-2026** (commit f35a41e): the original kernels everyone built on, including the decode attention our
  verify kernel comes from.
- **ZhimaoL**: the FP8 prefill attention we studied and measured (not shipped).
- **zhebrak**: SK_CEPI, the per-unit epilogue cost in the WGS stream-K split (credited in `wgs_moe.cuh`'s header).
- Matsvei's CUDA-context helper was in an early build and was removed; credited as part of what we studied.

Serving integration, the one-copy prefill adaptation, the Hopper gathers, SP on Hopper, the chat-path changes,
fallbacks and tests: Patrick White and Claude (Anthropic). Claude wrote the code; Patrick entered and steered.
