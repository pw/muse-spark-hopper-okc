"""CPU checks for v13st: Muse SP participants on Torch's fused symm-mem route above a token floor.

Run with the SGLang tree on PYTHONPATH (no -I: PYTHONPATH must apply):
  PYTHONPATH=<tree>/python .venv-srv/bin/python harness/sp_atp/test_sp_atp.py [--plant floor|guard|rsbytes|perturb|capture|agree]

What it checks (exit 0 = all pass, 1 = a check failed):
  1. eligibility truth table for a token-floor participant: floor, capture-only (eager forwards refused), reservation
     present and large enough, no token count; stock participants (no floor) unchanged while nothing is reserved and
     held to the reservation once one exists; `_sp_fused_matmul=False` wins; CUTLASS participants untouched;
  2. reserve_sp_symm_mem_workspace: Muse's real shapes at TP8 / 16384 tokens reserve 64 MiB with one workspace call;
     none for TP1 / no opt-in / no fused ops / 0 tokens; an allocation failure leaves the route off;
  3. 4 gloo ranks: (a) rank 1 failing its allocation leaves EVERY rank at 0 (MIN agreement), a clean run reserves the
     same bytes on all; (b) column (all-gather + matmul) and row (matmul + reduce-scatter) participants give the SAME
     output on the fused route (Torch's own reference fallbacks registered for CPU) and the plain route through our
     call sites, 7 token counts x {reserved+capturing, too-small reservation, eager}, and the fused op is called exactly
     when the rules say; (c) a quantized row-parallel layer (qweight, no weight) runs the SP row path (the bug the
     11-14 review found) and matches the plain route.
--plant reruns with a planted bug that must turn the run red (the control).
"""
import argparse
import os
import sys
import types

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

PLANT = None
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg, flush=True)


def apply_plant(sp):
    if PLANT == "floor":  # the floor is ignored
        orig = sp.sp_fused_matmul_eligible

        def elig(linear, *, num_tokens=None, workspace_bytes=0):
            return orig(linear, num_tokens=10**9, workspace_bytes=workspace_bytes)

        sp.sp_fused_matmul_eligible = elig
    elif PLANT == "guard":  # the reservation guard is ignored
        orig = sp.sp_fused_matmul_eligible

        def elig(linear, *, num_tokens=None, workspace_bytes=0):
            return orig(linear, num_tokens=num_tokens, workspace_bytes=0)

        sp.sp_fused_matmul_eligible = elig
    elif PLANT == "rsbytes":  # sizes every reduce-scatter as an all-gather
        orig = sp._sp_symm_mem_bytes
        sp._sp_symm_mem_bytes = lambda rows, width, es, *, reduce_scatter: orig(rows, width, es, reduce_scatter=False)
    elif PLANT == "capture":  # the capture condition is ignored
        real = sp.get_flags

        class _F:
            def __getattr__(self, k):
                v = getattr(real(), k)
                if k == "dp":
                    return types.SimpleNamespace(capturing_prefill_graph=True)
                return v

        sp.get_flags = lambda: _F()
    elif PLANT == "agree":  # each rank keeps its own outcome (no MIN agreement)
        sp.torch.distributed.all_reduce = lambda *a, **k: None
    elif PLANT == "norestore":  # the guard sets the flag and never restores it
        import contextlib

        @contextlib.contextmanager
        def leaky(linear):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            yield

        sp._full_precision_bf16_reduction = leaky
    elif PLANT == "noguard":  # floor participants' fused GEMMs keep Torch's BF16 split-K reduction default
        import contextlib

        sp._full_precision_bf16_reduction = lambda linear: contextlib.nullcontext()


class FakeGroup:
    def __init__(self, world, rank, pg=None, name="tp"):
        self.world_size = world
        self.rank_in_group = rank
        self.device_group = pg if pg is not None else types.SimpleNamespace(group_name=name)
        self.cpu_group = self.device_group

    def all_gather_into_tensor(self, out, inp):
        dist.all_gather_into_tensor(out, inp, group=self.device_group)

    def reduce_scatter_tensor(self, out, inp):
        full = inp.clone()
        dist.all_reduce(full, group=self.device_group)
        out.copy_(full.chunk(self.world_size)[self.rank_in_group])


class FakeQuantMethod:  # stands in for GPTQ / AWQ: the layer has qweight, no weight
    def apply(self, layer, x, bias=None):
        return x @ layer.qweight.t()


def make_linear(cls, out_f, in_f, tp_group, dtype=torch.bfloat16, floor=None, plain=False, quantized=False,
                full_in=None, full_out=None):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    lin = cls.__new__(cls)
    torch.nn.Module.__init__(lin)
    w = torch.nn.Parameter(torch.randn(out_f, in_f, dtype=dtype) * 0.05, requires_grad=False)
    if quantized:
        lin.qweight = w
        lin.quant_method = FakeQuantMethod()
    else:
        lin.weight = w
        lin.quant_method = UnquantizedLinearMethod()
    lin.bias = None
    lin.tp_group = tp_group
    lin.input_size = full_in if full_in is not None else in_f
    lin.output_size = full_out if full_out is not None else out_f
    lin.params_dtype = dtype
    if floor is not None:
        lin._sp_fused_matmul_min_tokens = floor
    if plain:
        lin._sp_fused_matmul = False
    return lin


def guard_contract_checks(sp):
    """The FP32-reduction guard: off inside for a floor participant, the exact prior pair restored after (also on an
    exception and from the (False, False) state), a no-op for a participant without a floor."""
    m = torch.backends.cuda.matmul
    floor_lin = types.SimpleNamespace(_sp_fused_matmul_min_tokens=8192)
    stock_lin = types.SimpleNamespace()
    pair = lambda: (m.allow_bf16_reduced_precision_reduction, m.allow_bf16_reduced_precision_reduction_split_k)
    for start in ((True, True), (False, True), (False, False)):
        m.allow_bf16_reduced_precision_reduction = start
        with sp._full_precision_bf16_reduction(floor_lin):
            inside = pair()
        check(inside == (False, start[1]), f"guard from {start}: inside {inside}, want (False, {start[1]})")
        check(pair() == start, f"guard from {start}: after {pair()}")
        try:
            with sp._full_precision_bf16_reduction(floor_lin):
                raise KeyError("planted")
        except KeyError:
            pass
        check(pair() == start, f"guard from {start}: after an exception {pair()}")
        with sp._full_precision_bf16_reduction(stock_lin):
            check(pair() == start, f"no-floor participant changed the flag from {start} to {pair()}")
    m.allow_bf16_reduced_precision_reduction = True


def single_process_checks():
    import sglang.srt.layers.layernorm_sp as sp
    from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear

    apply_plant(sp)
    guard_contract_checks(sp)
    from sglang.srt.environ import envs

    check(envs.SGLANG_MUSE_SPARK_SP_SYMM_MEM_MIN_TOKENS.get() == 8192,
          f"default token floor {envs.SGLANG_MUSE_SPARK_SP_SYMM_MEM_MIN_TOKENS.get()}, want 8192")
    sp._HAS_TORCH_SYMM_MEM_FUSED = True
    g8 = FakeGroup(8, 0)
    sp.get_parallel = lambda: types.SimpleNamespace(tp_group=g8)
    if PLANT != "agree":
        sp.torch.distributed.all_reduce = lambda *a, **k: None  # single process: the MIN agreement is a no-op
    flags = sp.get_flags().dp

    # --- 1. eligibility truth table (floor participant, reservation 64 MiB, inside capture)
    lin = make_linear(ColumnParallelLinear, 2304, 8192, g8, floor=8192)
    sp._sp_symm_mem_workspace_bytes = 64 << 20
    flags.capturing_prefill_graph = True
    shard16k = 2048 * 8192 * 2
    rows = [
        (dict(num_tokens=16384, workspace_bytes=shard16k), True, "16384 tokens within reservation"),
        (dict(num_tokens=8192, workspace_bytes=1024 * 8192 * 2), True, "exactly at the floor"),
        (dict(num_tokens=8704, workspace_bytes=1088 * 8192 * 2), True, "the 8704 bucket (a 74,160-token prompt's tail)"),
        (dict(num_tokens=8184, workspace_bytes=1023 * 8192 * 2), False, "below the floor"),
        (dict(num_tokens=760, workspace_bytes=95 * 8192 * 2), False, "a 753-token later turn"),
        (dict(num_tokens=None, workspace_bytes=0), False, "no token count given"),
        (dict(num_tokens=40000, workspace_bytes=5000 * 8192 * 2 * 2), False, "needs more than the reservation"),
    ]
    for kw, want, label in rows:
        got = sp.sp_fused_matmul_eligible(lin, **kw)
        check(got == want, f"eligibility [{label}]: got {got}, want {want}")
    flags.capturing_prefill_graph = False
    check(not sp.sp_fused_matmul_eligible(lin, num_tokens=16384, workspace_bytes=shard16k),
          "eligibility in an eager (not captured) forward must be False")
    flags.capturing_prefill_graph = True
    sp._sp_symm_mem_workspace_bytes = 0
    check(not sp.sp_fused_matmul_eligible(lin, num_tokens=16384, workspace_bytes=shard16k),
          "eligibility without any reservation must be False")
    stock = make_linear(ColumnParallelLinear, 2304, 8192, g8)  # no floor attribute: stock behaviour
    check(sp.sp_fused_matmul_eligible(stock), "stock participant (no floor, no reservation) eligible with no kwargs")
    check(sp.sp_fused_matmul_eligible(stock, num_tokens=8, workspace_bytes=10**12),
          "stock participant ignores shape while nothing is reserved")
    flags.capturing_prefill_graph = False
    check(sp.sp_fused_matmul_eligible(stock, num_tokens=8, workspace_bytes=0), "stock participant ignores capture")
    flags.capturing_prefill_graph = True
    sp._sp_symm_mem_workspace_bytes = 64 << 20
    check(not sp.sp_fused_matmul_eligible(stock, num_tokens=40000, workspace_bytes=(64 << 20) + 1),
          "once a reservation exists, a stock Torch-route call that does not fit is refused")
    check(sp.sp_fused_matmul_eligible(stock, num_tokens=40000, workspace_bytes=64 << 20),
          "a stock call that fits the reservation stays eligible")
    off = make_linear(ColumnParallelLinear, 2304, 8192, g8, plain=True)
    check(not sp.sp_fused_matmul_eligible(off, num_tokens=16384, workspace_bytes=0), "_sp_fused_matmul=False wins")
    cut = make_linear(ColumnParallelLinear, 2304, 8192, g8, floor=8192)
    cut._sp_use_cutlass = True
    flags.capturing_prefill_graph = False
    check(sp.sp_fused_matmul_eligible(cut, num_tokens=8, workspace_bytes=10**12),
          "a CUTLASS participant (Blackwell) is untouched by the floor / capture / reservation rules")
    flags.capturing_prefill_graph = False

    # --- 2. reservation sizing + failure handling
    calls = []
    import torch.distributed._symmetric_memory as tsm
    orig_ws = tsm.get_symm_mem_workspace
    tsm.get_symm_mem_workspace = lambda group_name, min_size: calls.append((group_name, min_size))
    try:
        heads, kv, hd = 128, 16, 128
        n_qkv_local = (heads * hd + 2 * kv * hd + heads * hd) // 8
        qkv = make_linear(ColumnParallelLinear, n_qkv_local, 8192, g8, floor=8192, full_out=n_qkv_local * 8)
        oproj = make_linear(RowParallelLinear, 8192, 1024, g8, floor=8192, full_in=8192)
        unmarked = make_linear(ColumnParallelLinear, 64, 64, g8)
        got = sp.reserve_sp_symm_mem_workspace([unmarked, qkv, oproj], 16384)
        check(got == 64 << 20, f"Muse TP8/16384 reservation = {got} bytes, want {64 << 20}")
        check(calls == [("tp", 64 << 20)], f"one workspace call with 64 MiB, got {calls}")
        check(sp._sp_symm_mem_workspace_bytes == 64 << 20, "module reservation recorded")
        got_odd = sp.reserve_sp_symm_mem_workspace([qkv, oproj], 16383)  # pads to 16384
        check(got_odd == 64 << 20, f"16383 tokens pads to the same rows, got {got_odd}")
        calls.clear()
        check(sp.reserve_sp_symm_mem_workspace([unmarked], 16384) == 0 and not calls, "nothing opted in -> no call")
        check(sp.reserve_sp_symm_mem_workspace([qkv], 0) == 0 and not calls, "0 tokens -> no call")
        sp.get_parallel = lambda: types.SimpleNamespace(tp_group=FakeGroup(1, 0))
        check(sp.reserve_sp_symm_mem_workspace([qkv], 16384) == 0 and not calls, "TP1 -> no call")
        sp.get_parallel = lambda: types.SimpleNamespace(tp_group=g8)
        sp._HAS_TORCH_SYMM_MEM_FUSED = False
        check(sp.reserve_sp_symm_mem_workspace([qkv], 16384) == 0 and not calls, "no fused ops -> no call")
        sp._HAS_TORCH_SYMM_MEM_FUSED = True

        def boom(group_name, min_size):
            raise RuntimeError("planted allocation failure")

        tsm.get_symm_mem_workspace = boom
        sp._sp_symm_mem_workspace_bytes = 123
        got_fail = sp.reserve_sp_symm_mem_workspace([qkv, oproj], 16384)
        check(got_fail == 0 and sp._sp_symm_mem_workspace_bytes == 0,
              f"a failed reservation leaves the route off (got {got_fail}, module {sp._sp_symm_mem_workspace_bytes})")
    finally:
        tsm.get_symm_mem_workspace = orig_ws


def worker(rank, world, port, plant, q):
    global PLANT
    PLANT = plant
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    import torch.distributed._symmetric_memory as tsm
    import sglang.srt.layers.layernorm_sp as sp
    from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear

    apply_plant(sp)
    counts = {"ag": 0, "rs": 0}
    lib = torch.library.Library("symm_mem", "IMPL")

    seen = []  # allow_bf16_reduced_precision_reduction as each fused op saw it

    def ag_cpu(A_shard, Bs, gather_dim, group_name, *, return_A=True):
        counts["ag"] += 1
        seen.append(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        return tsm._fused_all_gather_matmul_fallback(A_shard, Bs, gather_dim, group_name, return_A=return_A)

    def rs_cpu(A, B, reduce_op, scatter_dim, group_name):
        counts["rs"] += 1
        seen.append(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        out = tsm._fused_matmul_reduce_scatter_fallback(A, B, reduce_op, scatter_dim, group_name)
        if PLANT == "perturb":
            out = out + 0.25
        return out

    lib.impl("fused_all_gather_matmul", ag_cpu, "CPU")
    lib.impl("fused_matmul_reduce_scatter", rs_cpu, "CPU")
    sp._HAS_TORCH_SYMM_MEM_FUSED = True
    pg = dist.group.WORLD
    g = FakeGroup(world, rank, pg)
    sp.get_parallel = lambda: types.SimpleNamespace(tp_group=g)
    flags = sp.get_flags().dp
    torch.manual_seed(1234)  # same weights on every rank, then each keeps its own TP slice
    K, N = 256, 192
    w_col = (torch.randn(N, K) * 0.05).to(torch.bfloat16)  # this rank's qkv slice [N_local, K]
    w_row_full = (torch.randn(K, world * 48) * 0.05).to(torch.bfloat16)  # o_proj [out=K, in=world*48]
    w_row = w_row_full[:, rank * 48:(rank + 1) * 48].contiguous()
    floor = 64
    results = []

    # (a) the reservation agreement: rank 1 fails to allocate -> every rank must end at 0
    orig_ws = tsm.get_symm_mem_workspace

    def ws(group_name, min_size):
        if rank == 1:
            raise RuntimeError("planted allocation failure on rank 1")

    tsm.get_symm_mem_workspace = ws
    probe = make_linear(RowParallelLinear, K, 48, g, floor=floor, full_in=world * 48)
    agreed = sp.reserve_sp_symm_mem_workspace([probe], 1024)
    tsm.get_symm_mem_workspace = lambda group_name, min_size: None
    agreed_ok = sp.reserve_sp_symm_mem_workspace([probe], 1024)
    tsm.get_symm_mem_workspace = orig_ws

    # (b) fused vs plain through our call sites
    for M in (200, 50, 60, 62, 64, 1022, 1024):  # real tokens; padded to a multiple of world (50, 60 < floor 64)
        tokens = torch.randn(M, K, generator=torch.Generator().manual_seed(M)).to(torch.bfloat16)
        padded = -(-M // world) * world
        full = torch.nn.functional.pad(tokens, (0, 0, 0, padded - M))
        shard = full.tensor_split(world)[rank].contiguous()
        attn_in = torch.randn(M, 48, generator=torch.Generator().manual_seed(M + rank + 1)).to(torch.bfloat16)
        for reserve, capturing in (((M + world) * max(K, N) * 2 * 2, True), (16, True),
                                   ((M + world) * max(K, N) * 2 * 2, False)):
            outs = {}
            for route in ("fused", "plain"):
                col = make_linear(ColumnParallelLinear, N, K, g, floor=floor if route == "fused" else None,
                                  plain=route == "plain")
                col.weight.data.copy_(w_col)
                row = make_linear(RowParallelLinear, K, 48, g, floor=floor if route == "fused" else None,
                                  plain=route == "plain", full_in=world * 48)
                row.weight.data.copy_(w_row)
                sp._sp_symm_mem_workspace_bytes = reserve
                flags.capturing_prefill_graph = capturing
                sp.set_sp_num_tokens(M)
                before = dict(counts)
                n_seen = len(seen)
                y_col = sp.column_parallel_g_matmul(col, shard, None)
                y_row = sp.row_parallel_gbar_matmul(row, attn_in, None)
                outs[route] = (y_col, y_row, counts["ag"] - before["ag"], counts["rs"] - before["rs"])
                if route == "fused":
                    fused_seen = seen[n_seen:]
                after_flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            fc, fr, nag, nrs = outs["fused"]
            pc, pr, pag, prs = outs["plain"]
            want_fused = padded >= floor and reserve >= 16 * 10 and capturing
            results.append(dict(M=M, reserve=reserve, nag=nag, nrs=nrs, pag=pag, prs=prs, want=want_fused,
                                fused_seen=fused_seen, after_flag=after_flag,
                                dcol=float((fc.float() - pc.float()).abs().max()),
                                drow=float((fr.float() - pr.float()).abs().max()),
                                shapes=(tuple(fc.shape), tuple(fr.shape), tuple(pc.shape), tuple(pr.shape))))

    # (b2) a participant without a floor (other models) takes the fused route with Torch's default untouched
    sp._sp_symm_mem_workspace_bytes = 0
    flags.capturing_prefill_graph = False
    stock_col = make_linear(ColumnParallelLinear, N, K, g)
    stock_col.weight.data.copy_(w_col)
    sp.set_sp_num_tokens(200)
    shard200 = torch.nn.functional.pad(torch.randn(200, K).to(torch.bfloat16), (0, 0, 0, 0)).tensor_split(world)[rank]
    n_seen = len(seen)
    sp.column_parallel_g_matmul(stock_col, shard200.contiguous(), None)
    stock_seen = seen[n_seen:]

    # (c) regression for the review's bug: a quantized row-parallel layer (qweight, no weight) under SP
    sp._sp_symm_mem_workspace_bytes = 0
    flags.capturing_prefill_graph = True
    qrow = make_linear(RowParallelLinear, K, 48, g, quantized=True, full_in=world * 48)
    qrow.qweight.data.copy_(w_row)
    ref = make_linear(RowParallelLinear, K, 48, g, plain=True, full_in=world * 48)
    ref.weight.data.copy_(w_row)
    x = torch.randn(200, 48, generator=torch.Generator().manual_seed(7 + rank)).to(torch.bfloat16)
    try:
        yq = sp.row_parallel_gbar_matmul(qrow, x, None)
        qerr = None
        qdiff = float((yq.float() - sp.row_parallel_gbar_matmul(ref, x, None).float()).abs().max())
    except Exception as e:
        qerr, qdiff = repr(e), None
    q.put((rank, dict(results=results, agreed=agreed, agreed_ok=agreed_ok, qerr=qerr, qdiff=qdiff,
                      stock_seen=stock_seen)))
    dist.destroy_process_group()


def multi_process_checks(plant):
    world = 4
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29500 + (os.getpid() % 1000)
    procs = [ctx.Process(target=worker, args=(r, world, port, plant, q)) for r in range(world)]
    for p in procs:
        p.start()
    got = [q.get(timeout=300) for _ in procs]
    for p in procs:
        p.join(timeout=60)
    for rank, payload in sorted(got):
        results = payload["results"]
        check(payload["agreed"] == 0, f"rank {rank}: reservation with rank 1 failing = {payload['agreed']}, want 0 on all")
        want_ok = 2 * (1024 // world) * 256 * 2
        check(payload["agreed_ok"] == want_ok, f"rank {rank}: clean reservation = {payload['agreed_ok']}, want {want_ok}")
        check(payload["qerr"] is None, f"rank {rank}: quantized row-parallel layer raised {payload['qerr']}")
        check(payload["qdiff"] is not None and payload["qdiff"] == 0.0,
              f"rank {rank}: quantized row layer vs plain diff {payload['qdiff']}")
        for r in results:
            tag = f"rank {rank} M={r['M']} reserve={r['reserve']} want_fused={r['want']}"
            check(r["pag"] == 0 and r["prs"] == 0, f"{tag}: plain route called a fused op")
            check((r["nag"], r["nrs"]) == ((1, 1) if r["want"] else (0, 0)),
                  f"{tag}: fused op calls {(r['nag'], r['nrs'])}, want {'(1, 1)' if r['want'] else '(0, 0)'}")
            check(r["shapes"][0] == r["shapes"][2] and r["shapes"][1] == r["shapes"][3], f"{tag}: shapes {r['shapes']}")
            check(r["dcol"] <= 2e-2 and r["drow"] <= 2e-2, f"{tag}: fused vs plain max diff col {r['dcol']:.2e} row {r['drow']:.2e}")
            check(r["fused_seen"] == ([False, False] if r["want"] else []),
                  f"{tag}: reduced-precision BF16 reduction inside the fused ops {r['fused_seen']}, want False")
            check(r["after_flag"] is True, f"{tag}: flag after the call {r['after_flag']}, want Torch's default restored")
        check(payload["stock_seen"] == [True], f"rank {rank}: a no-floor participant's fused op saw {payload['stock_seen']}")
        n_f = sum(1 for r in results if r["nag"])
        print(f"rank {rank}: {len(results)} cases, fused route taken in {n_f}, max diff col "
              f"{max(r['dcol'] for r in results):.2e} row {max(r['drow'] for r in results):.2e}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", choices=["floor", "guard", "rsbytes", "perturb", "capture", "agree", "noguard",
                                        "norestore"])
    a = ap.parse_args()
    PLANT = a.plant
    single_process_checks()
    multi_process_checks(a.plant)
    print("PLANT", a.plant, "->", "FAIL" if FAILS else "PASS", f"({len(FAILS)} failed checks)")
    sys.exit(1 if FAILS else 0)
