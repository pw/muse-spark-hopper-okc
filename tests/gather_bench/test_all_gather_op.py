"""CPU-only check of the patched op file itself (python/sglang/kernels/ops/communication/muse_spark_all_gather.py):
imports the REAL file with torch / the JIT loader / the communicator class replaced by stand-ins, then
  1. gemm_ag_supported: truth table vs the base commit's function (same stand-ins) -> identical off the Hopper switch,
     identical on Hopper up to MAX_TOKENS rows, and newly True only for Hopper TP4/TP8 4096/8192-wide batches above it;
  2. all_gather: one launch whenever the batch fits one phase half (so every decode batch is launched exactly as
     before), otherwise launches over row ranges that cover every row once, each inside the kernel's host check,
     with b / c cut the same way.
usage: test_all_gather_op.py <patched_op.py> <base_op.py>     exit 0 pass / 1 fail.   --mutant: plant a bug, expect 1.
"""
import importlib.util, itertools, sys, types


class FakeTensor:
    def __init__(self, rows, cols, dtype="bf16", name="t", lo=0, device="cuda:0", contiguous=True):
        self.shape, self.dtype, self.name, self.lo, self.device, self._c = (rows, cols), dtype, name, lo, device, contiguous
    def dim(self): return 2
    def contiguous(self): return self
    def is_contiguous(self): return self._c
    def __getitem__(self, sl):
        assert isinstance(sl, slice) and sl.step is None
        a, b, _ = sl.indices(self.shape[0])
        return FakeTensor(b - a, self.shape[1], self.dtype, self.name, self.lo + a, self.device)


class CustomAllReduceV2:  # one stand-in class for every load: the functions import it lazily at call time
    pass


def load(path, capability, calls):
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"; torch.float32 = "f32"; torch.Tensor = FakeTensor
    torch.cuda = types.SimpleNamespace(get_device_capability=lambda device=None: capability)
    jit = types.ModuleType("sglang.kernels.jit.utils")
    jit.cache_once = lambda f: f
    jit.is_arch_support_pdl = lambda: True
    jit.make_cpp_args = lambda *a: ",".join(map(str, a))
    jit.load_jit = lambda *a, **k: types.SimpleNamespace(
        run=lambda obj, local, b, c, out: calls.append((local, b, c, out)))
    car = types.ModuleType("sglang.srt.distributed.device_communicators.custom_all_reduce_v2")
    car.CustomAllReduceV2 = CustomAllReduceV2
    mods = {"torch": torch, "sglang": types.ModuleType("sglang"), "sglang.kernels": types.ModuleType("sglang.kernels"),
            "sglang.kernels.jit": types.ModuleType("sglang.kernels.jit"), "sglang.kernels.jit.utils": jit,
            "sglang.srt": types.ModuleType("sglang.srt"), "sglang.srt.distributed": types.ModuleType("sglang.srt.distributed"),
            "sglang.srt.distributed.device_communicators": types.ModuleType("sglang.srt.distributed.device_communicators"),
            "sglang.srt.distributed.device_communicators.custom_all_reduce_v2": car}
    sys.modules.update(mods)  # stays installed: the function bodies import the communicator class lazily
    spec = importlib.util.spec_from_file_location("op_under_test_" + str(abs(hash((path, capability)))), path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    # each loaded module keeps ITS torch (its capability) through its own globals
    return m, CustomAllReduceV2


def comm_of(cls, world, push, multicast=True, disabled=False, blocks=132):
    c = cls(); c.world_size = world; c.max_push_size = push; c.has_multicast = multicast; c.disabled = disabled
    c.config = types.SimpleNamespace(num_push_blocks=blocks); c.obj = object()
    return c


def main():
    patched, base = sys.argv[1], sys.argv[2]
    mutant = "--mutant" in sys.argv
    fails = []
    MS = [1, 2, 8, 9, 64, 256, 511, 512, 513, 753, 1024, 3012, 4096, 4097, 8192, 8193, 12048, 16384, 20000]
    n_cases = n_new = 0
    for cap in ((9, 0), (10, 3), (10, 0), (8, 0)):
        calls = []
        new, cls_n = load(patched, cap, calls)
        old, cls_o = load(base, cap, [])
        for m, n, k, world, hopper, push, mc, dis, blocks, wdt, wc in itertools.product(
                MS, (1024, 4096, 8192), (4096, 8192), (2, 4, 8), (False, True), (1 << 20, 8 << 20, 16 << 20),
                (True, False), (False, True), (132, 1), ("bf16", "f32"), (True, False)):
            x = FakeTensor(m, k); w = FakeTensor(n, k, dtype=wdt, contiguous=wc)
            kw = {"hopper": hopper}
            try:
                o = bool(old.gemm_ag_supported(comm_of(cls_o, world, push, mc, dis, blocks), x, w, **kw))
            except TypeError:  # the pristine base has no `hopper` argument
                o = bool(old.gemm_ag_supported(comm_of(cls_o, world, push, mc, dis, blocks), x, w))
            g = bool(new.gemm_ag_supported(comm_of(cls_n, world, push, mc, dis, blocks), x, w, **kw))
            n_cases += 1
            if o == g:
                continue
            n_new += 1
            ok = (g and not o and cap == (9, 0) and hopper and world in (4, 8) and n in (4096, 8192) and k == w.shape[1]
                  and mc and not dis and blocks >= 2 and wdt == "bf16" and wc and (m > 512 or m * n * 2 > push)
                  and push * world // (n * 2) >= 512)  # one launch must cover MAX_TOKENS rows or more
            if not ok:
                fails.append(f"supported changed where it must not: cap={cap} m={m} n={n} world={world} hopper={hopper} "
                             f"push={push} mc={mc} dis={dis} blocks={blocks} w={wdt},{wc}: {o} -> {g}")
    # blind-review case: a forced tiny push slot (1 KiB at TP4, N = 4096: one row is 8 KiB, a phase half 4 KiB) and
    # the unreserved 128 KiB slot (TP8, N = 8192: 64 rows per launch) must NOT take the pieces route
    new, cls_n = load(patched, (9, 0), [])
    for world, push, n, k in ((4, 1 << 10, 4096, 8192), (8, 128 << 10, 8192, 4096), (8, 128 << 10, 4096, 8192)):
        for m in (9, 64, 513, 753, 16384):
            if new.gemm_ag_supported(comm_of(cls_n, world, push), FakeTensor(m, k), FakeTensor(n, k), hopper=True) \
                    and m * n * 2 > push:
                fails.append(f"small workspace took the gather: world={world} push={push} n={n} m={m}")
    # all_gather launches
    n_plans = 0
    for world, push in ((8, 8 << 20), (4, 8 << 20), (2, 16 << 20), (8, 1 << 20)):
        for n in (4096, 8192):
            for m in MS:
                for with_bc in (False, True):
                    calls = []
                    new, cls_n = load(patched, (9, 0), calls)
                    comm = comm_of(cls_n, world, push)
                    local = FakeTensor(m, n // world, name="local"); out = FakeTensor(m, n, name="out")
                    b = FakeTensor(m, n, name="b") if with_bc else None; c = FakeTensor(m, n, name="c") if with_bc else None
                    if mutant:
                        new.rows_per_launch = lambda comm, n, f=new.rows_per_launch: f(comm, n) + 1
                    r = new.all_gather(comm, local, out, b, c)
                    n_plans += 1
                    half = push * world
                    rows = [i for (l, _, _, o_) in calls for i in range(o_.lo, o_.lo + o_.shape[0])]
                    tag = f"all_gather world={world} push={push} n={n} m={m} bc={with_bc}"
                    if r is not out: fails.append(tag + ": did not return out")
                    if rows != list(range(m)): fails.append(tag + ": rows not covered exactly once in order")
                    for (l, bb, cc, o_) in calls:
                        if o_.shape[0] * n * 2 > half: fails.append(tag + f": a launch of {o_.shape[0]} rows exceeds the phase half")
                        if (l.lo, l.shape[0]) != (o_.lo, o_.shape[0]) or l.shape[1] != n // world: fails.append(tag + ": local piece != out piece")
                        if with_bc and ((bb.lo, bb.shape[0]) != (o_.lo, o_.shape[0]) or (cc.lo, cc.shape[0]) != (o_.lo, o_.shape[0])):
                            fails.append(tag + ": b/c piece != out piece")
                        if not with_bc and (bb is not None or cc is not None): fails.append(tag + ": b/c invented")
                    if m * n * 2 <= half and len(calls) != 1: fails.append(tag + f": {len(calls)} launches for a batch that fits")
                    if m * n * 2 > half and len(calls) != -(-m * n * 2 // (half // (n * 2) * n * 2)): fails.append(tag + ": launch count")
    print(f"gemm_ag_supported: {n_cases} cases, {n_new} changed (all must be Hopper TP4/8 widenings); all_gather: {n_plans} plans")
    for f in fails[:12]: print("FAIL", f)
    print("RESULT", "FAIL" if fails else "PASS", len(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
