"""Serving-realistic measurement: does the advantage survive when weights are NOT L2-resident?

Every benchmark in this repo so far calls the same shapes in a tight loop, so B stays in the
96 MB L2 -- the evidence is that cuBLAS bf16 reached 1110 GB/s, above the 864 GB/s HBM spec.
In real serving, consecutive calls to one layer are separated by the rest of the model, so the
weights are long gone from L2. This decides whether the measured advantage transfers.

Design:
  * L2 is flushed before every timed call by writing a buffer larger than 96 MB. The flush is
    NOT inside the timed region; it is a separate kernel, and we time only the GEMM.
  * hot and cold are measured for the same shape back to back, so the ratio cold/hot is the
    "how much did L2 residency flatter us" factor per implementation.
  * every implementation gets the same treatment -- the question is not whether all get slower
    (they will) but whether they get slower by DIFFERENT factors.
"""
import statistics, sys, torch
sys.path.insert(0, "/tmp/gemm")
from gemm_l40s import ops

L2_MB = 96
FLUSH = torch.empty(int(L2_MB * 1.6) * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
SHAPES = [(128, 3072, 3072), (1024, 3072, 3072), (4096, 3072, 3072),
          (1024, 4096, 4096), (4096, 4096, 4096)]


def flush_l2():
    FLUSH.random_(0, 2)          # a real write over >96 MB evicts everything


def hot(fn, iters=60, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    return statistics.median(ts)


def cold(fn, iters=60, warm=10):
    for _ in range(warm):
        flush_l2(); fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        flush_l2()
        torch.cuda.synchronize()          # flush must not overlap the timed region
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    return statistics.median(ts)


big = torch.randn((8192, 8192), device="cuda", dtype=torch.bfloat16)
for _ in range(80):
    big @ big.T
torch.cuda.synchronize(); del big; torch.cuda.empty_cache()

torch.manual_seed(0)
one = torch.tensor(1.0, device="cuda")
print(f"L2 flush buffer {FLUSH.numel()*4/1e6:.0f} MB\n")
print(f"{'shape':>18}{'impl':>14}{'hot':>10}{'cold':>10}{'cold/hot':>10}{'cold vs best':>14}")
for (M, N, K) in SHAPES:
    a16 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    b16 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, b8 = a16.to(torch.float8_e4m3fn), b16.to(torch.float8_e4m3fn)
    sa, sb = ops.quant_fp8_activation(a16.float())[1], ops.quant_fp8_weight(b16.float())[1]

    impls = {
        "cuBLAS bf16": lambda: a16 @ b16.T,
        "_scaled_mm": lambda: torch._scaled_mm(a8, b8.T, scale_a=one, scale_b=one,
                                               out_dtype=torch.bfloat16),
        "ours PT": lambda: ops.matmul_fp8(a8, b8),
        "ours BW": lambda: ops.matmul_fp8_blockwise(a8, b8, sa, sb),
    }
    res = {}
    for name, fn in impls.items():
        h = hot(fn); c = cold(fn)
        res[name] = (h, c)
    best_cold = min(c for (_, c) in [res[n] for n in ("cuBLAS bf16", "_scaled_mm")])
    tag = f"{M}x{N}x{K}"
    for name, (h, c) in res.items():
        mark = f"{best_cold / c:.2f}x" if name.startswith("ours") else ""
        print(f"{tag if name == 'cuBLAS bf16' else '':>18}{name:>14}{h:>9.1f}u{c:>9.1f}u"
              f"{c / h:>9.2f}x{mark:>14}", flush=True)
    print(flush=True)
    del a16, b16, a8, b8; torch.cuda.empty_cache()
