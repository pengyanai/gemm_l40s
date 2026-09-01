"""Time the ORIGINAL extension exactly as shipped (ops.py: arch 8.0, tile 128x192x32, 3 stages). Run from repo root."""
import statistics
import torch
from gemm_l40s.ops import matmul


def timeit(fn, iters=100, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    return statistics.median(ts)


torch.manual_seed(0)
for (M, N, K) in [(1024, 3072, 3072), (2048, 3072, 3072), (4096, 3072, 3072)]:
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    bias = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.1
    ref = a.float() @ b.float().T
    o = matmul(a, b)
    ob = matmul(a, b, bias=bias)
    oc = a @ b.T
    err = lambda x, r: (x.float() - r).abs().max().item()  # noqa: E731
    print(f"M={M} N={N} K={K}: cublas {timeit(lambda: a @ b.T):.1f}us | orig {timeit(lambda: matmul(a, b)):.1f}us | "
          f"orig+bias {timeit(lambda: matmul(a, b, bias=bias)):.1f}us | cublas+bias(addmm) "
          f"{timeit(lambda: torch.addmm(bias, a, b.T)):.1f}us | maxerr orig={err(o, ref):.2e} cublas={err(oc, ref):.2e} "
          f"bias={err(ob, ref + bias.float()):.2e}", flush=True)
