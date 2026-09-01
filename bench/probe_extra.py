"""Extra probes: shape-guard correctness, FP8 ceiling, cuBLAS/Triton reference points on L40S."""
import statistics
import sys

import torch

sys.path.insert(0, "/tmp/gemm")


def timeit(fn, iters=50, warmup=10):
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


print("=== 1. non-divisible shape guard (M/N/K not multiples of 128/192/32) ===", flush=True)
from gemm_l40s.ops import matmul  # noqa: E402

for (M, N, K) in [(1000, 3072, 3072), (1024, 3000, 3072), (1024, 3072, 3050), (1024, 3072, 3072)]:
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    ref = (a.float() @ b.float().T)
    try:
        o = matmul(a, b)
        torch.cuda.synchronize()
        err = (o.float() - ref).abs().max().item()
        bad = (o.float() - ref).abs().gt(0.5).sum().item()
        print(f"  M={M} N={N} K={K}: ran, maxerr={err:.3e}, elems_off_by>0.5={bad}/{M*N}", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"  M={M} N={N} K={K}: EXCEPTION {str(ex)[:150]}", flush=True)
        break

print("\n=== 2. FP8 ceiling on this L40S (torch._scaled_mm, e4m3) ===", flush=True)
for (M, N, K) in [(1024, 3072, 3072), (4096, 6144, 6144)]:
    a16 = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b16 = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    try:
        a8 = a16.to(torch.float8_e4m3fn)
        b8 = b16.to(torch.float8_e4m3fn)
        sa = torch.tensor(1.0, device="cuda")
        sb = torch.tensor(1.0, device="cuda")
        f = lambda: torch._scaled_mm(a8, b8.T, scale_a=sa, scale_b=sb, out_dtype=torch.float16)  # noqa: E731
        f()
        us = timeit(f)
        us16 = timeit(lambda: a16 @ b16.T)
        print(f"  M={M} N={N} K={K}: fp8 {us:.1f}us ({2*M*N*K/us/1e6:.0f} TFLOPS) vs fp16 {us16:.1f}us "
              f"({2*M*N*K/us16/1e6:.0f} TFLOPS)  speedup={us16/us:.2f}x", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"  M={M} N={N} K={K}: fp8 unavailable: {str(ex)[:160]}", flush=True)

print("\n=== 3. peak probe: back-to-back mma throughput proxy (large square) ===", flush=True)
for (M, N, K) in [(8192, 8192, 8192)]:
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    u32 = timeit(lambda: a @ b.T, iters=20, warmup=5)
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    u16 = timeit(lambda: a @ b.T, iters=20, warmup=5)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    print(f"  {M}x{N}x{K}: cublas f32acc {2*M*N*K/u32/1e6:.0f} TFLOPS | f16acc {2*M*N*K/u16/1e6:.0f} TFLOPS", flush=True)
