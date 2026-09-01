"""FP8 (e4m3) ceiling on this L40S via torch._scaled_mm - the headroom CUTLASS 4.x SM89 atoms unlock."""
import statistics
import torch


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


for (M, N, K) in [(1024, 3072, 3072), (4096, 3072, 3072), (4096, 6144, 6144), (8192, 12288, 3072)]:
    a16 = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b16 = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    us16 = timeit(lambda: a16 @ b16.T)
    try:
        a8 = a16.to(torch.float8_e4m3fn)
        b8 = b16.to(torch.float8_e4m3fn)
        sa = torch.tensor(1.0, device="cuda")
        sb = torch.tensor(1.0, device="cuda")
        f = lambda: torch._scaled_mm(a8, b8.T, scale_a=sa, scale_b=sb, out_dtype=torch.float16)  # noqa: E731
        f()
        torch.cuda.synchronize()
        us8 = timeit(f)
        print(f"  {M}x{N}x{K}: fp16 {us16:7.1f}us ({2*M*N*K/us16/1e6:6.1f} TF) | fp8 {us8:7.1f}us "
              f"({2*M*N*K/us8/1e6:6.1f} TF) | speedup {us16/us8:.2f}x", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"  {M}x{N}x{K}: fp16 {us16:.1f}us; fp8 unavailable: {str(ex)[:130]}", flush=True)
    del a16, b16
    torch.cuda.empty_cache()
