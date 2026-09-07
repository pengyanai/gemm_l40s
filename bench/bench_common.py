"""Shared measurement helpers for the bench scripts.

Extracted so a new sweep does not restate them; bench_smallm.py predates this module and
still carries its own copies. Timing is a median over CUDA events, which is what makes
within-run comparisons trustworthy -- absolute values drift 4-15% between rounds, so only
compare tiles/kernels measured next to each other in the same process.
"""
import statistics

import torch

HBM_BW = 864e9   # L40S spec HBM bandwidth
E4M3_MAX = 448.0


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


def traffic_bytes(M, N, K, elem):
    """A + B read once, C written once. B dominates at small M."""
    return M * K * elem + N * K * elem + M * N * 2


def roofline_us(M, N, K, elem):
    return traffic_bytes(M, N, K, elem) / HBM_BW * 1e6


def achieved_gbs(M, N, K, elem, us):
    return traffic_bytes(M, N, K, elem) / (us * 1e-6) / 1e9


def blockwise_ref(a8, sa, b8, sb):
    """Loop-over-k-blocks fp32 reference for the 1x128 / 128x128 blockwise contract."""
    M, K = a8.shape
    N = b8.shape[0]
    ad, bd = a8.float(), b8.float()
    ref = torch.zeros((M, N), device="cuda", dtype=torch.float32)
    for kb in range(K // 128):
        part = ad[:, kb * 128:(kb + 1) * 128] @ bd[:, kb * 128:(kb + 1) * 128].T
        s_n = sb[:, kb].repeat_interleave(128)[:N]
        ref += part * sa[:, kb, None] * s_n[None, :]
    return ref


def measure(fn, ref, iters):
    """Returns (us, maxerr), or (None, reason) if the kernel refuses the shape."""
    try:
        out = fn()
        torch.cuda.synchronize()
    except (RuntimeError, AssertionError) as ex:
        msg = str(ex)
        return None, ("M%128" if "M%" in msg or "M %" in msg else "unsup")
    err = (out.float() - ref).abs().max().item() if ref is not None else float("nan")
    return timeit(fn, iters=iters), err


def quant_per_tensor(t):
    s = (t.abs().max() / E4M3_MAX).float()
    return (t.float() / s).to(torch.float8_e4m3fn), s
