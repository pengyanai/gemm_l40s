"""How much of a decode-shaped GEMM call is CPU-side overhead rather than GPU work?

bench_qwen3_moe.py shows every kernel pinned at a flat ~18us from M=1 to M=128 while the fp8
roofline for those shapes is 1-10us. A flat cost that ignores the problem size is not kernel
work. Capturing the same call in a CUDA graph removes Python, pybind, the allocator and the
launch path, leaving GPU time -- the difference is the overhead, and it is the ceiling on what
any kernel-level optimisation can be worth at decode.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from bench_common import timeit  # noqa: E402
from gemm_l40s import ops  # noqa: E402
from vllm_w8a8_extracted import w8a8_triton_block_scaled_mm  # noqa: E402

SHAPES = [("q_proj", 4096, 2048), ("qkv merged", 5120, 2048), ("o_proj", 2048, 4096),
          ("moe gate_up", 1536, 2048), ("moe down", 2048, 768)]
MS = [1, 16, 64, 256]


def graph_time(fn, iters=200):
    """Median wall time of one replay of a graph that contains `reps` copies of the call."""
    reps = 20
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):          # warm up on a side stream, as capture requires
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    return timeit(g.replay, iters=iters, warmup=10) / reps


def main():
    print(f"[gpu] {torch.cuda.get_device_name(0)}")
    print("eager = python call incl. launch; graph = GPU time under replay\n")
    print(f"{'shape':<14}{'M':>6} | {'ours eager':>11}{'ours graph':>11}{'overhead':>10} | "
          f"{'tri eager':>10}{'tri graph':>10} | {'graph-vs-graph':>15}")
    for label, N, K in SHAPES:
        w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        b8, sb = ops.quant_fp8_weight(w)
        del w
        for M in MS:
            x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
            a8, sa = ops.quant_fp8_activation(x)
            del x
            ours = lambda: ops.matmul_fp8_blockwise(a8, b8, sa, sb)          # noqa: E731
            tri = lambda: w8a8_triton_block_scaled_mm(a8, b8, sa, sb, [128, 128],  # noqa: E731
                                                      torch.bfloat16)
            oe, og = timeit(ours, iters=200), graph_time(ours)
            te, tg = timeit(tri, iters=200), graph_time(tri)
            print(f"{label:<14}{M:>6} | {oe:>10.1f}u{og:>10.1f}u{oe-og:>9.1f}u | "
                  f"{te:>9.1f}u{tg:>9.1f}u | {tg/og:>14.2f}x", flush=True)
            del a8, sa
            torch.cuda.empty_cache()
        del b8, sb
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
