"""Is merging Q/K/V into one GEMM worth it, or was the 1.9x just launch amortisation?

bench_qwen3_moe.py measured 3 separate projections at 34us against 18us merged, but that was
eager, where each Python call carries ~12us of launch path -- three calls pay it three times.
The question this answers: how much of the gain survives CUDA graph capture, which is how a
serving stack would run it.

There is a reason to expect some of it to survive. Qwen3-30B-A3B has 4 KV heads, so k_proj and
v_proj have N=512, which is 4 CTAs onto 142 SMs however the tile is chosen. Three badly-filled
launches becoming one better-filled one is a GPU-side win, not only a CPU-side one.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from bench_common import timeit  # noqa: E402
from gemm_l40s import ops  # noqa: E402

K = 2048
SPLIT_NS = [4096, 512, 512]      # q, k, v for 32 Q heads / 4 KV heads at head_dim 128
MERGED_N = sum(SPLIT_NS)
MS = [1, 4, 16, 64, 256, 512]
LAYERS = 48


def graph_time(fn, reps=20, iters=200):
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    return timeit(g.replay, iters=iters, warmup=10) / reps


def main():
    print(f"[gpu] {torch.cuda.get_device_name(0)}")
    print(f"split = {SPLIT_NS} in three launches; merged = N={MERGED_N} in one\n")
    ws = []
    for n in SPLIT_NS:
        w = torch.randn((n, K), device="cuda", dtype=torch.bfloat16) * 0.05
        ws.append(ops.quant_fp8_weight(w))
        del w
    wm = torch.randn((MERGED_N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    b8m, sbm = ops.quant_fp8_weight(wm)
    del wm

    print(f"{'M':>6} | {'split eager':>12}{'merged eager':>13}{'gain':>7} | "
          f"{'split graph':>12}{'merged graph':>13}{'gain':>7} | {'per-step saved':>15}")
    for M in MS:
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        a8, sa = ops.quant_fp8_activation(x)
        del x
        outs = [torch.empty((M, n), device="cuda", dtype=torch.bfloat16) for n in SPLIT_NS]
        outm = torch.empty((M, MERGED_N), device="cuda", dtype=torch.bfloat16)

        def split():
            for (b8, sb), o in zip(ws, outs):
                ops.matmul_fp8_blockwise(a8, b8, sa, sb, out=o)

        merged = lambda: ops.matmul_fp8_blockwise(a8, b8m, sa, sbm, out=outm)  # noqa: E731

        se, me = timeit(split, iters=200), timeit(merged, iters=200)
        sg, mg = graph_time(split), graph_time(merged)
        # A decode step runs one of these per layer.
        saved_ms = (sg - mg) * LAYERS / 1000.0
        print(f"{M:>6} | {se:>11.1f}u{me:>12.1f}u{se/me:>6.2f}x | "
              f"{sg:>11.1f}u{mg:>12.1f}u{sg/mg:>6.2f}x | {saved_ms:>13.2f} ms", flush=True)
        del a8, sa, outs, outm
        torch.cuda.empty_cache()

    # Where does the split time go? k/v are N=512, i.e. 4 CTAs on 142 SMs.
    print(f"\nper-projection GPU time under graph (M=64):")
    M = 64
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    a8, sa = ops.quant_fp8_activation(x)
    del x
    for n, (b8, sb) in zip(SPLIT_NS, ws):
        o = torch.empty((M, n), device="cuda", dtype=torch.bfloat16)
        t = graph_time(lambda: ops.matmul_fp8_blockwise(a8, b8, sa, sb, out=o))
        tile = ops.fp8_tile_choice(M, n, blockwise=True)
        ctas = -(-M // tile[1]) * (n // tile[2])
        print(f"  N={n:<6} {t:>7.2f}u   tile {tile[1]}x{tile[2]}   {ctas} CTAs / 142 SMs")
        del o
    om = torch.empty((M, MERGED_N), device="cuda", dtype=torch.bfloat16)
    tm = graph_time(lambda: ops.matmul_fp8_blockwise(a8, b8m, sa, sbm, out=om))
    tile = ops.fp8_tile_choice(M, MERGED_N, blockwise=True)
    print(f"  N={MERGED_N:<6} {tm:>7.2f}u   tile {tile[1]}x{tile[2]}   "
          f"{-(-M // tile[1]) * (MERGED_N // tile[2])} CTAs / 142 SMs   <- merged")
    print("\nDONE", flush=True)


main()
