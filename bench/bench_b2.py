"""B2: GEMM-with-epilogue-quantisation vs GEMM + separate quantisation.

The claim: matmul_fp8_act emits (M,N) e4m3 + per-128-group scales from the fp32 accumulator,
so the chain skips "bf16 out -> read -> quantise -> fp8" (one (M,N) write + one read + one
separate kernel). On L40S 48GB (864 GB/s HBM, weights >> 96MB L2) that is real HBM traffic,
so B2's relative win should be LARGER cold than hot -- the benchmark reports both.

Hot: B stays in L2 (tight loop). Cold: 160MB scrub between calls (bench_cold_l2.py pattern) --
this is the serving-realistic number on a 48GB card where every layer re-reads weights.
"""
import os
import sys

os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH") or "8.9"

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from bench_common import timeit  # noqa: E402
from gemm_l40s import ops  # noqa: E402

E4M3_MAX = 448.0
SHAPES = [(128, 2048, 3072), (1024, 2048, 3072), (1024, 4096, 4096), (4096, 4096, 4096)]
_SCRUB = torch.empty(160 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")




def graph_time(fn, reps=5, iters=40):
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    return timeit(g.replay, iters=iters, warmup=5) / reps


def cold_time(fn, iters=20):
    """Each call scrubs L2 first (160MB write) then times fn -- serving-realistic cold."""
    torch.cuda.synchronize()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        _SCRUB.zero_()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    import statistics
    return statistics.median(ts)


def main():
    torch.manual_seed(0)
    print(f"[gpu] {torch.cuda.get_device_name(0)}  (B2: epilogue-quantised fp8 activation)\n")
    print("Bytes: bf16 round trip is M*N*2 (write) + M*N*2 (read); B2 skips both.")
    print(f"{'M×N×K':>18} | {'ours gemm+quant hot':>18}{'B2 hot':>10}{'win hot':>8} | "
          f"{'ours gemm+quant cold':>20}{'B2 cold':>10}{'win cold':>9} | {'bytes saved':>11}")
    for M, N, K in SHAPES:
        a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
        w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
        a8, sa = ops.quant_fp8_activation(a)
        w8, sw = ops.quant_fp8_weight(w)

        # two-pass reference: blockwise bf16 GEMM, then per-128-group quantise (what a chain
        # does after a bf16 GEMM today: a separate quantisation pass over the written bf16)
        out_bf16 = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        def two_pass():
            ops.matmul_fp8_blockwise(a8, w8, sa, sw, out=out_bf16)
            g = out_bf16.float().reshape(M, N // 128, 128)
            amax = g.abs().amax(dim=-1).clamp_min(1e-12)
            scale = amax / E4M3_MAX
            (g / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(M, N)
            return scale

        # B2: single fused kernel
        q_buf = torch.empty((M, N), device="cuda", dtype=torch.float8_e4m3fn)
        s_buf = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
        def fused():
            ops.matmul_fp8_act(a8, w8, sa, sw)

        # correctness: fused scale == two-pass scale
        s1 = two_pass()
        q2, s2 = ops.matmul_fp8_act(a8, w8, sa, sw)
        s_err = (s1 - s2).abs().max().item()

        t_2p_hot = graph_time(two_pass)
        t_f_hot = graph_time(fused)
        t_2p_cold = cold_time(two_pass)
        t_f_cold = cold_time(fused)
        saved = 2 * M * N * 2  # bf16 write + read skipped (bytes)

        print(f"{M}x{N}x{K:>4} | {t_2p_hot:>18.1f}{t_f_hot:>10.1f}{t_2p_hot/t_f_hot:>7.2f}x | "
              f"{t_2p_cold:>20.1f}{t_f_cold:>10.1f}{t_2p_cold/t_f_cold:>8.2f}x | {saved/1e6:>9.1f}MB "
              f"(scale err {s_err:.1e})", flush=True)
        del a8, sa, w8, sw, out_bf16, q_buf, s_buf
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
