"""CUDA GEMM + CUDA quantisation versus fused FP8 output, in microseconds."""
import os
import statistics
import sys

os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH") or "8.9"

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from bench_common import timeit  # noqa: E402
from gemm_l40s import ops  # noqa: E402

# Qwen3-30B-A3B gate_up (N=1536, K=2048) at decode / small batch / prefill, then dense shapes.
SHAPES = [(1, 1536, 2048), (32, 1536, 2048), (256, 1536, 2048), (1024, 1536, 2048),
          (128, 2048, 3072), (1024, 2048, 3072), (4096, 4096, 4096)]
_SCRUB = torch.empty(160 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")


def eager_time(fn, iters=30):
    torch.cuda.synchronize()
    for _ in range(5):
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
    return statistics.median(ts)


def main():
    torch.manual_seed(0)
    print(f"[gpu] {torch.cuda.get_device_name(0)}  (B2 re-measured vs the CUDA quant kernel)\n")
    print("A arm = blockwise GEMM (bf16 out) + quant_act_bf16 (single-pass CUDA kernel).")
    print("B arm = matmul_fp8_act (epilogue quantises through BF16 staging).")
    print(f"{'M×N×K':>17} | {'A eager':>8}{'B eager':>8}{'win':>7} | "
          f"{'A graph':>8}{'B graph':>8}{'win':>7} | "
          f"{'A cold':>8}{'B cold':>8}{'win':>7}")
    for M, N, K in SHAPES:
        a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
        w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
        a8, sa = ops.quant_fp8_activation(a)
        w8, sw = ops.quant_fp8_weight(w)
        out_bf16 = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

        def two_pass():
            ops.matmul_fp8_blockwise(a8, w8, sa, sw, out=out_bf16)
            return ops.quant_fp8_activation(out_bf16)

        q_buf = torch.empty((M, N), device="cuda", dtype=torch.float8_e4m3fn)
        s_buf = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)

        def fused():
            ops.matmul_fp8_act(a8, w8, sa, sw, out=q_buf, out_scale=s_buf)

        a_e, b_e = eager_time(two_pass), eager_time(fused)
        a_g, b_g = graph_time(two_pass), graph_time(fused)
        a_c, b_c = cold_time(two_pass), cold_time(fused)

        print(f"{M}x{N}x{K:>5} | {a_e:>8.1f}{b_e:>8.1f}{a_e/b_e:>6.2f}x | "
              f"{a_g:>8.1f}{b_g:>8.1f}{a_g/b_g:>6.2f}x | "
              f"{a_c:>8.1f}{b_c:>8.1f}{a_c/b_c:>6.2f}x", flush=True)
        del a8, sa, w8, sw, out_bf16, q_buf, s_buf
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
