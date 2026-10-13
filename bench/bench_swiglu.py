"""SwiGLU fused into the GEMM epilogue vs the three-kernel chain it replaces.

The chain a Qwen3 MoE layer runs today is: gate_up GEMM (2F wide, bf16 out) -> silu_mul_quant
(read 2F bf16, write F fp8 + scales) -> down GEMM. The fused entry computes silu(gate)*up from
two fp32 accumulators inside the gate_up epilogue, so the (M,2F) bf16 write and its read both
disappear -- 6 bytes per output element of HBM traffic on a card whose weights never fit L2.

A arm: matmul_fp8_blockwise(2F wide) + silu_mul_quant   (two kernels, bf16 intermediate)
B arm: matmul_fp8_swiglu_act                            (one kernel, no intermediate)

Three clocks per shape, because they answer different questions and disagree by 2.4x:

  eager  -- one call, event-timed. The arms differ in KERNEL COUNT (2 vs 1), so this is the
            honest per-call number and the only one that prices the fusion itself.
  graph  -- 5 calls captured in a CUDA graph, divided by 5. This removes per-launch CPU cost,
            which the 2-kernel arm pays twice and the fused arm once: at decode M the GPU work
            is only a few microseconds, so the graph clock flatters the 2-kernel arm and
            measuring ONLY this way made the fusion look 0.45x when eager says 1.34x.
  cold   -- 160MB scrub before each call: serving-realistic on a 48GB card where every layer
            re-reads its weights, and the clock the HBM-traffic saving should show up in.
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

# (M, F, K): F is the per-expert intermediate width, K the hidden size. The first three are
# Qwen3-30B-A3B MoE shapes (K=2048, F=1536) at decode, small-batch and prefill M; the rest are
# dense MLP shapes.
SHAPES = [(1, 1536, 2048), (32, 1536, 2048), (256, 1536, 2048),
          (128, 2048, 3072), (1024, 2048, 3072), (4096, 4096, 4096)]
_SCRUB = torch.empty(160 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")


def eager_time(fn, iters=30):
    """One call per measurement, event-timed. Prices the kernels AND their launches as a
    serving path actually pays them when it is not graph-captured."""
    import statistics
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
    import statistics
    return statistics.median(ts)


def main():
    torch.manual_seed(0)
    print(f"[gpu] {torch.cuda.get_device_name(0)}  (SwiGLU fused into the gate_up epilogue)\n")
    print("A arm = blockwise GEMM (2F wide, bf16) + silu_mul_quant;  B arm = one fused kernel.")
    print("eager is the honest clock (the arms differ in kernel count); graph removes the "
          "launch cost the 2-kernel arm pays twice.\n")
    print(f"{'M×F×K':>17} | {'A eager':>8}{'B eager':>8}{'win':>7} | "
          f"{'A graph':>8}{'B graph':>8}{'win':>7} | "
          f"{'A cold':>8}{'B cold':>8}{'win':>7} | {'saved':>9}")
    for M, F, K in SHAPES:
        a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
        w1 = torch.randn((2 * F, K), device="cuda", dtype=torch.bfloat16) * 0.1
        a8, sa = ops.quant_fp8_activation(a)
        w8, sw = ops.quant_fp8_weight(w1)

        gu = torch.empty((M, 2 * F), device="cuda", dtype=torch.bfloat16)

        def two_pass():
            ops.matmul_fp8_blockwise(a8, w8, sa, sw, out=gu)
            return ops.silu_mul_quant(gu)

        q_buf = torch.empty((M, F), device="cuda", dtype=torch.float8_e4m3fn)
        s_buf = torch.empty((M, F // 128), device="cuda", dtype=torch.float32)

        def fused():
            ops.matmul_fp8_swiglu_act(a8, w8, sa, sw, out=q_buf, out_scale=s_buf)

        # same-arm correctness: the fused scales must match the two-kernel chain's
        _, s1 = two_pass()
        q2, s2 = ops.matmul_fp8_swiglu_act(a8, w8, sa, sw)
        s_rel = ((s1.float() - s2.float()).abs().max()
                 / s1.float().abs().max().clamp_min(1e-12)).item()

        a_e, b_e = eager_time(two_pass), eager_time(fused)
        a_g, b_g = graph_time(two_pass), graph_time(fused)
        a_c, b_c = cold_time(two_pass), cold_time(fused)
        saved = 2 * M * 2 * F * 2   # (M,2F) bf16 written + read

        print(f"{M}x{F}x{K:>5} | {a_e:>8.1f}{b_e:>8.1f}{a_e/b_e:>6.2f}x | "
              f"{a_g:>8.1f}{b_g:>8.1f}{a_g/b_g:>6.2f}x | "
              f"{a_c:>8.1f}{b_c:>8.1f}{a_c/b_c:>6.2f}x | {saved/1e6:>6.2f}MB "
              f"(scale rel {s_rel:.0e})", flush=True)
        del a8, sa, w8, sw, gu, q_buf, s_buf
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
