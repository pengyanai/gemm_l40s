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

_SCRUB = torch.empty(160 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
E, N, K, TOPK, BLK = 128, 2048, 768, 8, 128
TOKENS = [1, 32, 256, 2048]


def eager_time(fn, iters=20):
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


def graph_time(fn, reps=3, iters=20):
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
    return timeit(g.replay, iters=iters, warmup=3) / reps


def cold_time(fn, iters=10):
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


def build_routing(T):
    ids = torch.rand((T, E), device="cuda").topk(TOPK, dim=1).indices.int()
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E)
    slots, experts, pos = [], [], 0
    for e in range(E):
        c = int(counts[e])
        if c == 0:
            continue
        chunk = order[pos:pos + c].int()
        pos += c
        slots.append(chunk // TOPK)
        pad = (-c) % BLK
        if pad:
            slots.append(torch.full((pad,), -1, dtype=torch.int32, device="cuda"))
        experts.append(torch.full(((c + pad) // BLK,), e, dtype=torch.int32, device="cuda"))
    return torch.cat(slots), torch.cat(experts)


def main():
    torch.manual_seed(0)
    print(f"[gpu] {torch.cuda.get_device_name(0)}  (grouped B2, Qwen3 MoE down)\n")
    print(f"E={E} N={N} K={K} top-{TOPK} block_m={BLK};  A arm = grouped GEMM + quant_act_bf16")
    print(f"{'tokens':>7}{'P':>8} | {'A eager':>8}{'B eager':>8}{'win':>7} | "
          f"{'A graph':>8}{'B graph':>8}{'win':>7} | "
          f"{'A cold':>8}{'B cold':>8}{'win':>7}")

    w = torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w8 = torch.empty((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    sws = []
    for e in range(E):
        q, s = ops.quant_fp8_weight(w[e])
        w8[e] = q
        sws.append(s)
    sw = torch.stack(sws)
    del w
    torch.cuda.empty_cache()

    for T in TOKENS:
        x = torch.randn((T, K), device="cuda", dtype=torch.bfloat16) * 0.1
        a8, sa = ops.quant_fp8_activation(x)
        slots, experts = build_routing(T)
        P = int(slots.numel())
        out_bf16 = torch.empty((P, N), device="cuda", dtype=torch.bfloat16)

        def two_pass():
            ops.moe_blockwise_gemm(a8, w8, sa, sw, slots, experts, BLK, out=out_bf16)
            return ops.quant_fp8_activation(out_bf16)

        q_buf = torch.empty((P, N), device="cuda", dtype=torch.float8_e4m3fn)
        s_buf = torch.empty((P, N // 128), device="cuda", dtype=torch.float32)

        def fused():
            ops.moe_blockwise_gemm_act(a8, w8, sa, sw, slots, experts, BLK,
                                       out=q_buf, out_scale=s_buf)

        a_e, b_e = eager_time(two_pass), eager_time(fused)
        a_g, b_g = graph_time(two_pass), graph_time(fused)
        a_c, b_c = cold_time(two_pass), cold_time(fused)

        print(f"{T:>7}{P:>8} | {a_e:>8.1f}{b_e:>8.1f}{a_e/b_e:>6.2f}x | "
              f"{a_g:>8.1f}{b_g:>8.1f}{a_g/b_g:>6.2f}x | "
              f"{a_c:>8.1f}{b_c:>8.1f}{a_c/b_c:>6.2f}x", flush=True)
        del x, a8, sa, slots, experts, out_bf16, q_buf, s_buf
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
