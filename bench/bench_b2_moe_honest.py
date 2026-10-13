"""Grouped B2 (MoE down GEMM writing fp8 activations) re-measured honestly.

The 5.97x headline for MoE down landed in bench/data/b2_moe_down.log with no script in the tree,
so it is neither reproducible nor auditable -- and the dense B2 bench it was modelled on priced
the fused kernel against a torch-fallback quantisation (.float/amax/divide/cast) that ops.py
itself calls "four times off roofline". This rebuilds the measurement with the A arm running the
repo's single-pass CUDA quant kernel, which is what a serving chain actually runs.

A arm: moe_blockwise_gemm(bf16 out) + quant_act_bf16
B arm: moe_blockwise_gemm_act        (epilogue quantises)

Shape: Qwen3-30B-A3B MoE down -- N=2048 (hidden), K=768 (per-expert intermediate), 128 experts,
top-8, padded to block_m=128. The slot count P is what moe_align_block_size produces.
"""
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
    print("For reference the torch-fallback A arm (what the 5.97x figure used) is also timed.\n")
    print(f"{'tokens':>7}{'P':>8} | {'A eager':>8}{'B eager':>8}{'win':>7} | "
          f"{'A graph':>8}{'B graph':>8}{'win':>7} | "
          f"{'A cold':>8}{'B cold':>8}{'win':>7} | {'torch-fb':>9}{'(old)':>8}")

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

        def two_pass_torch_fallback():
            ops.moe_blockwise_gemm(a8, w8, sa, sw, slots, experts, BLK, out=out_bf16)
            g = out_bf16.float().reshape(P, N // 128, 128)
            amax = g.abs().amax(dim=-1).clamp_min(1e-12)
            scale = amax / 448.0
            (g / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(P, N)
            return scale

        q_buf = torch.empty((P, N), device="cuda", dtype=torch.float8_e4m3fn)
        s_buf = torch.empty((P, N // 128), device="cuda", dtype=torch.float32)

        def fused():
            ops.moe_blockwise_gemm_act(a8, w8, sa, sw, slots, experts, BLK,
                                       out=q_buf, out_scale=s_buf)

        a_e, b_e = eager_time(two_pass), eager_time(fused)
        a_g, b_g = graph_time(two_pass), graph_time(fused)
        a_c, b_c = cold_time(two_pass), cold_time(fused)
        fb_e = eager_time(two_pass_torch_fallback)

        print(f"{T:>7}{P:>8} | {a_e:>8.1f}{b_e:>8.1f}{a_e/b_e:>6.2f}x | "
              f"{a_g:>8.1f}{b_g:>8.1f}{a_g/b_g:>6.2f}x | "
              f"{a_c:>8.1f}{b_c:>8.1f}{a_c/b_c:>6.2f}x | "
              f"{fb_e:>9.1f}{fb_e/b_e:>7.2f}x", flush=True)
        del x, a8, sa, slots, experts, out_bf16, q_buf, s_buf
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
