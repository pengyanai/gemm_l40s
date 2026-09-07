"""Every GEMM shape in Qwen3-30B-A3B, at the M values it actually runs at.

Why these shapes: the model is 95% MoE weight, and both its dense projections and its expert
GEMMs land on (N, K) pairs the general sweep in grid_sweep.csv never covered (K=2048, K=768,
N=512, N=1536). This answers "how much does our kernel win where this model actually lives",
against the two things it would replace on L40S: vLLM's Triton blockwise kernel (what vLLM
falls back to below sm90) and torch._scaled_mm (per-tensor only).

M semantics differ by op:
  * dense projections -- M is the number of tokens in the batch/chunk
  * expert GEMMs -- M is the tokens routed to ONE expert, i.e. roughly tokens*8/128, so the
    interesting range is single digits (decode) to a few hundred (chunked prefill)
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from bench_common import (E4M3_MAX, achieved_gbs, blockwise_ref, measure,  # noqa: E402
                          quant_per_tensor, roofline_us, timeit)
from gemm_l40s import ops  # noqa: E402

# vllm wheel is CUDA-13 and cannot import on this CUDA-12.9 pod; kernel extracted verbatim.
from vllm_w8a8_extracted import w8a8_triton_block_scaled_mm  # noqa: E402

SM_COUNT = torch.cuda.get_device_properties(0).multi_processor_count

# (label, N, K, M ladder). Config: 48 layers, hidden 2048, 128 experts top-8,
# moe_intermediate 768, 32 Q heads / 4 KV heads / head_dim 128, vocab 151936.
DECODE_MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
EXPERT_MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
SHAPES = [
    ("q_proj",        4096,   2048, DECODE_MS),
    ("k_proj/v_proj",  512,   2048, DECODE_MS),
    ("qkv merged",    5120,   2048, DECODE_MS),
    ("o_proj",        2048,   4096, DECODE_MS),
    ("moe gate_up",   1536,   2048, EXPERT_MS),
    ("moe down",      2048,    768, EXPERT_MS),
    ("lm_head",     151936,   2048, [1, 8, 32, 128, 512]),
]


def ctas_and_wave(M, N):
    tn = 192 if N % 192 == 0 else 128
    c = -(-M // 128) * -(-N // tn)
    return c, c / SM_COUNT


def main():
    print(f"[gpu] {torch.cuda.get_device_name(0)}  SMs={SM_COUNT}", flush=True)
    print("CTA/wave columns assume a 128-tall tile; dispatch may pick a narrower one.\n")
    hdr = (f"{'M':>6}{'CTA':>7}{'wave':>7} | {'fp8 floor':>10} | {'vLLM tri':>10}{'GB/s':>7} | "
           f"{'ours BW':>9}{'GB/s':>7}{'vs tri':>8} | {'_scaled_mm':>11} | {'ours PT':>9}{'vs smm':>8}")
    for label, N, K, ms in SHAPES:
        print(f"\n=== {label}:  N={N}  K={K} "
              f"{'(N%192)' if N % 192 == 0 else '(N%128 only)'} ===", flush=True)
        print(hdr, flush=True)
        w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        b8_bw, sb_bw = ops.quant_fp8_weight(w)
        b8_pt, s_w = quant_per_tensor(w)
        del w
        for M in ms:
            iters = 200 if M <= 64 else 60
            x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
            a8_bw, sa_bw = ops.quant_fp8_activation(x)
            a8_pt, s_x = quant_per_tensor(x)
            del x
            ref_bw = blockwise_ref(a8_bw, sa_bw, b8_bw, sb_bw)
            ref_pt = (a8_pt.float() @ b8_pt.float().T) * s_x * s_w
            c, wv = ctas_and_wave(M, N)
            us_v, _ = measure(lambda: w8a8_triton_block_scaled_mm(
                a8_bw, b8_bw, sa_bw, sb_bw, [128, 128], torch.bfloat16), ref_bw, iters)
            us_ob, _ = measure(lambda: ops.matmul_fp8_blockwise(a8_bw, b8_bw, sa_bw, sb_bw),
                               ref_bw, iters)
            us_sm, _ = measure(lambda: torch._scaled_mm(
                a8_pt, b8_pt.T, scale_a=s_x, scale_b=s_w, out_dtype=torch.bfloat16), ref_pt, iters)
            us_o, _ = measure(lambda: ops.matmul_fp8(a8_pt, b8_pt, s_x, s_w), ref_pt, iters)
            cell = lambda u: f"{u:>9.1f}u" if u else f"{'unsup':>10}"  # noqa: E731
            gbs = lambda u: f"{achieved_gbs(M, N, K, 1, u):>7.0f}" if u else f"{'-':>7}"  # noqa: E731
            rat = lambda a, b: f"{a/b:>7.2f}x" if (a and b) else f"{'-':>8}"  # noqa: E731
            print(f"{M:>6}{c:>7}{wv:>7.2f} | {roofline_us(M, N, K, 1):>9.1f}u | "
                  f"{cell(us_v)}{gbs(us_v)} | {cell(us_ob)}{gbs(us_ob)}{rat(us_v, us_ob)} | "
                  f"{cell(us_sm)} | {cell(us_o)}{rat(us_sm, us_o)}", flush=True)
            del a8_bw, sa_bw, a8_pt, ref_bw, ref_pt
            torch.cuda.empty_cache()
        del b8_bw, sb_bw, b8_pt
        torch.cuda.empty_cache()

    # Does merging QKV pay? k/v have N=512, which cannot fill the machine at decode M no matter
    # which tile is chosen: 4 CTAs onto 142 SMs. One N=5120 GEMM does the same work in one launch.
    print("\n=== QKV merge: 3 launches (4096 + 512 + 512) vs 1 launch (5120) ===", flush=True)
    print(f"{'M':>6}{'split':>10}{'merged':>10}{'gain':>8}", flush=True)
    K = 2048
    parts = []
    for N in (4096, 512, 512):
        w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        parts.append(ops.quant_fp8_weight(w)); del w
    wm = torch.randn((5120, K), device="cuda", dtype=torch.bfloat16) * 0.05
    b8m, sbm = ops.quant_fp8_weight(wm); del wm
    for M in [1, 4, 16, 64, 256]:
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        a8, sa = ops.quant_fp8_activation(x); del x
        split = timeit(lambda: [ops.matmul_fp8_blockwise(a8, b, sa, sb) for b, sb in parts],
                       iters=100)
        merged = timeit(lambda: ops.matmul_fp8_blockwise(a8, b8m, sa, sbm), iters=100)
        print(f"{M:>6}{split:>9.1f}u{merged:>9.1f}u{split/merged:>7.2f}x", flush=True)
        del a8, sa
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
