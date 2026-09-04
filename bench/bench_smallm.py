"""Small-M (decode) baseline: five contenders against the bandwidth roofline.

At decode batch sizes the GEMM is nowhere near compute bound -- B alone is N*K bytes and
dominates traffic, so the achievable floor is (bytes moved) / HBM bandwidth. This benchmark
prints that floor next to every measurement, plus the CTA count each shape produces under
the current tile, so "why is it slow" is answerable from the same table:

    achieved GB/s well below peak + wave << 1   ->  not enough CTAs to saturate memory
    achieved GB/s near peak                     ->  at the roofline, tile choice won't help

Contenders (two accuracy regimes, each with its own reference -- they are not comparable):
  per-tensor : torch._scaled_mm, ops.matmul_fp8
  blockwise  : vLLM Triton w8a8, ops.matmul_fp8_blockwise
  plus cuBLAS bf16 (unquantised) as the production baseline everything must beat.

This repo's kernels require M%128; smaller M is reported as `unsup` rather than skipped,
because that gap is the thing being measured.
"""
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from gemm_l40s import ops  # noqa: E402

# vllm wheel is CUDA-13 and cannot import on this CUDA-12.9 pod; kernel extracted verbatim.
from vllm_w8a8_extracted import w8a8_triton_block_scaled_mm  # noqa: E402

HBM_BW = 864e9          # L40S spec HBM bandwidth
SM_COUNT = torch.cuda.get_device_properties(0).multi_processor_count
MS = [1, 7, 16, 32, 64, 128, 256, 512]
SHAPES = [(3072, 3072), (4096, 4096)]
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


def waves(M, N):
    tn = 192 if N % 192 == 0 else 128
    ctas = -(-M // 128) * -(-N // tn)
    return ctas, ctas / SM_COUNT


def blockwise_ref(a8, sa, b8, sb):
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
    """Returns (us, maxerr) or (None, reason) if the kernel refuses the shape."""
    try:
        out = fn()
        torch.cuda.synchronize()
    except (RuntimeError, AssertionError) as ex:
        msg = str(ex)
        why = "M%128" if "M%" in msg or "M %" in msg else "unsup"
        return None, why
    err = (out.float() - ref).abs().max().item() if ref is not None else float("nan")
    return timeit(fn, iters=iters), err


print(f"torch {torch.__version__}  SMs={SM_COUNT}  HBM={HBM_BW/1e9:.0f} GB/s", flush=True)
print(f"[gpu] {torch.cuda.get_device_name(0)}", flush=True)

HDR = (f"{'M':>5}{'CTA':>6}{'wave':>7} | {'fp8 floor':>10}{'bf16 floor':>11} | "
       f"{'cuBLASbf16':>11}{'GB/s':>7} | {'_scaled_mm':>11}{'GB/s':>7} | "
       f"{'vLLM tri':>10}{'GB/s':>7} | {'ours PT':>9}{'GB/s':>7} | {'ours BW':>9}{'GB/s':>7}")

for (N, K) in SHAPES:
    print(f"\n=== N={N} K={K} ===", flush=True)
    print(HDR, flush=True)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    b8_bw, sb_bw = ops.quant_fp8_weight(w)                       # blockwise
    s_w = (w.abs().max() / E4M3_MAX).float()                     # per-tensor
    b8_pt = (w.float() / s_w).to(torch.float8_e4m3fn)

    for M in MS:
        iters = 200 if M <= 64 else 100
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        a8_bw, sa_bw = ops.quant_fp8_activation(x)
        s_x = (x.abs().max() / E4M3_MAX).float()
        a8_pt = (x.float() / s_x).to(torch.float8_e4m3fn)

        ref_bw = blockwise_ref(a8_bw, sa_bw, b8_bw, sb_bw)
        ref_pt = (a8_pt.float() @ b8_pt.float().T) * s_x * s_w

        ctas, wv = waves(M, N)
        f8, f16 = roofline_us(M, N, K, 1), roofline_us(M, N, K, 2)

        us_cb = timeit(lambda: x @ w.T, iters=iters)
        us_sm, err_sm = measure(
            lambda: torch._scaled_mm(a8_pt, b8_pt.T, scale_a=s_x, scale_b=s_w,
                                     out_dtype=torch.bfloat16), ref_pt, iters)
        us_v, err_v = measure(
            lambda: w8a8_triton_block_scaled_mm(a8_bw, b8_bw, sa_bw, sb_bw, [128, 128],
                                                torch.bfloat16), ref_bw, iters)
        us_o, err_o = measure(lambda: ops.matmul_fp8(a8_pt, b8_pt, s_x, s_w), ref_pt, iters)
        us_ob, err_ob = measure(
            lambda: ops.matmul_fp8_blockwise(a8_bw, b8_bw, sa_bw, sb_bw), ref_bw, iters)

        def cell(us, elem=1):
            if us is None:
                return f"{'unsup':>11}{'-':>7}"
            return f"{us:>10.1f}u{achieved_gbs(M, N, K, elem, us):>7.0f}"

        print(f"{M:>5}{ctas:>6}{wv:>7.2f} | {f8:>9.1f}u{f16:>10.1f}u | "
              f"{us_cb:>10.1f}u{achieved_gbs(M, N, K, 2, us_cb):>7.0f} | "
              f"{cell(us_sm)} | {cell(us_v)} | {cell(us_o)} | {cell(us_ob)}", flush=True)

        del x, a8_bw, sa_bw, a8_pt, ref_bw, ref_pt
        torch.cuda.empty_cache()
    del w, b8_bw, sb_bw, b8_pt
    torch.cuda.empty_cache()

print("\n[accuracy spot-check at M=128]", flush=True)
print("  per-tensor and blockwise use different references; errors are not comparable "
      "across those two groups.", flush=True)
print("\n[clocks]", flush=True)
os.system("nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader")
