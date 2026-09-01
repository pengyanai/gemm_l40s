"""L40S GEMM benchmark: original gemm_l40s kernel + tile/stage/accumulator variants vs cuBLAS / Triton.

Usage (from /tmp/gemm):  python bench/bench.py [--quick] [--json out.json]
Requires CUTLASS_DIR env (path containing include/cute).
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.utils.cpp_extension as cpp_ext

HERE = os.path.dirname(os.path.abspath(__file__))
CUTLASS = os.environ.get("CUTLASS_DIR", os.path.join(HERE, "..", "gemm_l40s", "csrc", "cutlass-3.5.0"))
ARCH = os.environ.get("GEMM_ARCH", "8.9")
os.environ["TORCH_CUDA_ARCH_LIST"] = ARCH
for flag in ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
             "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"]:
    try:
        cpp_ext.COMMON_NVCC_FLAGS.remove(flag)
    except ValueError:
        pass

BUILD = os.path.join(HERE, "build_" + ARCH.replace(".", ""))
os.makedirs(BUILD, exist_ok=True)
t0 = time.time()
ext = cpp_ext.load(
    name="gemm_variants_" + ARCH.replace(".", ""),
    sources=[os.path.join(HERE, "variants.cu")],
    extra_cuda_cflags=["-O2", "-std=c++17"],
    extra_include_paths=[os.path.join(CUTLASS, "include"), os.path.join(CUTLASS, "tools/util/include")],
    build_directory=BUILD, verbose=False)
print(f"[build] {time.time()-t0:.0f}s arch={ARCH}", flush=True)

NAMES = ext.names()
SM_COUNT = torch.cuda.get_device_properties(0).multi_processor_count
FLUSH = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")  # > 48MB L2


def flush_l2():
    FLUSH.fill_(0)


def bench_fn(fn, iters=100, warmup=20, cold=False):
    """Median kernel time in us via CUDA events. cold=True flushes L2 before every call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if cold:
            flush_l2()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000)
    return statistics.median(times), min(times)


def tflops(m, n, k, us):
    return 2.0 * m * n * k / (us * 1e-6) / 1e12


def cta_waves(m, n, tm, tn, per_sm=1):
    ctas = (m // tm) * (n // tn)
    return ctas, ctas / (SM_COUNT * per_sm)


def err_stats(out, ref):
    d = (out.float() - ref).abs()
    return d.max().item(), (d / (ref.abs() + 1e-3)).mean().item()


def triton_matmul_factory():
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None

    @triton.autotune(
        configs=[
            triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP": 8}, num_stages=3, num_warps=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP": 8}, num_stages=4, num_warps=4),
            triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP": 8}, num_stages=3, num_warps=8),
            triton.Config({"BM": 128, "BN": 192, "BK": 32, "GROUP": 8}, num_stages=3, num_warps=4),
            triton.Config({"BM": 128, "BN": 192, "BK": 32, "GROUP": 8}, num_stages=3, num_warps=8),
            triton.Config({"BM": 256, "BN": 128, "BK": 32, "GROUP": 8}, num_stages=3, num_warps=8),
            triton.Config({"BM": 128, "BN": 64, "BK": 32, "GROUP": 8}, num_stages=4, num_warps=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP": 8}, num_stages=4, num_warps=4),
        ],
        key=["M", "N", "K"])
    @triton.jit
    def mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbn, sbk, scm, scn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
                  ACC16: tl.constexpr):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        offs_m = (pid_m * BM + tl.arange(0, BM)) % M
        offs_n = (pid_n * BN + tl.arange(0, BN)) % N
        offs_k = tl.arange(0, BK)
        a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
        b_ptrs = b_ptr + offs_n[None, :] * sbn + offs_k[:, None] * sbk
        if ACC16:
            acc = tl.zeros((BM, BN), dtype=tl.float16)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, tl.cdiv(K, BK)):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            if ACC16:
                acc = tl.dot(a, b, acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BK * sak
            b_ptrs += BK * sbk
        c = acc.to(tl.float16)
        offs_cm = pid_m * BM + tl.arange(0, BM)
        offs_cn = pid_n * BN + tl.arange(0, BN)
        c_ptrs = c_ptr + scm * offs_cm[:, None] + scn * offs_cn[None, :]
        tl.store(c_ptrs, c)

    def matmul(a, b, acc16=False):
        M, K = a.shape
        N = b.shape[0]
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)
        grid_fn = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(N, META["BN"]),)  # noqa: E731
        mm_kernel[grid_fn](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                           c.stride(0), c.stride(1), ACC16=acc16)
        return c, mm_kernel.best_config

    return matmul


def profile_cublas_kernel(a, b):
    """Return the cuBLAS kernel name torch.matmul dispatches to (reveals tile/stage choice)."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            a @ b.T
        torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages() if "gemm" in e.key.lower() or "cutlass" in e.key.lower()]
    return names[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--cold", action="store_true", help="also measure with L2 flushed")
    ap.add_argument("--variants", default=None, help="comma list of variant ids")
    args = ap.parse_args()

    dev = torch.cuda.get_device_properties(0)
    print(f"[gpu] {dev.name} SMs={SM_COUNT} L2={dev.L2_cache_size>>20}MB torch={torch.__version__}", flush=True)

    print("[variants]")
    for i, nm in enumerate(NAMES):
        tm, tn, tk, st, thr, smem, regs, lmem, occ = ext.attrs_v(i)
        print(f"  {i:2d} {nm:28s} tile={tm}x{tn}x{tk} stages={st} threads={thr} smem={smem/1024:.0f}KB "
              f"regs={regs} lmem={lmem}B ctas/SM={occ}", flush=True)

    shapes = [(1024, 3072, 3072)]
    if not args.quick:
        shapes += [(256, 3072, 3072), (512, 3072, 3072), (2048, 3072, 3072), (4096, 3072, 3072),
                   (8192, 3072, 3072), (1024, 6144, 3072), (1024, 3072, 6144), (1024, 3072, 12288),
                   (4096, 6144, 6144), (8192, 12288, 3072), (2048, 6144, 6144)]
    vids = list(range(len(NAMES)))
    if args.variants:
        vids = [int(x) for x in args.variants.split(",")]

    tmm = triton_matmul_factory()
    results = []
    torch.manual_seed(0)
    for (M, N, K) in shapes:
        a = (torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1)
        b = (torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1)
        ref = a.float() @ b.float().T
        print(f"\n=== M={M} N={N} K={K}  ({2*M*N*K/1e9:.1f} GFLOP) ===", flush=True)
        rows = []

        def rec(name, fn, tm=None, tn=None, per_sm=1, extra=""):
            out = fn()
            mx, rel = err_stats(out, ref)
            us, us_min = bench_fn(fn)
            cold_us = bench_fn(fn, iters=30, warmup=5, cold=True)[0] if args.cold else None
            ctas, waves = cta_waves(M, N, tm, tn, per_sm) if tm else (None, None)
            row = dict(M=M, N=N, K=K, name=name, us=us, us_min=us_min, cold_us=cold_us,
                       tflops=tflops(M, N, K, us), max_abs_err=mx, mean_rel_err=rel,
                       ctas=ctas, waves=waves, extra=extra)
            rows.append(row)
            wv = f"ctas={ctas:4d} waves={waves:.2f}" if ctas else ""
            cs = f" cold={cold_us:8.1f}us" if cold_us else ""
            print(f"  {name:30s} {us:8.1f}us (min {us_min:7.1f}) {row['tflops']:6.1f} TFLOPS{cs} "
                  f"maxerr={mx:.3e} relerr={rel:.2e} {wv} {extra}", flush=True)

        torch.backends.cuda.matmul.allow_fp16_accumulation = False
        rec("cublas_f32acc", lambda: a @ b.T, extra=str(profile_cublas_kernel(a, b)))
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            rec("cublas_f16acc", lambda: a @ b.T, extra=str(profile_cublas_kernel(a, b)))
            torch.backends.cuda.matmul.allow_fp16_accumulation = False
        for v in vids:
            tm, tn, tk, st, thr, smem, regs, lmem, occ = ext.attrs_v(v)
            if M % tm or N % tn or K % tk:
                print(f"  {NAMES[v]:30s} skip (shape not divisible by {tm}x{tn}x{tk})")
                continue
            rec("v%d:%s" % (v, NAMES[v]), lambda v=v: ext.forward_v(a, b, v), tm, tn, per_sm=occ)
        if tmm is not None:
            for acc16 in (False, True):
                try:
                    out, cfgb = tmm(a, b, acc16)
                    torch.cuda.synchronize()
                    rec("triton_" + ("f16acc" if acc16 else "f32acc"), lambda acc16=acc16: tmm(a, b, acc16)[0],
                        extra=str(cfgb))
                except Exception as e:  # noqa: BLE001
                    print(f"  triton acc16={acc16} failed: {str(e)[:120]}")
        results += rows
        del a, b, ref
        torch.cuda.empty_cache()

    print("\n[clocks after run]")
    os.system("nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
