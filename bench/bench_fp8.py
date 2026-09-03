"""FP8 config sweep on L40S vs torch._scaled_mm (CUTLASS sm89) and cuBLAS bf16."""
import argparse
import os
import statistics
import time

import torch
import torch.utils.cpp_extension as cpp_ext

HERE = os.path.dirname(os.path.abspath(__file__))
CUTLASS = os.environ.get("CUTLASS_DIR",
                         os.path.join(HERE, "..", "gemm_l40s", "csrc", "cutlass-3.5.0"))
os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH", "8.9")
for flag in ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
             "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"]:
    try:
        cpp_ext.COMMON_NVCC_FLAGS.remove(flag)
    except ValueError:
        pass
BUILD = os.path.join(HERE, "build_fp8")
os.makedirs(BUILD, exist_ok=True)
t0 = time.time()
ext = cpp_ext.load(name="gemm_fp8_variants", sources=[os.path.join(HERE, "variants_fp8.cu")],
                   extra_cuda_cflags=["-O2", "-std=c++17"],
                   extra_include_paths=[os.path.join(CUTLASS, "include"),
                                        os.path.join(CUTLASS, "tools/util/include")],
                   build_directory=BUILD, verbose=False)
print(f"[build] {time.time() - t0:.0f}s", flush=True)
NAMES = ext.names_fp8()


def timeit(fn, iters=80, warmup=20):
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


ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="1024x3072x3072,4096x3072x3072,4096x6144x6144,8192x12288x3072,1024x4096x4096,4096x4096x4096")
args = ap.parse_args()
print(f"{'id':<4}{'config':<30}{'thr':>5}{'smem':>7}{'regs':>6}{'lmem':>7}{'ctas/SM':>9}{'accregs':>9}")
for i, nm in enumerate(NAMES):
    tm, tn, tk, st, thr, smem, regs, lmem, occ, accregs, promote = ext.attrs_fp8(i)
    print(f"{i:<4}{nm:<30}{thr:>5}{smem / 1024:>6.0f}K{regs:>6}{lmem:>6}B{occ:>9}{accregs:>9}"
          f"{' SPILL' if lmem else ''}", flush=True)

torch.manual_seed(0)
one = torch.tensor(1.0, device="cuda")
for spec in args.shapes.split(","):
    M, N, K = (int(x) for x in spec.split("x"))
    a16 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    b16 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, b8 = a16.to(torch.float8_e4m3fn), b16.to(torch.float8_e4m3fn)
    ref = a8.float() @ b8.float().T                    # exact products of the quantised values
    sa = torch.ones(1, device="cuda"); sb = torch.ones(1, device="cuda")
    print(f"\n=== {spec} ===", flush=True)
    us = timeit(lambda: a16 @ b16.T)
    print(f"  cuBLAS bf16                     {us:8.1f}us {2 * M * N * K / us / 1e6:6.1f} TF", flush=True)
    us_sm = timeit(lambda: torch._scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
    sm_out = torch._scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16).float()
    e = (sm_out - ref).abs().max().item()
    print(f"  torch._scaled_mm (bf16 out)     {us_sm:8.1f}us {2 * M * N * K / us_sm / 1e6:6.1f} TF  1.00x maxerr={e:.2e}", flush=True)
    for v, nm in enumerate(NAMES):
        tm, tn, tk = ext.attrs_fp8(v)[0:3]
        if M % tm or N % tn or K % tk or ext.attrs_fp8(v)[8] == 0:
            continue
        try:
            out = ext.forward_fp8_v(a8, b8, sa, sb, v)
            torch.cuda.synchronize()
        except Exception as ex:  # noqa: BLE001
            print(f"  v{v:<2d} {nm:<30} FAILED {str(ex)[:80]}", flush=True)
            continue
        err = (out.float() - ref).abs().max().item()
        u = timeit(lambda v=v: ext.forward_fp8_v(a8, b8, sa, sb, v))
        d_sm = (out.float() - sm_out).abs().max().item()
        print(f"  v{v:<2d} {nm:<30} {u:8.1f}us {2 * M * N * K / u / 1e6:6.1f} TF {us_sm / u:5.2f}x "
              f"maxerr={err:.2e} vs_scaled_mm={d_sm:.2e}", flush=True)
    # blockwise-scaled path (shipped config) vs the per-tensor path
    try:
        import sys
        sys.path.insert(0, os.path.join(HERE, ".."))
        from gemm_l40s import ops as _ops
        sa_bw = torch.ones((M, K // 128), device="cuda", dtype=torch.float32)
        sb_bw = torch.ones((N // 128, K // 128), device="cuda", dtype=torch.float32)
        out_bw = _ops.matmul_fp8_blockwise(a8, b8, sa_bw, sb_bw)
        torch.cuda.synchronize()
        err_bw = (out_bw.float() - ref).abs().max().item()
        u_bw = timeit(lambda: _ops.matmul_fp8_blockwise(a8, b8, sa_bw, sb_bw))
        u_pt = timeit(lambda: _ops.matmul_fp8(a8, b8))
        print(f"  shipped per-tensor (ops)        {u_pt:8.1f}us {2 * M * N * K / u_pt / 1e6:6.1f} TF", flush=True)
        print(f"  shipped blockwise  (ops)        {u_bw:8.1f}us {2 * M * N * K / u_bw / 1e6:6.1f} TF "
              f"(+{(u_bw / u_pt - 1) * 100:.1f}% vs per-tensor) maxerr={err_bw:.2e}", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"  blockwise section failed: {str(ex)[:100]}", flush=True)
    del a16, b16, a8, b8, ref
    torch.cuda.empty_cache()
