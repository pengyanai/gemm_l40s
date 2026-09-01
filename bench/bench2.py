"""Round-2 benchmark: bf16 vs fp16, L2 group-M rasterization (swizzle), against cuBLAS on L40S.

CUTLASS_DIR selects the CUTLASS version under test; defaults to the repo submodule (v4.7.1).
"""
import argparse
import os
import statistics
import time

import torch
import torch.utils.cpp_extension as cpp_ext

HERE = os.path.dirname(os.path.abspath(__file__))
CUTLASS = os.environ.get("CUTLASS_DIR",
                         os.path.join(HERE, "..", "gemm_l40s", "csrc", "cutlass-3.5.0"))
ARCH = os.environ.get("GEMM_ARCH", "8.9")
TAG = os.environ.get("GEMM_TAG", "v2")
os.environ["TORCH_CUDA_ARCH_LIST"] = ARCH
for flag in ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
             "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"]:
    try:
        cpp_ext.COMMON_NVCC_FLAGS.remove(flag)
    except ValueError:
        pass

BUILD = os.path.join(HERE, "build_" + TAG)
os.makedirs(BUILD, exist_ok=True)
t0 = time.time()
ext = cpp_ext.load(name="gemm_v2_" + TAG, sources=[os.path.join(HERE, "variants2.cu")],
                   extra_cuda_cflags=["-O2", "-std=c++17"],
                   extra_include_paths=[os.path.join(CUTLASS, "include"),
                                        os.path.join(CUTLASS, "tools/util/include")],
                   build_directory=BUILD, verbose=False)
print(f"[build] {time.time()-t0:.0f}s arch={ARCH} cutlass={CUTLASS} tag={TAG}", flush=True)

NAMES = ext.names2()
ISBF = ext.is_bf16()
SM = torch.cuda.get_device_properties(0).multi_processor_count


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="1024x3072x3072,4096x3072x3072,4096x6144x6144,8192x12288x3072")
    args = ap.parse_args()
    print(f"[gpu] SMs={SM} torch={torch.__version__}", flush=True)
    for i, nm in enumerate(NAMES):
        tm, tn, tk, st, thr, smem, regs, lmem, occ = ext.attrs_v2(i)
        print(f"  {i:2d} {nm:32s} tile={tm}x{tn}x{tk} s={st} smem={smem/1024:.0f}KB regs={regs} "
              f"lmem={lmem}B ctas/SM={occ}", flush=True)
    torch.manual_seed(0)
    for spec in args.shapes.split(","):
        M, N, K = (int(x) for x in spec.split("x"))
        print(f"\n=== M={M} N={N} K={K} ===", flush=True)
        for dt, tag in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
            a = torch.randn((M, K), device="cuda", dtype=dt) * 0.1
            b = torch.randn((N, K), device="cuda", dtype=dt) * 0.1
            ref = a.float() @ b.float().T
            us = timeit(lambda: a @ b.T)
            e = (a @ b.T).float().sub(ref).abs().max().item()
            print(f"  cublas_{tag:4s}                           {us:8.1f}us {2*M*N*K/us/1e6:6.1f} TFLOPS "
                  f"maxerr={e:.2e}", flush=True)
            for v, nm in enumerate(NAMES):
                if bool(ISBF[v]) != (dt is torch.bfloat16):
                    continue
                tm, tn = ext.attrs_v2(v)[0], ext.attrs_v2(v)[1]
                if M % tm or N % tn or K % 32:
                    continue
                out = ext.forward_v2(a, b, v)
                torch.cuda.synchronize()
                err = out.float().sub(ref).abs().max().item()
                u = timeit(lambda v=v: ext.forward_v2(a, b, v))
                print(f"  v{v:<2d} {nm:32s} {u:8.1f}us {2*M*N*K/u/1e6:6.1f} TFLOPS maxerr={err:.2e}",
                      flush=True)
            del a, b, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
