"""bf16 tuning sweep on L40S: warp-count / tile / stage / kTileK, vs cuBLAS bf16."""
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
BUILD = os.path.join(HERE, "build_v3")
os.makedirs(BUILD, exist_ok=True)
t0 = time.time()
ext = cpp_ext.load(name="gemm_v3", sources=[os.path.join(HERE, "variants3.cu")],
                   extra_cuda_cflags=["-O2", "-std=c++17"],
                   extra_include_paths=[os.path.join(CUTLASS, "include"),
                                        os.path.join(CUTLASS, "tools/util/include")],
                   build_directory=BUILD, verbose=False)
print(f"[build] {time.time()-t0:.0f}s", flush=True)
NAMES, ISBF = ext.names3(), ext.isbf3()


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
ap.add_argument("--shapes", default="1024x3072x3072,4096x3072x3072,4096x6144x6144,8192x12288x3072")
args = ap.parse_args()
print(f"{'id':<4}{'config':<26}{'smem':>7}{'regs':>6}{'lmem':>7}{'ctas/SM':>9}{'acc/thr':>9}", flush=True)
for i, nm in enumerate(NAMES):
    tm, tn, tk, st, thr, smem, regs, lmem, occ, acc = ext.attrs_v3(i)
    flag = " SPILL" if lmem else ""
    print(f"{i:<4}{nm:<26}{smem/1024:>6.0f}K{regs:>6}{lmem:>6}B{occ:>9}{acc:>9}{flag}", flush=True)

torch.manual_seed(0)
for spec in args.shapes.split(","):
    M, N, K = (int(x) for x in spec.split("x"))
    print(f"\n=== {spec} ===", flush=True)
    for dt, tag in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
        a = torch.randn((M, K), device="cuda", dtype=dt) * 0.1
        b = torch.randn((N, K), device="cuda", dtype=dt) * 0.1
        ref = a.float() @ b.float().T
        us = timeit(lambda: a @ b.T)
        base = us
        print(f"  cuBLAS {tag}                       {us:8.1f}us {2*M*N*K/us/1e6:6.1f} TF  1.00x", flush=True)
        for v, nm in enumerate(NAMES):
            if bool(ISBF[v]) != (dt is torch.bfloat16):
                continue
            tm, tn, tk = ext.attrs_v3(v)[0:3]
            occ = ext.attrs_v3(v)[8]
            if M % tm or N % tn or K % tk:
                continue
            if occ == 0:  # smem/regs exceed what allows even one CTA per SM -> would fail to launch
                print(f"  v{v:<2d} {nm:<26} skip (0 CTA/SM: smem/regs too large)", flush=True)
                continue
            try:
                out = ext.forward_v3(a, b, v)
                torch.cuda.synchronize()
            except Exception as ex:  # noqa: BLE001
                print(f"  v{v:<2d} {nm:<26} FAILED {str(ex)[:70]}", flush=True)
                continue
            err = out.float().sub(ref).abs().max().item()
            u = timeit(lambda v=v: ext.forward_v3(a, b, v))
            print(f"  v{v:<2d} {nm:<26} {u:8.1f}us {2*M*N*K/u/1e6:6.1f} TF {base/u:5.2f}x "
                  f"maxerr={err:.2e}", flush=True)
        del a, b, ref
        torch.cuda.empty_cache()
