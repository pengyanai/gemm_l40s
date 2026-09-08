"""Does the grouped kernel write outside its output, and is its own result correct?

Established by call order, not by reading the code: whichever of the grouped and dense kernels
runs FIRST produces the right answer and whatever runs after it is damaged. That is the
signature of an out-of-bounds access, and it is also what produced the run of
cudaErrorInvalidValue failures that were previously misattributed to this pod's fp8 support.

This probe pins down which. It runs exactly one grouped launch, with constant-filled buffers
allocated either side of the output and every input checksummed before and after, and it
compares on the host. One experiment per process: chaining more work after a corrupting kernel
is how the earlier rounds ended up debugging the symptom instead of the cause.
"""
import os
import sys

# setdefault is wrong here: the variable is present-but-empty in this container, so it would
# survive and nvcc would build every architecture it knows (see docs/APPENDIX_PITFALLS.md).
os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH") or "8.9"

import torch  # noqa: E402
import torch.utils.cpp_extension as cpp_ext  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
for flag in ("-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
             "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"):
    try:
        cpp_ext.COMMON_NVCC_FLAGS.remove(flag)
    except ValueError:
        pass

CUTLASS = os.path.join(HERE, "..", "gemm_l40s", "csrc", "cutlass-3.5.0")
TID, BM, N, K = 1, 128, 256, 128       # tile 1 is 128x128 kTileK=128; N=256 admits it
GUARD = 1 << 20                        # 4 MB either side of the output


def main():
    ext = cpp_ext.load(name="moe_canary", sources=[os.path.join(HERE, "moe_probe.cu")],
                       extra_cuda_cflags=["-O2", "-std=c++17", "-DGATHER_DISABLE=0"],
                       extra_include_paths=[os.path.join(CUTLASS, "include"),
                                            os.path.join(CUTLASS, "tools", "util", "include")],
                       build_directory=os.path.join(HERE, "build_canary"), verbose=False)
    from gemm_l40s import ops

    torch.manual_seed(0)
    a = torch.randn((BM, K), device="cuda", dtype=torch.bfloat16)
    a8, sa = ops.quant_fp8_activation(a)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    b8, sb = ops.quant_fp8_weight(w)
    # Reference taken before the grouped launch, so a corrupting launch cannot affect it.
    ref = ops.matmul_fp8_blockwise(a8, b8, sa, sb).cpu().float()

    pre = torch.full((GUARD,), 7.0, device="cuda", dtype=torch.float32)
    out = torch.empty((BM, N), device="cuda", dtype=torch.bfloat16)
    post = torch.full((GUARD,), 7.0, device="cuda", dtype=torch.float32)
    b8g = b8.unsqueeze(0).contiguous()
    sbg = sb.unsqueeze(0).contiguous()
    sids = torch.arange(BM, device="cuda", dtype=torch.int32)
    eids = torch.zeros(1, device="cuda", dtype=torch.int32)
    before = {"a8": a8.view(torch.uint8).cpu().clone(), "sa": sa.cpu().clone(),
              "b8": b8g.view(torch.uint8).cpu().clone(), "sb": sbg.cpu().clone(),
              "sids": sids.cpu().clone(), "eids": eids.cpu().clone()}
    torch.cuda.synchronize()

    ext.moe_gemm(out, a8, b8g, sa, sbg, sids, eids, TID, -1)
    torch.cuda.synchronize()

    got = out.cpu().float()
    after = {"a8": a8.view(torch.uint8).cpu(), "sa": sa.cpu(), "b8": b8g.view(torch.uint8).cpu(),
             "sb": sbg.cpu(), "sids": sids.cpu(), "eids": eids.cpu()}
    print(f"grouped vs shipped: {int((got != ref).sum())}/{ref.numel()} differ  "
          f"(std {got.std():.4f} vs {ref.std():.4f})")
    bad_pre, bad_post = int((pre.cpu() != 7.0).sum()), int((post.cpu() != 7.0).sum())
    print(f"guard before output: {bad_pre} of {GUARD} words clobbered")
    print(f"guard after  output: {bad_post} of {GUARD} words clobbered")
    for name in before:
        n_bad = int((before[name] != after[name]).sum())
        print(f"input {name:<5} clobbered words: {n_bad}")
    if bad_post:
        first = int((post.cpu() != 7.0).nonzero()[0])
        print(f"first clobbered word after the output: +{first} ({first * 4} bytes past)")
    # Only now, after every check, run the dense kernel: if it is wrong the damage is real.
    chk = torch.empty((BM, N), device="cuda", dtype=torch.bfloat16)
    ext.bw_forced(chk, a8, b8, sa, sb, TID)
    torch.cuda.synchronize()
    print(f"dense AFTER grouped: {int((chk.cpu().float() != ref).sum())}/{ref.numel()} differ")


main()
