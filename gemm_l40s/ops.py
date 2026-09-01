import os

import torch
from torch.utils.cpp_extension import load

__all__ = ["matmul", "matmul_fp8"]

REMOVE_NVCC_FLAGS = [
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
]
for flag in REMOVE_NVCC_FLAGS:
    try:
        torch.utils.cpp_extension.COMMON_NVCC_FLAGS.remove(flag)
    except ValueError:
        pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_HERE, "csrc")
_CUTLASS = os.path.join(_CSRC, "cutlass-3.5.0")  # directory name is historical; contents are v4.7.1
_BUILD = os.path.join(os.path.dirname(_HERE), "build")
os.makedirs(_BUILD, exist_ok=True)

# sm_89: the FP8 path uses SM89_16x8x32 tensor-core atoms, which cute only enables for
# __CUDA_ARCH__ >= 890. The fp16 path runs on 8.x generally; on L40S 8.0 vs 8.9 codegen
# measured identical (docs/BENCHMARK.md), so nothing is lost by targeting the real device.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

gemm_l40s = load(
    name="gemm_l40s",
    sources=[
        os.path.join(_CSRC, "main.cpp"),
        os.path.join(_CSRC, "gemm_bias_tn.cu"),
        os.path.join(_CSRC, "gemm_tn.cu"),
        os.path.join(_CSRC, "gemm_fp8_tn.cu"),
    ],
    extra_cuda_cflags=["-O2", "-std=c++17"],
    extra_include_paths=[
        os.path.join(_CUTLASS, "include"),
        os.path.join(_CUTLASS, "tools", "util", "include"),
    ],
    build_directory=_BUILD,
)


def matmul(a, b, bias=None):
    """fp16 GEMM  a:(M,K) @ b:(N,K)^T -> (M,N), fp16 accumulate. M%128, N%192, K%32 required."""
    if bias is None:
        return gemm_l40s.forward(a, b)
    return gemm_l40s.forward_bias(a, b, bias)


def matmul_fp8(a, b, scale_a=None, scale_b=None):
    """e4m3 GEMM  (a:(M,K) @ b:(N,K)^T) * scale_a[M] * scale_b[N] -> bf16 (M,N).

    fp32 accumulate. scale_* may be a python float (per-tensor), a 1-element tensor, or a
    float32 tensor of length M / N (per-row / per-column). M%128, N%192, K%64 required.
    """
    dev = a.device
    sa = _as_scale(scale_a, dev)
    sb = _as_scale(scale_b, dev)
    return gemm_l40s.forward_fp8(a, b, sa, sb)


def _as_scale(s, device):
    if s is None:
        return torch.ones(1, dtype=torch.float32, device=device)
    if not torch.is_tensor(s):
        return torch.tensor([float(s)], dtype=torch.float32, device=device)
    return s.to(device=device, dtype=torch.float32).contiguous().reshape(-1)
