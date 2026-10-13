import os

import torch
from torch.utils.cpp_extension import load

__all__ = ["matmul", "matmul_fp8", "matmul_fp8_blockwise", "quant_fp8_activation",
           "quant_fp8_weight", "matmul_fp8_act", "moe_blockwise_gemm_act",
           "matmul_fp8_swiglu_act"]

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

os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH") or "8.9"

gemm_l40s = load(
    name="gemm_l40s",
    sources=[
        os.path.join(_CSRC, "main.cpp"),
        os.path.join(_CSRC, "gemm_bias_tn.cu"),
        os.path.join(_CSRC, "gemm_tn.cu"),
        os.path.join(_CSRC, "gemm_fp8_tn.cu"),
        os.path.join(_CSRC, "act_quant.cu"),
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


def matmul_fp8(a, b, scale_a=None, scale_b=None, out=None):
    """e4m3 A(M,K) @ B(N,K)^T -> bf16 (M,N), with fp32 accumulation.

    Scales may be scalars or float32 tensors with 1 or M/N elements.
    Requires M>0, K%64==0, N%64==0 and contiguous CUDA inputs.
    out is an optional contiguous bf16 (M,N) buffer on A's device."""
    dev = a.device
    sa = _as_scale(scale_a, dev)
    sb = _as_scale(scale_b, dev)
    return gemm_l40s.forward_fp8(a, b, sa, sb, out)


_scale_cache = {}


def _as_scale(s, device):
    if s is None:
        s = 1.0
    if not torch.is_tensor(s):
        key = (device, float(s))
        t = _scale_cache.get(key)
        if t is None:
            t = torch.tensor([float(s)], dtype=torch.float32, device=device)
            _scale_cache[key] = t
        return t
    return s.to(device=device, dtype=torch.float32).contiguous().reshape(-1)


def matmul_fp8_blockwise(a, b, scale_a, scale_b, out=None):
    """Blockwise e4m3 GEMM -> bf16 (M,N), with fp32 scale promotion.

    A(M,K), scale_a(M,K/128); B(N,K), scale_b(ceil(N/128),K/128).
    Requires M>0, K%128==0, N%64==0 and contiguous CUDA tensors.
    out is an optional bf16 (M,N) buffer on A's device."""
    return gemm_l40s.forward_fp8_blockwise(a, b, scale_a.contiguous(), scale_b.contiguous(), out)


_E4M3_MAX = 448.0


def quant_fp8_activation(x):
    """Quantise (M,K) to e4m3 with float32 scales (M,K/128); K%128==0.

    Contiguous CUDA bf16 inputs use the single-pass CUDA kernel.
    Other input dtypes use the Torch implementation below."""
    m, k = x.shape
    assert k % 128 == 0, f"K={k} must be a multiple of 128"
    if x.dtype is torch.bfloat16 and x.is_cuda and x.is_contiguous():
        q, scale = gemm_l40s.quant_act_bf16(x)
        return q, scale
    g = x.float().reshape(m, k // 128, 128)
    amax = g.abs().amax(dim=-1).clamp_min(1e-12)
    # Tensor division preserves the quotient rounding used by the CUDA quantizer.
    scale = amax / torch.full_like(amax, _E4M3_MAX)   # dequant scale
    q = (g / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(m, k)
    return q, scale.contiguous()


def silu_mul_quant(gate_up):
    """SwiGLU + quantisation: bf16 (M,2I) -> e4m3 (M,I), f32 (M,I/128).

    Gate occupies [0,I), up [I,2I). Requires contiguous CUDA input and I%128==0."""
    return tuple(gemm_l40s.silu_mul_quant_bf16(gate_up))


def quant_fp8_weight(w):
    """Quantise (N,K) weights to e4m3 with (N/128, K/128) 128x128 block scales."""
    n, k = w.shape
    assert n % 128 == 0 and k % 128 == 0, f"(N,K)=({n},{k}) must be multiples of 128"
    blk = w.float().reshape(n // 128, 128, k // 128, 128)
    amax = blk.abs().amax(dim=(1, 3)).clamp_min(1e-12)   # (N/128, K/128)
    scale = amax / _E4M3_MAX
    q = (blk / scale[:, None, :, None]).to(torch.float8_e4m3fn).reshape(n, k)
    return q, scale.contiguous()


def fp8_tile_choice(m, n, blockwise=False):
    """Return (id, tile_m, tile_n, tile_k, stages) selected for (M,N)."""
    return tuple(gemm_l40s.fp8_tile_choice(int(m), int(n), bool(blockwise)))


def moe_blockwise_gemm(a, b, scale_a, scale_b, sorted_token_ids, expert_ids, block_m, out=None):
    """Grouped blockwise e4m3 GEMM -> bf16 (P,N) in sorted-slot order.

    A(T,K), scale_a(T,K/128); B(E,N,K), scale_b(E,ceil(N/128),K/128).
    sorted_token_ids(P,) and expert_ids(P/block_m,) are CUDA int32 vectors.
    Negative token IDs mark padding and produce zero rows. block_m fixes tile height;
    P%block_m==0 and (block_m,tile_n) must be supported by moe_block_sizes().
    Routing requires nonnegative token IDs < T and 0 <= expert IDs < E.
    """
    return gemm_l40s.forward_fp8_moe(a, b, scale_a.contiguous(), scale_b.contiguous(),
                                     sorted_token_ids, expert_ids, int(block_m), out)


def matmul_fp8_act(a, b, scale_a, scale_b, out=None, out_scale=None):
    """Blockwise e4m3 GEMM -> e4m3 q(M,N), f32 scale(M,N/128).

    A(M,K), scale_a(M,K/128); B(N,K), scale_b(N/128,K/128).
    Requires M>0, K%128==0, N%128==0 and contiguous CUDA tensors.
    Values use BF16 shared-memory staging; amax comes from FP32 accumulators.
    out/out_scale optionally provide caller-owned buffers on A's device."""
    return tuple(gemm_l40s.forward_fp8_act(a, b, scale_a.contiguous(), scale_b.contiguous(),
                                           out, out_scale))


def moe_blockwise_gemm_act(a, b, scale_a, scale_b, sorted_token_ids, expert_ids, block_m,
                           out=None, out_scale=None):
    """Grouped B2 -> e4m3 q(P,N), f32 scale(P,N/128) in sorted-slot order.

    Input and routing contracts match moe_blockwise_gemm; N%128==0.
    block_m must have a supported 128-wide tile (64 or 128).
    Values use BF16 shared-memory staging; amax comes from FP32 accumulators.
    out/out_scale optionally provide caller-owned buffers on A's device.
    Routing requires nonnegative token IDs < T and 0 <= expert IDs < E.
    """
    return tuple(gemm_l40s.forward_fp8_moe_act(a, b, scale_a.contiguous(), scale_b.contiguous(),
                                               sorted_token_ids, expert_ids, int(block_m), out, out_scale))


def matmul_fp8_swiglu_act(a, b, scale_a, scale_b, out=None, out_scale=None):
    """Fused gate/up GEMM + SwiGLU -> e4m3 q(M,F), f32 scale(M,F/128).

    A(M,K), scale_a(M,K/128); B(2F,K), scale_b(2F/128,K/128).
    Gate rows are [0,F), up rows [F,2F). Requires M>0, K%128==0, F%128==0.
    SwiGLU runs in FP32 before BF16 shared-memory staging and FP8 quantisation.
    out/out_scale optionally provide caller-owned buffers on A's device."""
    return tuple(gemm_l40s.forward_fp8_swiglu_act(a, b, scale_a.contiguous(),
                                                 scale_b.contiguous(), out, out_scale))


def moe_block_sizes():
    """(block_m, tile_n) pairs the grouped path can serve."""
    flat = gemm_l40s.fp8_moe_block_sizes()
    return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
