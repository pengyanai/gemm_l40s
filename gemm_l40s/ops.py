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

# sm_89: the FP8 path uses SM89_16x8x32 tensor-core atoms, which cute only enables for
# __CUDA_ARCH__ >= 890. The fp16 path runs on 8.x generally; on L40S 8.0 vs 8.9 codegen
# measured identical (docs/BENCHMARK.md), so nothing is lost by targeting the real device.
# setdefault is wrong here: it only checks whether the key exists, not whether it holds a
# value, and the variable is present-but-empty in some containers -- which leaves it empty and
# makes nvcc build every architecture it knows (measured 1116s vs 218s for one module).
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
    """e4m3 GEMM  (a:(M,K) @ b:(N,K)^T) * scale_a[M] * scale_b[N] -> bf16 (M,N).

    fp32 accumulate. scale_* may be a python float (per-tensor), a 1-element tensor, or a
    float32 tensor of length M / N (per-row / per-column).
    Contract: M is arbitrary (predicated), K%64, and N a multiple of 64 -- 192 and 128 are the
    fast tiles. The tile is picked per call by the cost model in gemm_fp8_tn.cu.
    Pass `out` (contiguous bf16 (M,N)) to write into a buffer you own -- required for CUDA graph
    capture, and it drops the allocation from a call whose GPU time is only a few microseconds.
    """
    dev = a.device
    sa = _as_scale(scale_a, dev)
    sb = _as_scale(scale_b, dev)
    return gemm_l40s.forward_fp8(a, b, sa, sb, out)


# Allocating a fresh ones(1) per call costs two extra kernel launches, which is ~18us --
# more than a third of the GEMM itself at M=1024 (measured: 67.6us vs 49.6us for the same
# kernel). Default and float scales are tiny and immutable, so cache them per device.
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
    """e4m3 GEMM with DeepSeek-V3 / W8A8 blockwise scales -> bf16 (M,N).

    a: (M,K) e4m3, scale_a: (M, K/128) fp32     -- per-token, per-128-K-group
    b: (N,K) e4m3, scale_b: (N/128, K/128) fp32 -- 128x128 weight blocks
    Contract: M is arbitrary (predicated), K%128 (128-wide scale groups), and N a multiple
    of 64. scale_a must still have one row per real m.
    Scales are applied in fp32 during accumulator promotion.
    Pass `out` (contiguous bf16 (M,N)) to write into a buffer you own -- see matmul_fp8.
    """
    return gemm_l40s.forward_fp8_blockwise(a, b, scale_a.contiguous(), scale_b.contiguous(), out)


_E4M3_MAX = 448.0


def quant_fp8_activation(x):
    """Quantise (M,K) activations to e4m3 with (M, K/128) per-group scales.

    Each 1x128 group is scaled so its absmax lands on e4m3's +-448 ceiling; the GEMM undoes the
    scale in fp32. Returns (x_fp8, scale) ready for matmul_fp8_blockwise.

    bf16 input goes through a single-pass CUDA kernel. The torch fallback below is kept for
    other dtypes, but it is four times off roofline -- x.float() and the divide each materialise
    a full fp32 copy -- so do not use it on a hot path.
    """
    m, k = x.shape
    assert k % 128 == 0, f"K={k} must be a multiple of 128"
    if x.dtype is torch.bfloat16 and x.is_cuda and x.is_contiguous():
        q, scale = gemm_l40s.quant_act_bf16(x)
        return q, scale
    g = x.float().reshape(m, k // 128, 128)
    amax = g.abs().amax(dim=-1).clamp_min(1e-12)
    # Divide by a tensor, not by the python float: tensor/scalar goes through a reciprocal
    # multiply and is not correctly rounded. On 3.125/448 it lands one ulp high, which is enough
    # to move a value into the next e4m3 bucket and make the two paths disagree.
    scale = amax / torch.full_like(amax, _E4M3_MAX)   # dequant scale
    q = (g / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(m, k)
    return q, scale.contiguous()


def silu_mul_quant(gate_up):
    """SwiGLU and blockwise quantisation in one pass: (M, 2I) bf16 -> (M, I) e4m3, (M, I/128) f32.

    gate is columns [0, I) and up is [I, 2I), matching a fused w13 projection. This is the middle
    of the MoE chain -- gate_up GEMM, SwiGLU, quantise, down GEMM -- and doing the two middle
    steps together removes a full round trip of the (M, I) intermediate.
    """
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
    """Tile the fp8 dispatcher would pick for (M, N): (id, kTileM, kTileN, kTileK, kStage).

    Dispatch is a deterministic function of (M, N) and the occupancy of each candidate, so it
    can be asserted directly; timing-based inference is swamped by run-to-run clock drift.
    """
    return tuple(gemm_l40s.fp8_tile_choice(int(m), int(n), bool(blockwise)))


def moe_blockwise_gemm(a, b, scale_a, scale_b, sorted_token_ids, expert_ids, block_m, out=None):
    """Grouped e4m3 GEMM over experts with blockwise scales -> bf16 (P, N).

    Contract matches vLLM's fused_moe, so moe_align_block_size upstream can be reused as is:
      a  (T, K) e4m3            scale_a (T, K/128) f32
      b  (E, N, K) e4m3         scale_b (E, ceil(N/128), K/128) f32
      sorted_token_ids (P,) int32  row of a for each slot; negative marks padding
      expert_ids (P/block_m,) int32
    Padded slots come out exactly zero. block_m must be one of moe_block_sizes(); it is the
    alignment the caller padded to, and it fixes the tile height -- only the tile width is
    still the cost model's choice.
    """
    return gemm_l40s.forward_fp8_moe(a, b, scale_a.contiguous(), scale_b.contiguous(),
                                     sorted_token_ids, expert_ids, int(block_m), out)


def matmul_fp8_act(a, b, scale_a, scale_b, out=None, out_scale=None):
    """e4m3 GEMM writing the next layer's fp8 activation + per-128-group scales -> (q, scale).

    a: (M, K) e4m3, scale_a: (M, K/128) f32     -- per-token, per-128-K-group
    b: (N, K) e4m3, scale_b: (N/128, K/128) f32 -- 128x128 weight blocks
    Returns (q, scale): q (M, N) e4m3, scale (M, N/128) f32 -- exactly the input contract of
    matmul_fp8_blockwise / matmul_fp8_act, so a fused chain can consume it directly.
    The per-128-N-group scale is computed in the GEMM epilogue from the fp32 accumulator
    (B2): no bf16 round trip, no separate quantisation kernel.
    Pass out / out_scale (contiguous buffers of the right shape) to write into caller-owned
    memory -- required for CUDA graph capture (no allocation per replay).
    Contract: M arbitrary (predicated), K%128, N%128 (128-wide tiles carry a complete group).
    """
    return tuple(gemm_l40s.forward_fp8_act(a, b, scale_a.contiguous(), scale_b.contiguous(),
                                           out, out_scale))


def moe_blockwise_gemm_act(a, b, scale_a, scale_b, sorted_token_ids, expert_ids, block_m,
                           out=None, out_scale=None):
    """Grouped e4m3 GEMM writing fp8 activations -> (q, scale).

    Same contract as moe_blockwise_gemm, but the output is (P, N) e4m3 + (P, N/128) f32
    scales instead of bf16 -- the sorted-order chain (gate_up -> SwiGLU+quant -> down) can
    consume it as the down GEMM's activation directly, removing one bf16 round trip.
    block_m must be one of moe_block_sizes() with a 128-wide tile.
    Pass out / out_scale (contiguous buffers of the right shape) for CUDA graph capture.
    """
    return tuple(gemm_l40s.forward_fp8_moe_act(a, b, scale_a.contiguous(), scale_b.contiguous(),
                                               sorted_token_ids, expert_ids, out, out_scale))


def matmul_fp8_swiglu_act(a, b, scale_a, scale_b, out=None, out_scale=None):
    """e4m3 GEMM with fused SwiGLU, writing fp8 activation + per-128-group scales -> (q, scale).

    b is the fused gate_up projection (2F, K) -- gate rows [0,F), up rows [F,2F). The epilogue
    computes silu(gate)*up in fp32 from the dual accumulators, then quantises per 128-group:
    no bf16 round trip, no precision loss to a pre-nonlinearity fp8 cast.
    Returns q (M, F) e4m3 + scale (M, F/128) -- the MoE chain's activation for the down GEMM.
    Contract: K%128, F%128 (128-wide groups). Pass out/out_scale for CUDA graph capture.
    """
    return tuple(gemm_l40s.forward_fp8_swiglu_act(a, b, scale_a.contiguous(),
                                                 scale_b.contiguous(), out, out_scale))


def moe_block_sizes():
    """(block_m, tile_n) pairs the grouped path can serve."""
    flat = gemm_l40s.fp8_moe_block_sizes()
    return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
