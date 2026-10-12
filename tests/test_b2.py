"""B2 gate: the GEMM epilogue emits fp8 activations + per-128-group scales directly.

The claim is structural: matmul_fp8_act / moe_blockwise_gemm_act write (M,N) e4m3 + (M,N/128)
scales straight from the fp32 accumulator, skipping the bf16 round trip and the separate
quantisation kernel. Correctness must show:

  * the output values equal "GEMM in bf16 then quantise per 128-group" (the reference), to
    within the fp8 rounding of the re-quantisation itself;
  * the scales equal the per-128-group absmax of the bf16 output / 448 (same semantics as
    quant_fp8_activation);
  * the shape contract (N%128, K%128) is enforced, not silently wrong.
"""
import os
import sys

import pytest

import tolerance

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

E4M3_MAX = 448.0

SHAPES = [(128, 2048, 3072), (1024, 2048, 3072), (4096, 4096, 4096), (33, 2048, 3072)]


def _ref_quant(torch, x_bf16):
    """Reference: per-128-column-group quantise of a bf16 activation -> (fp8, scale)."""
    m, n = x_bf16.shape
    assert n % 128 == 0
    g = x_bf16.float().reshape(m, n // 128, 128)
    amax = g.abs().amax(dim=-1).clamp_min(1e-12)
    scale = amax / E4M3_MAX
    q = (g / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(m, n)
    return q, scale




@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_act_matches_quantised_reference(torch_cuda, M, N, K):
    """matmul_fp8_act output == (bf16 GEMM then per-128-group quantise), tight budget."""
    torch = torch_cuda
    from gemm_l40s import ops
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w)

    # reference: bf16 GEMM (via the repo's own blockwise path, then quantise per 128-group)
    ref_bf16 = ops.matmul_fp8_blockwise(a8, w8, sa, sw)
    ref_q, ref_scale = _ref_quant(torch, ref_bf16)

    q, scale = ops.matmul_fp8_act(a8, w8, sa, sw)

    # fp8 output values: exact bit match to the reference re-quantisation is too strict --
    # the epilogue quantises the fp32 accumulator (slightly more accurate than bf16 then
    # quantise). Gate on value tolerance and scale agreement.
    err = (q.float() - ref_q.float()).abs()
    # allow one fp8 bucket (0.0625 half-ulp * 2) plus bf16 accumulation rounding.
    # per-128-group scale broadcast to columns: (M, N/128) -> (M, N)
    per_col_scale = ref_scale.float().clamp_min(1e-12).repeat_interleave(128, dim=1)
    budget = 0.125 * (1 + per_col_scale)
    assert (err <= budget).all(), f"fp8 value error {err.max().item():.3e} exceeds {budget.max().item():.3e}"

    # scales: same per-128-group absmax semantics as the reference
    s_err = (scale.float() - ref_scale.float()).abs().max().item()
    assert s_err < 1e-6, f"scale error {s_err:.3e}"


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_act_contract_enforced(torch_cuda, M, N, K):
    """The N%128 contract is real: N not a multiple of 128 raises, not silent garbage."""
    torch = torch_cuda
    from gemm_l40s import ops
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn((N + 64, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w)
    with pytest.raises(RuntimeError, match="128"):
        ops.matmul_fp8_act(a8, w8, sa, sw)


@pytest.mark.gpu
def test_act_scale_shape(torch_cuda):
    """The returned scale is (M, N/128) with the per-128-group layout."""
    torch = torch_cuda
    from gemm_l40s import ops
    M, N, K = 128, 2048, 3072
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w)
    q, scale = ops.matmul_fp8_act(a8, w8, sa, sw)
    assert q.shape == (M, N) and q.dtype == torch.float8_e4m3fn
    assert scale.shape == (M, N // 128) and scale.dtype == torch.float32
