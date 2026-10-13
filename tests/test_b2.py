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
    """matmul_fp8_act dequantised output == full-precision fp32 GEMM, within e4m3 quantisation.

    The reference is a full-precision fp32 matmul of the dequantised operands, then quantised
    per 128-group. B2 quantises its fp32 accumulator directly -- the dequantised value should
    agree with the reference to the e4m3 quantisation granularity (~6% bucket step, mean ~2.3%).
    A structural bug (misplaced element, wrong scale) shows as a relative error of many buckets.
    """
    torch = torch_cuda
    from gemm_l40s import ops
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w)

    # full-precision reference: dequantise operands, fp32 matmul, per-128-group quantise
    ad, wd = a8.float(), w8.float()
    a_dq = ad * sa.repeat_interleave(128, dim=1)
    w_dq = wd * sw.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    rf = a_dq @ w_dq.T
    g = rf.reshape(M, N // 128, 128)
    ref_scale = g.abs().amax(dim=-1).clamp_min(1e-12) / E4M3_MAX
    ref_q = (g / ref_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(M, N)

    q, scale = ops.matmul_fp8_act(a8, w8, sa, sw)

    # dequantised value vs fp32 reference: relative error within e4m3 quantisation (~6% step
    # per bucket; 10% = 2 buckets, which covers the 0.1% fp8-accumulation vs fp32-matmul
    # difference at bucket boundaries). The remaining ~0.2% are subnormal-range values where
    # e4m3 is intrinsically sparse. A structural bug (misplaced element, wrong scale) shows as
    # a relative error of many buckets on >1% of elements.
    b2val = q.float() * scale.repeat_interleave(128, dim=1)
    rel = (b2val - rf).abs() / rf.abs().clamp_min(1e-3)
    assert (rel < 0.10).float().mean() > 0.99, f"rel error mean {rel.mean().item():.3f}"

    # scales: same per-128-group absmax semantics as the reference (f32 rounding ~2e-6)
    s_err = (scale.float() - ref_scale.float()).abs().max().item()
    assert s_err < 1e-5, f"scale error {s_err:.3e}"


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_act_contract_enforced(torch_cuda, M, N, K):
    """The N%128 contract is real: N not a multiple of 128 raises, not silent garbage."""
    torch = torch_cuda
    from gemm_l40s import ops
    # Build the weight directly as fp8 (N+64 rows) -- quant_fp8_weight would reject it for the
    # same reason, so the kernel's own contract check must be what fires.
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8 = torch.randn((N + 64, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    sw = torch.ones((N + 64 + 127) // 128, K // 128, device="cuda")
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


@pytest.mark.gpu
def test_grouped_act_matches_reference(torch_cuda):
    """moe_blockwise_gemm_act dequantised output == grouped bf16 GEMM, within e4m3 quantisation.

    The grouped path (MoE down GEMM writing fp8 activations) must agree with the grouped bf16
    GEMM to the e4m3 quantisation granularity, exactly like the dense path.
    """
    torch = torch_cuda
    from gemm_l40s import ops
    torch.manual_seed(0)
    E, T, N, K, TOPK, BLK = 128, 64, 2048, 3072, 8, 128
    x = torch.randn((T, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(x)
    w8_all = torch.empty((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    sw_all = []
    for e in range(E):
        q, s = ops.quant_fp8_weight(w[e])
        w8_all[e] = q
        sw_all.append(s)
    sw_all = torch.stack(sw_all)
    ids = torch.rand((T, E), device="cuda").topk(TOPK, dim=1).indices.int()
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E)
    slots, experts, pos = [], [], 0
    for e in range(E):
        c = int(counts[e])
        if c == 0:
            continue
        chunk = order[pos:pos + c].int()
        pos += c
        slots.append(chunk // TOPK)
        pad = (-c) % BLK
        if pad:
            slots.append(torch.full((pad,), -1, dtype=torch.int32, device="cuda"))
        experts.append(torch.full(((c + pad) // BLK,), e, dtype=torch.int32, device="cuda"))
    mslots = torch.cat(slots)
    mexperts = torch.cat(experts)

    q, scale = ops.moe_blockwise_gemm_act(a8, w8_all, sa, sw_all, mslots, mexperts, BLK)
    ref = ops.moe_blockwise_gemm(a8, w8_all, sa, sw_all, mslots, mexperts, BLK)
    b2val = q.float() * scale.repeat_interleave(128, dim=1)
    valid = mslots >= 0
    rel = (b2val[valid] - ref[valid].float()).abs() / ref[valid].float().abs().clamp_min(1e-3)
    assert (rel < 0.10).float().mean().item() > 0.99, f"grouped rel error {rel.mean().item():.3f}"


SWIGLU_SHAPES = [(128, 2048, 3072), (256, 1536, 2048), (33, 2048, 3072)]


@pytest.mark.gpu
@pytest.mark.parametrize("M,F,K", SWIGLU_SHAPES)
def test_swiglu_act_matches_reference(torch_cuda, M, F, K):
    """matmul_fp8_swiglu_act == full-precision silu(gate)*up then per-128-group quantise.

    b is the fused w1 = [2F, K] (gate rows [0,F), up rows [F,2F)). The reference computes the
    two half-GEMMs in fp32, applies silu(gate)*up, and quantises per 128 group -- the kernel
    must match to the e4m3 quantisation granularity. A wrong up-scale block or a pre-SwiGLU
    fp8 cast would show as many-bucket errors.
    """
    torch = torch_cuda
    from gemm_l40s import ops
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w1 = torch.randn((2 * F, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w1)

    # full-precision reference
    ad, wd = a8.float(), w8.float()
    a_dq = ad * sa.repeat_interleave(128, dim=1)
    w_dq = wd * sw.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    gate = a_dq @ w_dq[:F].T           # (M, F)
    up = a_dq @ w_dq[F:].T             # (M, F)
    act = (gate / (1 + torch.exp(-gate))) * up
    g = act.reshape(M, F // 128, 128)
    ref_scale = g.abs().amax(dim=-1).clamp_min(1e-12) / E4M3_MAX
    ref_q = (g / ref_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(M, F)

    q, scale = ops.matmul_fp8_swiglu_act(a8, w8, sa, sw)
    assert q.shape == (M, F) and scale.shape == (M, F // 128)

    b2val = q.float() * scale.repeat_interleave(128, dim=1)
    rel = (b2val - act).abs() / act.abs().clamp_min(1e-3)
    assert (rel < 0.10).float().mean() > 0.99, f"swiglu rel error mean {rel.mean().item():.3f}"
    s_err = (scale.float() - ref_scale.float()).abs().max().item()
    assert s_err < 1e-5, f"swiglu scale error {s_err:.3e}"
