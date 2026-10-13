"""FP8 epilogue numerical, padding and input-contract gates."""
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

E4M3_MAX = 448.0

SHAPES = [(128, 2048, 3072), (1024, 2048, 3072), (4096, 4096, 4096), (33, 2048, 3072)]


@pytest.mark.gpu

@pytest.mark.parametrize("M,N,K", SHAPES)
def test_act_matches_quantised_reference(torch_cuda, M, N, K):
    """matmul_fp8_act dequantised output == full-precision fp32 GEMM, within e4m3 quantisation."""
    torch = torch_cuda
    from gemm_l40s import ops
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w)
    ad, wd = a8.float(), w8.float()
    a_dq = ad * sa.repeat_interleave(128, dim=1)
    w_dq = wd * sw.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    rf = a_dq @ w_dq.T
    g = rf.reshape(M, N // 128, 128)
    ref_scale = g.abs().amax(dim=-1).clamp_min(1e-12) / E4M3_MAX

    q, scale = ops.matmul_fp8_act(a8, w8, sa, sw)
    b2val = q.float() * scale.repeat_interleave(128, dim=1)
    rel = (b2val - rf).abs() / rf.abs().clamp_min(1e-3)
    assert (rel < 0.10).float().mean() > 0.99, f"rel error mean {rel.mean().item():.3f}"

    s_err = (scale.float() - ref_scale.float()).abs().max().item()
    assert s_err < 1e-5, f"scale error {s_err:.3e}"


@pytest.mark.gpu

@pytest.mark.parametrize("M,N,K", SHAPES)
def test_act_contract_enforced(torch_cuda, M, N, K):
    """The N%128 contract is real: N not a multiple of 128 raises, not silent garbage."""
    torch = torch_cuda
    from gemm_l40s import ops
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

@pytest.mark.parametrize("BLK", [64, 128])
def test_grouped_act_matches_reference(torch_cuda, BLK):
    """moe_blockwise_gemm_act dequantised output == grouped bf16 GEMM, within e4m3 quantisation."""
    torch = torch_cuda
    from gemm_l40s import ops
    torch.manual_seed(0)
    E, T, N, K, TOPK = 4, 33, 128, 128, 2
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
    assert torch.count_nonzero(q.float()[~valid]) == 0
    with pytest.raises(RuntimeError, match="block_m"):
        ops.moe_blockwise_gemm_act(a8, w8_all, sa, sw_all, mslots, mexperts, 32)


@pytest.mark.gpu

def test_swiglu_rejects_half_tile_f(torch_cuda):
    """F%128 is the real contract, not 2F%128."""
    torch = torch_cuda
    from gemm_l40s import ops
    M, F, K = 64, 1472, 2048
    assert (2 * F) % 128 == 0 and F % 128 != 0
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8 = torch.randn((2 * F, K), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    sw = torch.ones(2 * F // 128, K // 128, device="cuda")
    with pytest.raises(RuntimeError, match="F=1472"):
        ops.matmul_fp8_swiglu_act(a8, w8, sa, sw)


@pytest.mark.gpu

def test_act_rejects_cpu_out_buffers(torch_cuda):
    """A caller-supplied out= on the host must be refused, not dereferenced device-side."""
    torch = torch_cuda
    from gemm_l40s import ops
    M, N, K = 128, 2048, 3072
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w)
    cpu_q = torch.empty((M, N), dtype=torch.float8_e4m3fn)
    cuda_s = torch.empty((M, N // 128), device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="CUDA"):
        ops.matmul_fp8_act(a8, w8, sa, sw, out=cpu_q, out_scale=cuda_s)
    cuda_q = torch.empty((M, N), device="cuda", dtype=torch.float8_e4m3fn)
    cpu_s = torch.empty((M, N // 128), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="CUDA"):
        ops.matmul_fp8_act(a8, w8, sa, sw, out=cuda_q, out_scale=cpu_s)

SWIGLU_SHAPES = [(128, 2048, 3072), (256, 1536, 2048), (33, 2048, 3072)]


@pytest.mark.gpu

@pytest.mark.parametrize("M,F,K", SWIGLU_SHAPES)
def test_swiglu_act_matches_reference(torch_cuda, M, F, K):
    """matmul_fp8_swiglu_act == full-precision silu(gate)*up then per-128-group quantise."""
    torch = torch_cuda
    from gemm_l40s import ops
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    w1 = torch.randn((2 * F, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, sa = ops.quant_fp8_activation(a)
    w8, sw = ops.quant_fp8_weight(w1)
    ad, wd = a8.float(), w8.float()
    a_dq = ad * sa.repeat_interleave(128, dim=1)
    w_dq = wd * sw.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    gate = a_dq @ w_dq[:F].T           # (M, F)
    up = a_dq @ w_dq[F:].T             # (M, F)
    act = (gate / (1 + torch.exp(-gate))) * up
    g = act.reshape(M, F // 128, 128)
    ref_scale = g.abs().amax(dim=-1).clamp_min(1e-12) / E4M3_MAX

    q, scale = ops.matmul_fp8_swiglu_act(a8, w8, sa, sw)
    assert q.shape == (M, F) and scale.shape == (M, F // 128)

    b2val = q.float() * scale.repeat_interleave(128, dim=1)
    rel = (b2val - act).abs() / act.abs().clamp_min(1e-3)
    assert (rel < 0.10).float().mean() > 0.99, f"swiglu rel error mean {rel.mean().item():.3f}"
    s_err = (scale.float() - ref_scale.float()).abs().max().item()
    assert s_err < 1e-5, f"swiglu scale error {s_err:.3e}"


@pytest.mark.gpu

@pytest.mark.parametrize("bad", ["rank", "empty", "cpu_scale", "dtype"])
def test_act_rejects_invalid_inputs(torch_cuda, bad):
    torch = torch_cuda
    from gemm_l40s import ops
    a = torch.ones((1, 128), device="cuda", dtype=torch.bfloat16)
    a8, sa = ops.quant_fp8_activation(a)
    b8, sb = ops.quant_fp8_weight(a.expand(128, -1).contiguous())
    if bad == "rank":
        a8 = a8.reshape(-1)
    elif bad == "empty":
        a8, sa = a8[:0], sa[:0]
    elif bad == "cpu_scale":
        sa = sa.cpu()
    else:
        a8 = a
    with pytest.raises(RuntimeError):
        ops.matmul_fp8_act(a8, b8, sa, sb)



@pytest.mark.gpu

@pytest.mark.parametrize("buffer", ["activation", "scale"])
def test_act_rejects_input_output_overlap(torch_cuda, buffer):
    torch = torch_cuda
    from gemm_l40s import ops
    a8 = torch.ones((128, 128), device="cuda", dtype=torch.float8_e4m3fn)
    b8 = a8.clone()
    sa = torch.ones((128, 1), device="cuda")
    sb = torch.ones((1, 1), device="cuda")
    kwargs = {"out": a8} if buffer == "activation" else {"out_scale": sa}
    with pytest.raises(RuntimeError, match="single memory location"):
        ops.matmul_fp8_act(a8, b8, sa, sb, **kwargs)
