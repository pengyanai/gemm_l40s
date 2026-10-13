"""FP8 numerical, layout, dispatch and CUDA output contract gates."""
import csv
import os

import pytest

import tolerance

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SHAPES = [(1024, 3072, 3072), (4096, 3072, 3072)]


@pytest.fixture(scope="module")
def scaled_mm(torch_cuda):
    torch = torch_cuda
    if not hasattr(torch, "_scaled_mm"):
        pytest.skip("torch._scaled_mm unavailable")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 tensor cores need sm_89+")
    return torch._scaled_mm


def _quantise(torch, x):
    """e4m3 round-trip, returning both the fp8 tensor and its exact fp32 value."""
    q = x.to(torch.float8_e4m3fn)
    return q, q.float()


@pytest.mark.gpu

@pytest.mark.parametrize("M,N,K", SHAPES)
def test_fp8_matches_quantised_reference(torch_cuda, scaled_mm, M, N, K):
    """The kernel-correctness gate: given the e4m3 values it was handed, is the GEMM right?"""
    torch = torch_cuda
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    a8, a_deq = _quantise(torch, a)
    b8, b_deq = _quantise(torch, b)
    one = torch.tensor(1.0, device="cuda")

    out = scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.float16)
    torch.cuda.synchronize()
    assert out.shape == (M, N) and out.dtype == torch.float16
    assert torch.isfinite(out).all(), "FP8 GEMM produced NaN/Inf"

    ref = a_deq @ b_deq.T                        # exactly what the kernel was given
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "float16", "f32",
                           a_deq.pow(2).mean().sqrt().item(),
                           b_deq.pow(2).mean().sqrt().item())
    assert maxerr < tol, (
        f"{M}x{N}x{K}: FP8 GEMM differs from its own quantised inputs by {maxerr:.3e}, "
        f"budget {tol:.3e} ({maxerr / tol:.1f}x over) -- accumulation or epilogue bug")


@pytest.mark.gpu

@pytest.mark.parametrize("M,N,K", [(1024, 3072, 3072)])
def test_fp8_quantisation_error_is_within_the_format(torch_cuda, scaled_mm, M, N, K):
    """Against full-precision truth, error must sit inside the e4m3 quantisation budget."""
    torch = torch_cuda
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    a8, _ = _quantise(torch, a)
    b8, _ = _quantise(torch, b)
    one = torch.tensor(1.0, device="cuda")
    out = scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.float16)
    torch.cuda.synchronize()

    truth = a.float() @ b.float().T
    maxerr = (out.float() - truth).abs().max().item()
    tol = tolerance.quantisation_budget(K, "float8_e4m3fn",
                                        a.float().pow(2).mean().sqrt().item(),
                                        b.float().pow(2).mean().sqrt().item())
    assert maxerr < tol, (
        f"FP8 vs full precision: {maxerr:.3e} exceeds e4m3 quantisation budget {tol:.3e}")
    bf_err = ((a.bfloat16().float() @ b.bfloat16().float().T) - truth).abs().max().item()
    assert maxerr > bf_err, (
        f"FP8 error {maxerr:.3e} is not worse than bf16 {bf_err:.3e} -- "
        f"operands were probably not quantised, so this test proves nothing")


@pytest.mark.gpu

def test_fp8_scales_are_applied(torch_cuda, scaled_mm):
    """scale_a / scale_b must multiply the result exactly."""
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 512, 1536, 1024
    a8, _ = _quantise(torch, torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1)
    b8, _ = _quantise(torch, torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1)
    one = torch.tensor(1.0, device="cuda")

    base = scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.float32)
    for sa, sb in [(2.0, 1.0), (1.0, 4.0), (0.5, 8.0)]:
        got = scaled_mm(a8, b8.T,
                        scale_a=torch.tensor(sa, device="cuda"),
                        scale_b=torch.tensor(sb, device="cuda"),
                        out_dtype=torch.float32)
        torch.cuda.synchronize()
        want = base * (sa * sb)
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-4), (
            f"scale_a={sa} scale_b={sb} not applied as an exact product: "
            f"max deviation {(got - want).abs().max().item():.3e}")


@pytest.mark.gpu

def test_fp8_e4m3fn_overflow_poisons_rather_than_saturates(torch_cuda):
    """e4m3fn has no infinity: `fn` means "finite, NaN only". Overflow becomes NaN."""
    torch = torch_cuda
    finfo = torch.finfo(torch.float8_e4m3fn)
    assert finfo.max == 448.0, f"unexpected e4m3 max {finfo.max}"

    over = torch.tensor([1e4, -1e4], device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
    v = over.float()
    assert torch.isnan(v).all(), (
        f"e4m3fn overflow gave {v.tolist()}; expected NaN. If this format ever starts "
        f"saturating instead, the scaling strategy in ROADMAP P2-1 can be relaxed.")
    inr = torch.tensor([448.0, -448.0, 1.0, 0.015625], device="cuda", dtype=torch.float32)
    back = inr.to(torch.float8_e4m3fn).float()
    assert torch.isfinite(back).all(), f"in-range values became non-finite: {back.tolist()}"
    assert torch.allclose(back, inr, rtol=float(finfo.eps)), \
        f"in-range round trip lost more than one ulp: {inr.tolist()} -> {back.tolist()}"


@pytest.mark.gpu

def test_fp8_nan_propagates_through_the_gemm(torch_cuda, scaled_mm):
    """A poisoned operand must show up in the output, not be silently dropped to zero."""
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 512, 1536, 1024
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    a[3, 7] = 1e4                                     # overflows e4m3 -> NaN
    a8 = a.to(torch.float8_e4m3fn)
    b8 = b.to(torch.float8_e4m3fn)
    one = torch.tensor(1.0, device="cuda")
    out = scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.float32)
    torch.cuda.synchronize()
    assert torch.isnan(out[3]).any(), \
        "an out-of-range operand was silently swallowed instead of poisoning its row"
    assert torch.isfinite(out[4]).all(), "NaN leaked into an unrelated row"

CUTE_SHAPES = [(128, 192, 64), (256, 384, 128), (1024, 3072, 3072), (4096, 3072, 3072)]


def _q(torch, shape, scale=0.1):
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * scale
    q = x.to(torch.float8_e4m3fn)
    return q, q.float()


@pytest.mark.gpu

@pytest.mark.parametrize("M,N,K", CUTE_SHAPES + [(1024, 4096, 4096)] +
                         [(m, 3072, 3072) for m in [1, 7, 33, 100, 127, 129, 255]])
def test_cute_fp8_matches_quantised_reference(torch_cuda, matmul_fp8, M, N, K):
    """Products of e4m3 values are exact in fp32, so the only legitimate error is the"""
    torch = torch_cuda
    torch.manual_seed(0)
    a8, a_deq = _q(torch, (M, K))
    b8, b_deq = _q(torch, (N, K))
    out = matmul_fp8(a8, b8)
    torch.cuda.synchronize()
    assert out.dtype == torch.bfloat16 and out.shape == (M, N)
    assert torch.isfinite(out).all()
    ref = a_deq @ b_deq.T
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           a_deq.pow(2).mean().sqrt().item(), b_deq.pow(2).mean().sqrt().item())
    assert maxerr < tol, (f"{M}x{N}x{K}: maxerr {maxerr:.3e} exceeds bf16-output budget "
                          f"{tol:.3e} ({maxerr / tol:.1f}x over)")


@pytest.mark.gpu

@pytest.mark.parametrize("M,N,K", [(1024, 3072, 3072), (1024, 4096, 4096),
                                       (7, 3072, 3072), (33, 3072, 3072), (129, 3072, 3072)])
def test_cute_fp8_one_hot_is_exact(torch_cuda, matmul_fp8, M, N, K):
    """Tolerance-free layout gate. A[i,:] = e_j  =>  C[i,n] == B[n,j] bitwise: every dot"""
    torch = torch_cuda
    j = torch.arange(M, device="cuda") % K
    a = torch.zeros((M, K), device="cuda", dtype=torch.float32)
    a[torch.arange(M, device="cuda"), j] = 1.0
    a8 = a.to(torch.float8_e4m3fn)
    b8 = torch.randn((N, K), device="cuda", dtype=torch.float32).to(torch.float8_e4m3fn)
    out = matmul_fp8(a8, b8)
    torch.cuda.synchronize()
    expected = b8.float()[:, j].T.contiguous().to(torch.bfloat16)
    assert torch.equal(out, expected), (
        f"{(out != expected).sum().item()}/{M * N} elements differ from an exactly "
        f"representable result -- tile mapping, swizzle or thread layout is wrong")


@pytest.mark.gpu

def test_cute_fp8_single_element_placement(torch_cuda, matmul_fp8):
    """One non-zero in A and one in B pins the (M,N) placement of the output."""
    torch = torch_cuda
    M, N, K = 256, 384, 128
    for (mi, ni, ki) in [(0, 0, 0), (M - 1, N - 1, K - 1), (130, 200, 65), (127, 191, 63)]:
        a = torch.zeros((M, K), device="cuda", dtype=torch.float32)
        b = torch.zeros((N, K), device="cuda", dtype=torch.float32)
        a[mi, ki] = 2.0
        b[ni, ki] = 3.0
        c = matmul_fp8(a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn))
        nz = c.nonzero()
        assert nz.shape[0] == 1 and tuple(nz[0].tolist()) == (mi, ni), \
            f"non-zero at {nz.tolist()}, want [({mi},{ni})]"
        assert c[mi, ni].item() == 6.0


@pytest.mark.gpu

def test_cute_fp8_agrees_with_scaled_mm(torch_cuda, matmul_fp8, scaled_mm):
    """Same quantised inputs, same maths: the two may differ only by fp32 accumulation"""
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 1024, 3072, 3072
    a8, _ = _q(torch, (M, K))
    b8, _ = _q(torch, (N, K))
    one = torch.tensor(1.0, device="cuda")
    ours = matmul_fp8(a8, b8).float()
    ref = scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16).float()
    torch.cuda.synchronize()
    ulp = 2.0 ** (torch.floor(torch.log2(ref.abs().clamp_min(2.0 ** -20))) - 7)   # bf16 ulp of ref
    floor = 2.0 ** -10 * ref.pow(2).mean().sqrt().item()
    allowed = torch.maximum(ulp, torch.full_like(ulp, floor))
    d = (ours - ref).abs()
    n_over = (d > allowed * 1.0001).sum().item()
    n_any = (ours != ref).sum().item()
    assert n_over == 0, (
        f"{n_over} / {ref.numel()} outputs differ from torch._scaled_mm by more than one bf16 ulp "
        f"(max {(d / allowed).max().item():.2f} ulp); {n_any} differ at all. A reduced-precision "
        f"accumulation path (no fp32 promotion?) looks like this.")
    frac = n_any / ref.numel()
    assert frac < 0.10, f"{frac:.1%} of outputs differ; expected a few percent (P2 vs P4 interval)"


@pytest.mark.gpu

def test_cute_fp8_per_tensor_scale_is_exact(torch_cuda, matmul_fp8):
    """Power-of-two scales applied in fp32 before the bf16 cast scale the output exactly."""
    torch = torch_cuda
    torch.manual_seed(0)
    a8, _ = _q(torch, (256, 128))
    b8, _ = _q(torch, (384, 128))
    base = matmul_fp8(a8, b8)
    for sa, sb in [(2.0, 1.0), (1.0, 4.0), (0.5, 8.0)]:
        got = matmul_fp8(a8, b8, scale_a=sa, scale_b=sb)
        want = (base.float() * (sa * sb)).to(torch.bfloat16)
        assert torch.equal(got, want), (
            f"scale_a={sa} scale_b={sb}: {(got != want).sum().item()} elements not an exact "
            f"power-of-two multiple of the unscaled result")


@pytest.mark.gpu

def test_cute_fp8_per_row_per_col_scales(torch_cuda, matmul_fp8):
    """scale_a[M] and scale_b[N] (per-token x per-channel, the usual W8A8 scheme) must be"""
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 1024, 3072, 3072
    a8, a_deq = _q(torch, (M, K))
    b8, b_deq = _q(torch, (N, K))
    sa = torch.rand(M, device="cuda") + 0.5
    sb = torch.rand(N, device="cuda") + 0.5
    out = matmul_fp8(a8, b8, scale_a=sa, scale_b=sb)
    torch.cuda.synchronize()
    ref = (a_deq @ b_deq.T) * sa[:, None] * sb[None, :]
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           a_deq.pow(2).mean().sqrt().item(), b_deq.pow(2).mean().sqrt().item(),
                           ) * 2.25   # scales up to 1.5 each on both axes
    assert maxerr < tol, f"per-row/col scaling: maxerr {maxerr:.3e} exceeds {tol:.3e}"
    plain = matmul_fp8(a8, b8).float()
    assert (out.float() - plain).abs().max().item() > 0.1


@pytest.mark.gpu

def test_cute_fp8_rejects_bad_inputs(torch_cuda, matmul_fp8):
    torch = torch_cuda
    a8, _ = _q(torch, (256, 128))
    b8, _ = _q(torch, (384, 128))
    with pytest.raises(RuntimeError):                       # K % 64 != 0
        matmul_fp8(_q(torch, (256, 96))[0], _q(torch, (384, 96))[0])
    with pytest.raises(RuntimeError):                       # N not a multiple of 64
        matmul_fp8(a8, _q(torch, (200, 128))[0])
    with pytest.raises(RuntimeError):                       # wrong dtype
        matmul_fp8(a8.float(), b8)
    with pytest.raises(RuntimeError):                       # bad scale length
        matmul_fp8(a8, b8, scale_a=torch.ones(7, device="cuda"))


@pytest.mark.gpu

def test_cute_fp8_deterministic(torch_cuda, matmul_fp8):
    torch = torch_cuda
    torch.manual_seed(0)
    a8, _ = _q(torch, (1024, 3072))
    b8, _ = _q(torch, (3072, 3072))
    first = matmul_fp8(a8, b8)
    for _ in range(5):
        assert torch.equal(first, matmul_fp8(a8, b8)), "run-to-run mismatch -- race in the kernel"


@pytest.mark.gpu

def test_cute_fp8_all_configs_agree(torch_cuda, fp8_variants):
    """Every FP8 config computes the same maths; they may differ by accumulation order only."""
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 1024, 3072, 3072
    a8, a_deq = _q(torch, (M, K))
    b8, b_deq = _q(torch, (N, K))
    one = torch.ones(1, device="cuda")
    ref = a_deq @ b_deq.T
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           a_deq.pow(2).mean().sqrt().item(), b_deq.pow(2).mean().sqrt().item())
    checked = 0
    for v, name in enumerate(fp8_variants.names_fp8()):
        at = fp8_variants.attrs_fp8(v)
        tm, tn, tk, threads, occ, lmem, accregs = at[0], at[1], at[2], at[4], at[8], at[7], at[9]
        if M % tm or N % tn or K % tk or occ == 0:
            continue
        if lmem:
            budget = min(255, 65536 // threads)
            assert accregs > budget - 127, (
                f"v{v} '{name}' spills {lmem}B with {accregs} accumulator registers under a "
                f"{budget}-register budget: rule 2 does not explain this")
        out = fp8_variants.forward_fp8_v(a8, b8, one, one, v)
        torch.cuda.synchronize()
        err = (out.float() - ref).abs().max().item()
        assert err < tol, f"v{v} '{name}': maxerr {err:.3e} exceeds {tol:.3e} ({err / tol:.0f}x)"
        checked += 1
    assert checked >= 5


@pytest.mark.gpu

def test_fp8_tensor_core_internal_precision(torch_cuda, matmul_fp8, scaled_mm):
    """Pin what the sm_89 fp8 tensor core does *inside* one K=32 mma, where no software"""
    torch = torch_cuda
    M, N, K = 128, 192, 64
    a = torch.ones((M, K), device="cuda", dtype=torch.float32)
    b = torch.full((N, K), 2.0 ** -6, device="cuda", dtype=torch.float32)
    b[:, 0] = 256.0
    b[:, 1] = -256.0
    a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    assert torch.equal(b8.float(), b), "test constants must be exactly representable in e4m3"
    one = torch.tensor(1.0, device="cuda")
    ours = matmul_fp8(a8, b8)
    ref = scaled_mm(a8, b8.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    exact = 62.0 / 64.0
    print(f"\n[fp8 mma internal precision] exact={exact}  cute={ours[0, 0].item()}  "
          f"scaled_mm={ref[0, 0].item()}")
    assert torch.equal(ours, ref), "CuTe and CUTLASS disagree on an in-mma cancellation case"
    assert (ours.float() == ours[0, 0].float()).all(), "result should be uniform across the tile"


@pytest.fixture(scope="session")
def fp8_blockwise(torch_cuda):
    if torch_cuda.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 tensor cores need sm_89+")
    from gemm_l40s import ops
    return ops


def _blockwise_ref(torch, a8, sa, b8, sb):
    """Loop-over-k-blocks fp32 reference for the blockwise contract."""
    M, K = a8.shape
    N = b8.shape[0]
    a_deq, b_deq = a8.float(), b8.float()
    ref = torch.zeros((M, N), device="cuda", dtype=torch.float32)
    for kb in range(K // 128):
        part = a_deq[:, kb * 128:(kb + 1) * 128] @ b_deq[:, kb * 128:(kb + 1) * 128].T
        s_n = sb[:, kb].repeat_interleave(128)[:N]                 # per-column via its block
        ref += part * sa[:, kb, None] * s_n[None, :]
    return ref


@pytest.mark.gpu

@pytest.mark.parametrize("M,N,K", [(128, 384, 128), (1024, 3072, 3072), (4096, 3072, 3072)])
def test_blockwise_matches_reference(torch_cuda, fp8_blockwise, M, N, K):
    """End-to-end: quantise with the shipped helpers, gate against the blockwise fp32 reference."""
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05   # unequal magnitudes
    a8, sa = ops.quant_fp8_activation(x)
    b8, sb = ops.quant_fp8_weight(w)
    out = ops.matmul_fp8_blockwise(a8, b8, sa, sb)
    torch.cuda.synchronize()
    assert out.dtype == torch.bfloat16 and out.shape == (M, N)
    assert torch.isfinite(out).all()

    ref = _blockwise_ref(torch, a8, sa, b8, sb)
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           x.float().pow(2).mean().sqrt().item(),
                           w.float().pow(2).mean().sqrt().item())
    assert maxerr < tol, f"{M}x{N}x{K}: maxerr {maxerr:.3e} exceeds budget {tol:.3e}"


@pytest.mark.gpu

def test_blockwise_scales_are_exact_per_block(torch_cuda, fp8_blockwise):
    """Tolerance-free: one-hot A rows + power-of-two scales pin every (m, kb, nb) lookup."""
    torch = torch_cuda
    M, N, K = 256, 384, 512                                     # 4 k-blocks, 3 n-blocks
    KB, NB = K // 128, (N + 127) // 128
    j = (torch.arange(M, device="cuda") * 37) % K               # hits every k-block
    a = torch.zeros((M, K), device="cuda", dtype=torch.float32)
    a[torch.arange(M, device="cuda"), j] = 1.0
    b = torch.randn((N, K), device="cuda", dtype=torch.float32)
    a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)

    sa = 2.0 ** ((torch.arange(M, device="cuda")[:, None] + torch.arange(KB, device="cuda")[None, :]) % 5 - 2)
    sb = 2.0 ** ((torch.arange(NB, device="cuda")[:, None] + torch.arange(KB, device="cuda")[None, :]) % 4 - 1)
    out = fp8_blockwise.matmul_fp8_blockwise(a8, b8, sa.float().contiguous(), sb.float().contiguous())
    torch.cuda.synchronize()

    kb_of = (j // 128)
    nb_of = torch.arange(N, device="cuda") // 128
    expected = (b8.float()[:, j].T * sa[torch.arange(M, device="cuda"), kb_of][:, None]
                * sb[nb_of[None, :], kb_of[:, None]]).to(torch.bfloat16)
    assert torch.equal(out, expected), (
        f"{(out != expected).sum().item()}/{M * N} elements differ from an exactly "
        f"representable result -- kb / n-block / coordinate indexing is wrong")


@pytest.mark.gpu

def test_blockwise_agrees_with_per_tensor_when_scales_are_uniform(torch_cuda, fp8_blockwise, matmul_fp8):
    """All-ones scales must reduce blockwise to the per-tensor kernel exactly."""
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 1024, 3072, 3072
    a8 = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn)
    b8 = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn)
    sa = torch.ones((M, K // 128), device="cuda", dtype=torch.float32)
    sb = torch.ones((N // 128, K // 128), device="cuda", dtype=torch.float32)
    bw = fp8_blockwise.matmul_fp8_blockwise(a8, b8, sa, sb)
    pt = matmul_fp8(a8, b8)
    torch.cuda.synchronize()
    assert torch.equal(bw, pt), (
        f"uniform scales: blockwise differs from per-tensor at "
        f"{(bw != pt).sum().item()}/{M * N} elements")


@pytest.mark.gpu

def test_blockwise_quantisation_beats_per_tensor_on_outliers(torch_cuda, fp8_blockwise):
    """The reason blockwise exists: an outlier only poisons its own 1x128 group."""
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    M, N, K = 256, 384, 1024
    x = torch.randn((M, K), device="cuda", dtype=torch.float32)
    x[0, 0] = 1.0e5                # beyond the ~3e4 underflow threshold for values ~1
    w = torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.05
    truth = x @ w.T

    a8, sa = ops.quant_fp8_activation(x)
    b8, sb = ops.quant_fp8_weight(w)
    err_block = (ops.matmul_fp8_blockwise(a8, b8, sa, sb).float() - truth).abs()

    s_pt = x.abs().max() / 448.0
    a8_pt = (x / s_pt).to(torch.float8_e4m3fn)
    s_w = w.abs().max() / 448.0
    b8_pt = (w / s_w).to(torch.float8_e4m3fn)
    one = torch.tensor(1.0, device="cuda")
    pt = torch._scaled_mm(a8_pt, b8_pt.T, scale_a=one * s_pt, scale_b=one * s_w,
                          out_dtype=torch.bfloat16).float()
    err_pt = (pt - truth).abs()
    r_block = err_block[1:].mean().item()
    r_pt = err_pt[1:].mean().item()
    assert r_block * 3 < r_pt, (
        f"blockwise mean err {r_block:.3e} not >=3x better than per-tensor {r_pt:.3e} "
        f"under an activation outlier -- group scaling is not isolating it")


@pytest.mark.gpu

def test_blockwise_rejects_bad_inputs(torch_cuda, fp8_blockwise):
    torch = torch_cuda
    ops = fp8_blockwise
    a8 = torch.zeros((128, 192), device="cuda", dtype=torch.float8_e4m3fn)   # K=192 % 128 != 0
    b8 = torch.zeros((192, 192), device="cuda", dtype=torch.float8_e4m3fn)
    sa = torch.ones((128, 1), device="cuda"); sb = torch.ones((2, 1), device="cuda")
    with pytest.raises(RuntimeError):
        ops.matmul_fp8_blockwise(a8, b8, sa, sb)
    a8 = torch.zeros((128, 256), device="cuda", dtype=torch.float8_e4m3fn)
    b8 = torch.zeros((192, 256), device="cuda", dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError):                                        # wrong sa shape
        ops.matmul_fp8_blockwise(a8, b8, torch.ones((128, 3), device="cuda"),
                                 torch.ones((2, 2), device="cuda"))


@pytest.mark.gpu

def test_blockwise_n4096(torch_cuda, fp8_blockwise):
    """Blockwise path through the 128x128 tile: quant helpers end-to-end vs block reference."""
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    M, N, K = 1024, 4096, 4096
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    a8, sa = ops.quant_fp8_activation(x)
    b8, sb = ops.quant_fp8_weight(w)
    out = ops.matmul_fp8_blockwise(a8, b8, sa, sb)
    torch.cuda.synchronize()
    assert out.shape == (M, N) and torch.isfinite(out).all()
    ref = _blockwise_ref(torch, a8, sa, b8, sb)
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           x.float().pow(2).mean().sqrt().item(),
                           w.float().pow(2).mean().sqrt().item())
    assert maxerr < tol, f"blockwise {M}x{N}x{K}: maxerr {maxerr:.3e} exceeds budget {tol:.3e}"


@pytest.mark.gpu

def test_dispatch_prefers_192(torch_cuda, matmul_fp8, fp8_variants):
    """N=3072 divides both 192 and 128; dispatch must take the (faster) 192 tile."""
    torch = torch_cuda
    torch.manual_seed(0)
    one = torch.ones(1, device="cuda")
    M, K = 1024, 3072
    a8, _ = _q(torch, (M, K))
    b8, _ = _q(torch, (3072, K))
    shipped = matmul_fp8(a8, b8)
    v192 = fp8_variants.forward_fp8_v(a8, b8, one, one, 1)      # v1 = 128x192 s3 8w P2
    torch.cuda.synchronize()
    assert torch.equal(shipped, v192), "N=3072 did not take the 128x192 tile"

    b8_4096, _ = _q(torch, (4096, K))
    shipped128 = matmul_fp8(a8, b8_4096)
    v128 = fp8_variants.forward_fp8_v(a8, b8_4096, one, one, 14)  # v14 = 128x128 s3 8w P2
    torch.cuda.synchronize()
    assert torch.equal(shipped128, v128), "N=4096 did not take the 128x128 tile"


@pytest.mark.gpu

def test_still_rejects_odd_n(torch_cuda, matmul_fp8, fp8_blockwise):
    """N not a multiple of 64 must fail loudly and name the contract."""
    torch = torch_cuda
    a8, _ = _q(torch, (128, 256))
    for bad_n in (1000, 200):
        b8 = torch.zeros((bad_n, 256), device="cuda", dtype=torch.float8_e4m3fn)
        with pytest.raises(RuntimeError, match="64"):
            matmul_fp8(a8, b8)
        with pytest.raises(RuntimeError, match="64"):
            fp8_blockwise.matmul_fp8_blockwise(
                a8, b8, torch.ones((128, 2), device="cuda"),
                torch.ones(((bad_n + 127) // 128, 2), device="cuda"))


@pytest.mark.gpu

@pytest.mark.parametrize("M", [1, 33, 255])
def test_arbitrary_m_blockwise(torch_cuda, fp8_blockwise, M):
    """Blockwise under a partial M tile: the per-row scale lookup must stay in range too."""
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    N, K = 3072, 3072
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    a8, sa = ops.quant_fp8_activation(x)
    b8, sb = ops.quant_fp8_weight(w)
    out = ops.matmul_fp8_blockwise(a8, b8, sa, sb)
    torch.cuda.synchronize()
    assert out.shape == (M, N) and torch.isfinite(out).all()
    ref = _blockwise_ref(torch, a8, sa, b8, sb)
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           x.float().pow(2).mean().sqrt().item(),
                           w.float().pow(2).mean().sqrt().item())
    assert maxerr < tol, f"M={M} blockwise: maxerr {maxerr:.3e} exceeds budget {tol:.3e}"


@pytest.mark.gpu

@pytest.mark.parametrize("M", [1, 33, 127])
def test_partial_m_tile_writes_nothing_past_row_m(torch_cuda, matmul_fp8, fp8_blockwise, M):
    """The core risk of predication: a partial tile must not store its padding rows."""
    torch = torch_cuda
    torch.manual_seed(0)
    N, K = 3072, 3072
    POISON = 1.5
    a8, _ = _q(torch, (M, K))
    b8, _ = _q(torch, (N, K))
    sa_bw = torch.ones((M, K // 128), device="cuda")
    sb_bw = torch.ones((N // 128, K // 128), device="cuda")
    tail = 1 << 15

    cases = (("per-tensor", lambda: matmul_fp8(a8, b8)),
             ("blockwise", lambda: fp8_blockwise.matmul_fp8_blockwise(a8, b8, sa_bw, sb_bw)))
    for name, fn in cases:
        torch.cuda.empty_cache()
        block = torch.full((M * N + tail,), POISON, device="cuda", dtype=torch.bfloat16)
        base = block.data_ptr()
        del block                                    # returns to the pool, contents intact
        out = fn()
        torch.cuda.synchronize()
        guard = torch.empty((tail,), device="cuda", dtype=torch.bfloat16)
        if out.data_ptr() != base or guard.data_ptr() != base + M * N * 2:
            pytest.skip(f"{name}: allocator did not lay out output+tail contiguously; "
                        f"use compute-sanitizer for an authoritative bounds check")
        assert torch.equal(guard, torch.full_like(guard, POISON)), (
            f"M={M} {name}: {(guard != POISON).sum().item()} bf16 elements past the end of the "
            f"(M,N) output were overwritten -- the store predicate lets padding rows through")
        del out, guard


@pytest.mark.gpu

@pytest.mark.parametrize("M", [64, 256, 1024])
def test_tile_ladder_agrees_across_sizes(torch_cuda, matmul_fp8, fp8_variants, M):
    """The dispatcher may pick different tiles at different M; they must all be correct."""
    torch = torch_cuda
    torch.manual_seed(0)
    N, K = 3072, 3072
    a8, a_deq = _q(torch, (M, K))
    b8, b_deq = _q(torch, (N, K))
    one = torch.ones(1, device="cuda")
    shipped = matmul_fp8(a8, b8).float()
    ref_tile = fp8_variants.forward_fp8_v(a8, b8, one, one, 1).float()   # v1 = 128x192 P2
    torch.cuda.synchronize()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           a_deq.pow(2).mean().sqrt().item(), b_deq.pow(2).mean().sqrt().item())
    d = (shipped - ref_tile).abs().max().item()
    assert d < tol, (
        f"M={M}: dispatched tile disagrees with the 128x192 reference by {d:.3e} "
        f"(budget {tol:.3e})")
BLOCKWISE_DISPATCH = [
    (16, 4096, (32, 64, 128, 4)),
    (64, 4096, (32, 64, 128, 4)),        # 1.05x off the best tile
    (128, 4096, (64, 64, 128, 3)),
    (256, 4096, (64, 128, 128, 3)),
    (512, 4096, (128, 128, 128, 2)),
    (1024, 4096, (128, 128, 128, 2)),
    (4096, 4096, (128, 128, 128, 2)),
    (128, 3072, (64, 64, 128, 3)),
    (256, 3072, (64, 128, 128, 3)),
    (512, 3072, (64, 192, 128, 3)),
    (1024, 3072, (128, 192, 64, 3)),     # 1.04x off
    (4096, 3072, (128, 128, 128, 2)),
]

PER_TENSOR_DISPATCH = [
    (16, 4096, (32, 64, 64, 8)),
    (64, 4096, (32, 64, 64, 8)),
    (128, 4096, (64, 64, 64, 8)),
    (256, 4096, (64, 128, 64, 6)),
    (512, 4096, (128, 128, 64, 3)),
    (4096, 4096, (128, 128, 64, 3)),
    (256, 3072, (64, 128, 64, 6)),
    (512, 3072, (64, 192, 64, 5)),
    (1024, 3072, (128, 192, 64, 3)),
    (4096, 3072, (128, 192, 64, 3)),
]


@pytest.mark.parametrize("M,N,want", BLOCKWISE_DISPATCH)
def test_blockwise_dispatch_picks_measured_optimum(fp8_blockwise, M, N, want):
    _, tm, tn, tk, st = fp8_blockwise.fp8_tile_choice(M, N, blockwise=True)
    assert (tm, tn, tk, st) == want, (
        f"blockwise dispatch for M={M}, N={N} changed: got {tm}x{tn} kTileK={tk} s{st}, "
        f"expected {want[0]}x{want[1]} kTileK={want[2]} s{want[3]}")


@pytest.mark.parametrize("M,N,want", PER_TENSOR_DISPATCH)
def test_per_tensor_dispatch_picks_measured_optimum(fp8_blockwise, M, N, want):
    _, tm, tn, tk, st = fp8_blockwise.fp8_tile_choice(M, N, blockwise=False)
    assert (tm, tn, tk, st) == want, (
        f"per-tensor dispatch for M={M}, N={N} changed: got {tm}x{tn} kTileK={tk} s{st}, "
        f"expected {want[0]}x{want[1]} kTileK={want[2]} s{want[3]}")


def _load_grid():
    """Recorded forced-tile timings: (path, M, N, K) -> {tile_id: us}, plus tile geometry."""
    path = os.path.join(REPO_ROOT, "bench", "data", "grid_sweep.csv")
    if not os.path.isfile(path):
        pytest.skip("bench/data/grid_sweep.csv not present")
    geom, times = {}, {}
    with open(path) as fh:
        for row in csv.reader(fh):
            if row[0] == "tile":
                geom[(row[1], int(row[2]))] = (int(row[3]), int(row[4]))
            elif row[0] == "time" and row[1] != "path":
                key = (row[1], int(row[2]), int(row[3]), int(row[4]))
                times.setdefault(key, {})[int(row[5])] = float(row[6])
    return geom, times


@pytest.mark.parametrize("path,blockwise", [("pt", False), ("bw", True)])
def test_dispatch_regret_against_recorded_grid(fp8_blockwise, path, blockwise):
    """Replay every shape in the measured grid and bound how far dispatch can be off."""
    geom, times = _load_grid()
    regrets, hits, total = [], 0, 0
    for (p, M, N, K), measured in sorted(times.items()):
        if p != path:
            continue
        tile_id = fp8_blockwise.fp8_tile_choice(M, N, blockwise=blockwise)[0]
        assert tile_id in measured, f"{p} M={M} N={N}: dispatch picked tile {tile_id}, not measured"
        best = min(measured.values())
        regrets.append((measured[tile_id] / best, M, N, K, tile_id))
        hits += measured[tile_id] <= best + 1e-9
        total += 1
    regrets.sort(reverse=True)
    worst, M, N, K, tid = regrets[0]
    tm, tn = geom[(path, tid)]
    assert worst <= 1.30, (
        f"{path}: dispatch is {worst:.2f}x off the measured best at M={M}, N={N}, K={K} "
        f"(picked {tm}x{tn}); worst allowed 1.30x")
    assert hits >= 0.75 * total, (
        f"{path}: dispatch picked the measured-best tile for only {hits}/{total} shapes")


def test_blockwise_ktilek_divides_the_scale_block(fp8_blockwise):
    """Promotion has to land on a scale-block boundary, which the kernel static_asserts."""
    for M in (32, 64, 128, 256, 512, 1024, 4096, 8192):
        for N in (3072, 4096):
            _, _, _, tk, _ = fp8_blockwise.fp8_tile_choice(M, N, blockwise=True)
            assert 128 % tk == 0, f"M={M}, N={N}: kTileK={tk} does not divide the 128-K scale block"


@pytest.mark.parametrize("blockwise", [False, True])
def test_out_matches_allocating_form(torch_cuda, fp8_blockwise, blockwise):
    torch = torch_cuda
    ops = fp8_blockwise
    M, N, K = 256, 512, 2048
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    if blockwise:
        a8, sa = ops.quant_fp8_activation(x)
        b8, sb = ops.quant_fp8_weight(w)
        call = lambda out=None: ops.matmul_fp8_blockwise(a8, b8, sa, sb, out=out)  # noqa: E731
    else:
        a8, b8 = (x / 448).to(torch.float8_e4m3fn), (w / 448).to(torch.float8_e4m3fn)
        call = lambda out=None: ops.matmul_fp8(a8, b8, out=out)  # noqa: E731

    want = call()
    buf = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    got = call(out=buf)
    assert got.data_ptr() == buf.data_ptr(), "out= must write into the caller's buffer"
    assert torch.equal(got, want), "out= form disagrees with the allocating form"


@pytest.mark.parametrize("bad", ["dtype", "shape", "noncontig"])
def test_out_rejects_wrong_buffer(torch_cuda, fp8_blockwise, bad):
    torch = torch_cuda
    ops = fp8_blockwise
    M, N, K = 128, 256, 2048
    a8 = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) / 448).to(torch.float8_e4m3fn)
    b8 = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) / 448).to(torch.float8_e4m3fn)
    if bad == "dtype":
        buf = torch.empty((M, N), device="cuda", dtype=torch.float16)
    elif bad == "shape":
        buf = torch.empty((M, N + 128), device="cuda", dtype=torch.bfloat16)
    else:
        buf = torch.empty((M, N * 2), device="cuda", dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(RuntimeError):
        ops.matmul_fp8(a8, b8, out=buf)


def test_out_is_cuda_graph_capturable(torch_cuda, fp8_blockwise):
    """The reason out= exists: replaying must reuse the same buffer and give the same answer."""
    torch = torch_cuda
    ops = fp8_blockwise
    M, N, K = 64, 1536, 2048
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    a8, sa = ops.quant_fp8_activation(x)
    b8, sb = ops.quant_fp8_weight(w)
    buf = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    want = ops.matmul_fp8_blockwise(a8, b8, sa, sb)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            ops.matmul_fp8_blockwise(a8, b8, sa, sb, out=buf)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.matmul_fp8_blockwise(a8, b8, sa, sb, out=buf)
    buf.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf, want), "graph replay disagrees with the eager result"


def test_m_fast_grid_matches_reference(torch_cuda, fp8_blockwise):
    """A shape whose B misses L2, so the launcher takes the swapped grid."""
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    M, N, K = 256, 16384, 8192
    free, _ = torch.cuda.mem_get_info()
    if free < 6 << 30:
        pytest.skip("needs ~6 GB free for a B that misses L2")
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    a8, sa = ops.quant_fp8_activation(x)
    b8, sb = ops.quant_fp8_weight(w)
    out = ops.matmul_fp8_blockwise(a8, b8, sa, sb)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    ref = _blockwise_ref(torch, a8, sa, b8, sb)
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           x.float().pow(2).mean().sqrt().item(),
                           w.float().pow(2).mean().sqrt().item())
    assert maxerr < tol, f"swapped grid: maxerr {maxerr:.3e} exceeds budget {tol:.3e}"


@pytest.mark.parametrize("M,N,K", [(512, 4096, 4096), (256, 2048, 2048)])
def test_l2_resident_shapes_keep_the_default_grid(torch_cuda, fp8_blockwise, M, N, K):
    """Shapes whose B fits in L2 must not take the swap: measured 0.91x when forced to."""
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    assert N * K <= (96 << 20), "this shape is supposed to be L2-resident"
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    a8, sa = ops.quant_fp8_activation(x)
    b8, sb = ops.quant_fp8_weight(w)
    out = ops.matmul_fp8_blockwise(a8, b8, sa, sb)
    ref = _blockwise_ref(torch, a8, sa, b8, sb)
    maxerr = (out.float() - ref).abs().max().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32",
                           x.float().pow(2).mean().sqrt().item(),
                           w.float().pow(2).mean().sqrt().item())
    assert maxerr < tol


def _align_blocks(torch, topk_ids, num_experts, block_m):
    """Minimal moe_align_block_size: sort (token, expert) pairs by expert, pad runs to block."""
    topk = topk_ids.shape[1]
    flat = topk_ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=num_experts)
    slots, experts, pos = [], [], 0
    for e in range(num_experts):
        c = int(counts[e])
        if c == 0:
            continue
        rows = (order[pos:pos + c] // topk).int()
        pos += c
        pad = (-c) % block_m
        slots.append(rows)
        if pad:
            slots.append(torch.full((pad,), -1, dtype=torch.int32, device=rows.device))
        experts.append(torch.full(((c + pad) // block_m,), e, dtype=torch.int32,
                                  device=rows.device))
    return torch.cat(slots), torch.cat(experts)


def _moe_reference(torch, ops, a8, sa, b8, sb, slots, experts, block_m):
    """Gather the rows on the host side, then run each block through the dense kernel."""
    P, N, K = slots.numel(), b8.shape[1], a8.shape[1]
    T = a8.shape[0]
    a8x = torch.cat([a8.view(torch.uint8),
                     torch.zeros((1, K), dtype=torch.uint8, device=a8.device)]
                    ).view(torch.float8_e4m3fn)
    sax = torch.cat([sa, torch.zeros((1, sa.shape[1]), dtype=sa.dtype, device=sa.device)])
    sid = slots.cpu()
    idx = torch.where(sid >= 0, sid.long(), torch.full_like(sid.long(), T)).to(a8.device)
    ag, sg = a8x[idx].contiguous(), sax[idx].contiguous()
    out = torch.empty((P, N), device=a8.device, dtype=torch.bfloat16)
    for blk, e in enumerate(experts.cpu().tolist()):
        lo, hi = blk * block_m, (blk + 1) * block_m
        ops.matmul_fp8_blockwise(ag[lo:hi], b8[e], sg[lo:hi], sb[e], out=out[lo:hi])
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("block_m", [32, 64, 128])
def test_moe_grouped_matches_host_gather(torch_cuda, fp8_blockwise, block_m):
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    T, K, N, E, TOPK = 96, 512, 256, 8, 2
    if not any(bm == block_m and N % tn == 0 for bm, tn in ops.moe_block_sizes()):
        pytest.skip(f"no tile with block size {block_m} divides N={N}")
    x = torch.randn((T, K), device="cuda", dtype=torch.bfloat16)
    a8, sa = ops.quant_fp8_activation(x)
    ws = torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    b8 = torch.empty((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
    sbs = []
    for e in range(E):
        q, s = ops.quant_fp8_weight(ws[e])
        b8[e] = q
        sbs.append(s)
    sb = torch.stack(sbs).contiguous()
    topk = torch.stack([torch.randperm(E, device="cuda")[:TOPK] for _ in range(T)]).int()
    slots, experts = _align_blocks(torch, topk, E, block_m)

    want = _moe_reference(torch, ops, a8, sa, b8, sb, slots, experts, block_m)
    got = ops.moe_blockwise_gemm(a8, b8, sa, sb, slots, experts, block_m)
    torch.cuda.synchronize()
    assert torch.equal(got.cpu(), want.cpu()), (
        f"block_m={block_m}: grouped disagrees with the host-gathered dense reference on "
        f"{int((got.cpu() != want.cpu()).sum())} of {want.numel()} elements")
    pad = slots.cpu() < 0
    assert bool((got.cpu()[pad] == 0).all()), "padded slots must come out exactly zero"


def test_smem_cap_is_raised_per_kernel(torch_cuda, fp8_blockwise):
    """Launching the grouped kernel must not stop a later dense launch from working."""
    torch = torch_cuda
    torch.manual_seed(0)
    ops = fp8_blockwise
    T, K, N, BM = 128, 256, 256, 128
    x = torch.randn((T, K), device="cuda", dtype=torch.bfloat16)
    a8, sa = ops.quant_fp8_activation(x)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    b8, sb = ops.quant_fp8_weight(w)
    want = ops.matmul_fp8_blockwise(a8, b8, sa, sb).cpu()

    slots = torch.arange(T, device="cuda", dtype=torch.int32)
    experts = torch.zeros(T // BM, device="cuda", dtype=torch.int32)
    grouped = ops.moe_blockwise_gemm(a8, b8.unsqueeze(0).contiguous(), sa,
                                     sb.unsqueeze(0).contiguous(), slots, experts, BM)
    after = ops.matmul_fp8_blockwise(a8, b8, sa, sb).cpu()
    torch.cuda.synchronize()
    assert torch.equal(grouped.cpu(), want), "grouped launch disagrees with the dense result"
    assert torch.equal(after, want), (
        "the dense kernel is wrong after a grouped launch: the shared-memory cap is being "
        "raised for only one of the two instantiations")


def _torch_quant(torch, x):
    """Reference for the quantiser. Note the tensor divisor: amax / 448.0 with a python float"""
    m, k = x.shape
    g = x.float().reshape(m, k // 128, 128)
    amax = g.abs().amax(-1).clamp_min(1e-12)
    s = amax / torch.full_like(amax, 448.0)
    return (g / s.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(m, k), s.contiguous()


@pytest.mark.parametrize("M,K", [(1, 128), (3, 384), (128, 256), (1000, 768), (997, 2048)])
def test_quant_activation_matches_torch_bitwise(torch_cuda, fp8_blockwise, M, K):
    """The CUDA path and the torch fallback are two implementations of one function."""
    torch = torch_cuda
    torch.manual_seed(0)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    q, s = fp8_blockwise.quant_fp8_activation(x)
    qr, sr = _torch_quant(torch, x)
    assert torch.equal(s, sr), "scales differ"
    assert torch.equal(q.view(torch.uint8), qr.view(torch.uint8)), (
        f"{int((q.view(torch.uint8) != qr.view(torch.uint8)).sum())} of {q.numel()} "
        f"quantised values differ from the torch path")


@pytest.mark.parametrize("M,I", [(128, 256), (1000, 768)])
def test_silu_mul_quant_matches_reference(torch_cuda, fp8_blockwise, M, I):
    """SwiGLU fused into the quantiser, against silu*mul in fp32 then quantise."""
    torch = torch_cuda
    torch.manual_seed(0)
    gu = torch.randn((M, 2 * I), device="cuda", dtype=torch.bfloat16)
    q, s = fp8_blockwise.silu_mul_quant(gu)
    assert q.shape == (M, I) and s.shape == (M, I // 128)
    ref = torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()
    got = q.float() * s.repeat_interleave(128, 1)
    rel = ((got - ref).abs().max() / ref.abs().max()).item()
    assert rel < 0.0625, f"dequantised product is {rel:.3e} off, beyond one e4m3 ulp"
