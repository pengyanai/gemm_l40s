"""FP8 gates -- the only path on L40S that goes meaningfully faster than cuBLAS bf16.

Measured on this hardware (docs/BENCHMARK.md): FP8 reaches 365 TFLOPS against 200-245 for
cuBLAS bf16 and 242 for this repo's best fp16 config, i.e. 1.5-1.75x. That headroom is why
the CUTLASS submodule was moved to 4.7.1: 3.5.0 has no cute/arch/mma_sm89.hpp at all.

There is no CuTe FP8 kernel in this repo yet (docs/ROADMAP.md P2-1). These gates therefore
pin the *reference* behaviour -- torch._scaled_mm, which dispatches to CUTLASS's sm89 FP8
kernels -- so that when the CuTe path lands it has something to be correct against, and so
the numerical properties an FP8 GEMM must respect are written down and enforced now.

The central fact about FP8 accuracy: e4m3 has 3 explicit mantissa bits (half-ulp 2^-4 =
0.0625). Quantising the operands perturbs them ~6% each, which swamps anything the
accumulator does. So a correct FP8 GEMM must be gated in two separate ways:

  * against a *quantised* fp32 reference (dequantise the same e4m3 values and multiply in
    fp32) -- this is the kernel-correctness gate and is tight
  * against full-precision truth -- only meaningful against quantisation_budget()
"""
import pytest

import tolerance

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
    """The kernel-correctness gate: given the e4m3 values it was handed, is the GEMM right?

    Comparing against the dequantised operands removes quantisation from the equation, so
    what is left is only accumulation error (f32) plus the fp16 output cast -- a tight budget
    that a real kernel bug cannot hide inside.
    """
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
    """Against full-precision truth, error must sit inside the e4m3 quantisation budget.

    Pins the accuracy cost of choosing FP8 so a regression in scaling (or an accidental
    e5m2 dispatch, which has one fewer mantissa bit) shows up as a number, not a surprise.
    """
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
    # and it must genuinely be worse than bf16 -- if it is not, the operands were not
    # actually quantised and the test is vacuous
    bf_err = ((a.bfloat16().float() @ b.bfloat16().float().T) - truth).abs().max().item()
    assert maxerr > bf_err, (
        f"FP8 error {maxerr:.3e} is not worse than bf16 {bf_err:.3e} -- "
        f"operands were probably not quantised, so this test proves nothing")


@pytest.mark.gpu
def test_fp8_scales_are_applied(torch_cuda, scaled_mm):
    """scale_a / scale_b must multiply the result exactly.

    Per-tensor scaling is what makes FP8 usable at all: the operands get scaled into e4m3's
    narrow range and the scale is undone in the epilogue. Dropping or misapplying it gives
    results that are wrong by a constant factor -- plausible-looking, and invisible to a
    test that only checks relative shape.
    """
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
    """e4m3fn has no infinity: `fn` means "finite, NaN only". Overflow becomes NaN.

    This is the practical failure mode of an unscaled FP8 pipeline, and it is worse than it
    first looks -- a NaN propagates through the GEMM and destroys the whole output row rather
    than clipping one value. It is also, crucially, *not* silent: the alternative (wrapping
    to a plausible finite number) would be far more dangerous.

    This is exactly why blockwise scaling exists (docs/ROADMAP.md P2-1): the operands must be
    brought into e4m3's +-448 window before conversion, per 128x128 block.
    """
    torch = torch_cuda
    finfo = torch.finfo(torch.float8_e4m3fn)
    assert finfo.max == 448.0, f"unexpected e4m3 max {finfo.max}"

    over = torch.tensor([1e4, -1e4], device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
    v = over.float()
    assert torch.isnan(v).all(), (
        f"e4m3fn overflow gave {v.tolist()}; expected NaN. If this format ever starts "
        f"saturating instead, the scaling strategy in ROADMAP P2-1 can be relaxed.")

    # in-range values must survive the round trip within one e4m3 ulp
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


@pytest.mark.gpu
def test_cute_fp8_kernel_is_not_yet_present():
    """Documents the P2-1 gap, and fails once the CuTe FP8 path lands so it gets gated.

    When gemm_l40s grows an FP8 entry point, this test must be replaced by the same battery
    the bf16 configs get in tests/test_bf16.py -- correctness against a quantised reference,
    cross-config agreement, and the exact one-hot layout check.
    """
    import os
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "gemm_l40s", "csrc", "gemm_tn.cu")).read()
    if "SM89_16x8x32" in src:
        pytest.fail("a CuTe FP8 path now exists -- replace this placeholder with real gates "
                    "(see tests/test_bf16.py for the pattern)")
