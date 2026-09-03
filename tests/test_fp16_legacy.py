"""Accuracy gates against an fp32 reference, using the derived budget in tolerance.py.

Two independent gates per case:
  * max absolute error  -- catches a single blown-up element (a bad tile, a stray write)
  * relative Frobenius  -- catches a systematic bias that maxerr would let through, and is
                           far more stable across shapes than an extreme-value statistic

The shipped kernel accumulates in fp16 (SM80_16x8x16_F16F16F16F16_TN), so it is gated
against the fp16-accumulate budget, not against cuBLAS's fp32-accumulate error.
"""
import pytest
import tolerance

SHAPES = [
    (128, 192, 32),        # exactly one tile
    (256, 384, 64),
    (1024, 3072, 3072),    # the shape the README quotes
    (2048, 3072, 3072),
    (1024, 3072, 6144),    # K sweep: budget must scale with K
    (512, 1536, 1024),
]

# relative Frobenius error observed for a correct fp16-accumulate kernel is ~1e-3 and barely
# moves with shape; 1e-2 leaves an order of magnitude while still catching systematic drift.
FROB_LIMIT_F16ACC = 1e-2


def _ref_and_err(torch, a, b, c, bias=None):
    ref = a.float() @ b.float().T
    if bias is not None:
        ref = ref + bias.float()
    diff = (c.float() - ref).abs()
    frob = diff.norm().item() / max(ref.norm().item(), 1e-30)
    return ref, diff.max().item(), frob


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_matmul_accuracy(torch_cuda, matmul, M, N, K):
    torch = torch_cuda
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    c = matmul(a, b)

    assert c.shape == (M, N) and c.dtype == torch.float16
    assert torch.isfinite(c).all(), "output contains NaN or Inf"

    ref, maxerr, frob = _ref_and_err(torch, a, b, c)
    tol = tolerance.budget(M, N, K, "float16", "f16",
                           a.float().pow(2).mean().sqrt().item(),
                           b.float().pow(2).mean().sqrt().item())
    assert maxerr < tol, (
        f"{M}x{N}x{K}: maxerr {maxerr:.3e} exceeds derived fp16-accumulate budget {tol:.3e} "
        f"({maxerr / tol:.1f}x over)")
    assert frob < FROB_LIMIT_F16ACC, (
        f"{M}x{N}x{K}: relative Frobenius error {frob:.3e} exceeds {FROB_LIMIT_F16ACC:.0e} "
        f"-- systematic error, not rounding")


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", [(256, 384, 64), (1024, 3072, 3072)])
def test_matmul_bias_accuracy(torch_cuda, matmul, M, N, K):
    """The bias path had no test at all before this file existed."""
    torch = torch_cuda
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    bias = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.1
    c = matmul(a, b, bias=bias)

    assert torch.isfinite(c).all(), "biased output contains NaN or Inf"
    ref, maxerr, frob = _ref_and_err(torch, a, b, c, bias=bias)
    tol = tolerance.budget(M, N, K, "float16", "f16",
                           a.float().pow(2).mean().sqrt().item(),
                           b.float().pow(2).mean().sqrt().item())
    assert maxerr < tol, f"{M}x{N}x{K} bias: maxerr {maxerr:.3e} exceeds budget {tol:.3e}"
    assert frob < FROB_LIMIT_F16ACC, f"{M}x{N}x{K} bias: rel Frobenius {frob:.3e} too large"


@pytest.mark.gpu
def test_bias_actually_applied(torch_cuda, matmul):
    """bias=None and bias=b must differ by exactly the broadcast bias.

    Catches a bias path that silently drops the term -- which an accuracy-only test with a
    small bias would not notice.
    """
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 256, 384, 64
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    bias = torch.full((N,), 4.0, device="cuda", dtype=torch.float16)   # large and exact

    plain = matmul(a, b).float()
    biased = matmul(a, b, bias=bias).float()
    delta = biased - plain
    assert delta.abs().sub(4.0).max().item() < 1e-2, (
        f"bias term not applied as a clean broadcast: delta ranges "
        f"[{delta.min().item():.3f}, {delta.max().item():.3f}], expected ~4.0")


@pytest.mark.gpu
def test_scale_invariance(torch_cuda, matmul):
    """Scaling A by a power of two must scale the output by exactly that factor.

    Multiplying by 4 only changes the exponent, so with fp16 accumulation every partial sum
    scales exactly and the result must match bitwise. Any deviation means a clamp, a
    saturating accumulator, or an accumulator that is not the width it claims to be.

    Operands are deliberately bounded away from zero (|a|,|b| in [0.5, 1]). With randn*0.1
    inputs about 2.5% of the K products land in fp16's subnormal range, where scaling is no
    longer exact -- measured 39 / 98304 outputs differing by exactly one ULP (6.1e-5). That
    is correct fp16 behaviour, not a kernel defect, so the test must not depend on it.
    """
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 256, 384, 64
    # |value| in [0.5, 1.0] with random sign -> every product >= 0.25, far from subnormal,
    # and the K=64 accumulation peaks near 64, well inside fp16 range even after x4.
    def bounded(shape):
        mag = 0.5 + 0.5 * torch.rand(shape, device="cuda", dtype=torch.float16)
        sign = torch.where(torch.rand(shape, device="cuda") < 0.5, -1.0, 1.0).half()
        return mag * sign

    a, b = bounded((M, K)), bounded((N, K))
    base = matmul(a, b)
    scaled = matmul(a * 4.0, b)
    assert torch.isfinite(base).all() and torch.isfinite(scaled).all()
    assert torch.equal(scaled, (base.float() * 4.0).half()), (
        f"scaling A by 4 did not scale the result by exactly 4: "
        f"{(scaled != (base.float() * 4.0).half()).sum().item()} / {M * N} elements differ")
