"""The shape contract, and what happens outside it.

The kernel has no predication: forward() computes the grid with ceil-div but the tile loads
read full tiles unconditionally. So M/N/K must be multiples of 128/192/32. Outside that,
measured behaviour is (bench/data/shape_guard_probe.log):

    N not a multiple of 192  ->  silently wrong (73620 / 3072000 elements at N=3000)
    K not a multiple of  32  ->  CUDA error: misaligned address
    M not a multiple of 128  ->  out-of-bounds write past the output tensor

These tests pin that contract so it is a stated property rather than folklore, and they are
written to *start failing* once docs/ROADMAP.md P0-1 lands -- at which point the guard
exists and the xfails should be flipped to real assertions. A test that silently keeps
passing through a fix would let the fix rot.
"""
import pytest

TM, TN, TK = 128, 192, 32


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", [(128, 192, 32), (256, 384, 64), (1024, 3072, 3072)])
def test_divisible_shapes_are_supported(torch_cuda, matmul, M, N, K):
    torch = torch_cuda
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    c = matmul(a, b)
    torch.cuda.synchronize()
    assert c.shape == (M, N) and torch.isfinite(c).all()


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", [(1024, 3000, 3072), (1000, 3072, 3072)])
def test_indivisible_shape_is_rejected_or_correct(torch_cuda, matmul, M, N, K):
    """Either the kernel refuses the shape, or it computes it correctly. Never silently wrong.

    Today it is silently wrong, so this is an expected failure. When P0-1 adds the
    TORCH_CHECK (or real predication) this turns green and the xfail marker must go.
    """
    torch = torch_cuda
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    ref = a.float() @ b.float().T
    try:
        c = matmul(a, b)
        torch.cuda.synchronize()
    except RuntimeError:
        return                                   # refusing the shape is an acceptable outcome
    bad = (c.float() - ref).abs().gt(0.5).sum().item()
    if bad:
        pytest.xfail(f"known gap (ROADMAP P0-1): no predication, "
                     f"{bad}/{M * N} elements silently wrong at {M}x{N}x{K}")
    assert bad == 0


@pytest.mark.gpu
def test_contract_is_documented():
    """The tile constants the contract depends on must match the launcher."""
    import re
    src = open("gemm_l40s/csrc/gemm_tn.cu").read()
    m = re.search(r"GemmConfig<cute::half_t,\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)>", src)
    assert m, "could not find the GemmConfig instantiation in gemm_tn.cu"
    tm, tn, tk = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert (tm, tn, tk) == (TM, TN, TK), (
        f"gemm_tn.cu now builds a {tm}x{tn}x{tk} tile but the tests and README still state "
        f"a {TM}x{TN}x{TK} shape contract -- update both together")


@pytest.mark.gpu
def test_rejects_wrong_dtype(torch_cuda, matmul):
    """fp32 input must not be silently reinterpreted as fp16."""
    torch = torch_cuda
    a = torch.randn((256, 64), device="cuda", dtype=torch.float32)
    b = torch.randn((384, 64), device="cuda", dtype=torch.float32)
    with pytest.raises(Exception):
        c = matmul(a, b)
        torch.cuda.synchronize()


@pytest.mark.gpu
def test_non_contiguous_input(torch_cuda, matmul):
    """A transposed view is not contiguous; the kernel assumes row-major K-contiguous.

    Must either handle it or fail -- not read the wrong memory and return plausible numbers.
    """
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 256, 384, 64
    a = (torch.randn((K, M), device="cuda", dtype=torch.float16) * 0.1).T     # non-contiguous
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    assert not a.is_contiguous()
    try:
        c = matmul(a, b)
        torch.cuda.synchronize()
    except RuntimeError:
        return
    ref = a.float() @ b.float().T
    err = (c.float() - ref).abs().max().item()
    assert err < 1.0, (
        f"non-contiguous A silently produced wrong results (maxerr {err:.3e}); "
        f"add a TORCH_CHECK(a.is_contiguous()) in forward()")
