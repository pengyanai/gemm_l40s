"""Exact, tolerance-free gates on indexing and layout.

These are the strongest tests in the suite: every expected value is exactly representable
and reachable by an exact floating-point path, so they assert bitwise equality. Any error in
tile mapping, thread layout, swizzle, or the epilogue's smem->gmem partition shows up as a
hard mismatch rather than as a number someone has to eyeball against a tolerance.

This is the class of bug that motivated the suite: a wrong epilogue thread layout produced
maxerr 4.06 where a correct one produces 7.8e-3, and the run still exited 0.
"""
import pytest

M, N, K = 256, 384, 128          # multiples of the 128x192x32 tile


def _mk(torch, m=M, n=N, k=K):
    return torch.zeros((m, k), device="cuda", dtype=torch.float16), \
           torch.zeros((n, k), device="cuda", dtype=torch.float16)


@pytest.mark.gpu
def test_one_hot_rows_select_exact_columns(torch_cuda, matmul):
    """A[i,:] = e_{j(i)}  =>  C[i,n] == B[n,j(i)] exactly.

    Every dot product is a sum with a single non-zero term, so the result is exact in any
    accumulator. A bitwise mismatch means an index is wrong somewhere -- nothing else.
    """
    torch = torch_cuda
    a, b = _mk(torch)
    j = torch.arange(M, device="cuda") % K
    a[torch.arange(M, device="cuda"), j] = 1.0
    b.copy_(torch.randn((N, K), device="cuda", dtype=torch.float16))

    c = matmul(a, b)
    expected = b[:, j].T.contiguous()                       # (M, N)
    assert torch.equal(c, expected), (
        f"{(c != expected).sum().item()} / {M * N} elements differ from an exactly "
        f"representable result -- indexing or layout is wrong")


@pytest.mark.gpu
def test_single_element_locates_both_axes(torch_cuda, matmul):
    """One non-zero in A and one in B: exactly one output element may be non-zero.

    Pins the (M, N) placement of the result, which a transposed or mis-swizzled epilogue
    would get wrong while still producing plausible-looking magnitudes.
    """
    torch = torch_cuda
    for (mi, ni, ki) in [(0, 0, 0), (M - 1, N - 1, K - 1), (130, 200, 17), (127, 191, 31)]:
        a, b = _mk(torch)
        a[mi, ki] = 2.0
        b[ni, ki] = 3.0
        c = matmul(a, b)
        nz = c.nonzero()
        assert nz.shape[0] == 1, f"expected exactly 1 non-zero, got {nz.shape[0]}"
        assert tuple(nz[0].tolist()) == (mi, ni), f"non-zero at {nz[0].tolist()}, want ({mi},{ni})"
        assert c[mi, ni].item() == 6.0, f"got {c[mi, ni].item()}, want 6.0"


@pytest.mark.gpu
def test_identity_reproduces_operand_exactly(torch_cuda, matmul):
    """A = I  =>  C == B^T exactly, for a square-in-K case."""
    torch = torch_cuda
    m = k = K
    n = N
    a = torch.eye(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn((n, k), device="cuda", dtype=torch.float16)
    # m=128 and k=128 are tile multiples; n=384 is a multiple of 192
    c = matmul(a, b)
    assert torch.equal(c, b.T.contiguous()), "A=I did not reproduce B^T bitwise"


@pytest.mark.gpu
def test_zero_operand_gives_exact_zero(torch_cuda, matmul):
    """Guards against uninitialised accumulators or stale shared memory."""
    torch = torch_cuda
    a, b = _mk(torch)
    b.copy_(torch.randn((N, K), device="cuda", dtype=torch.float16))
    c = matmul(a, b)                                        # a is all zeros
    assert torch.equal(c, torch.zeros_like(c)), "0 @ B was not exactly 0"
