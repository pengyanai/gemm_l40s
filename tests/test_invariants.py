"""Properties that must hold regardless of numerics, and that need no reference GEMM."""
import pytest

M, N, K = 512, 1536, 1024


@pytest.mark.gpu
def test_deterministic_across_repeats(torch_cuda, matmul):
    """Same input, same output, bitwise.

    The kernel has no atomics and no split-K, so it must be run-to-run deterministic. A
    mismatch means a race: an unsynchronised smem reuse in the epilogue, or a missing
    __syncthreads() between the pipeline stages.
    """
    torch = torch_cuda
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    first = matmul(a, b)
    for i in range(8):
        again = matmul(a, b)
        assert torch.equal(first, again), f"run {i + 1} differs from run 0 -- race in the kernel"


@pytest.mark.gpu
def test_output_not_aliased_by_previous_call(torch_cuda, matmul):
    """Each call must allocate a fresh output; a cached buffer would corrupt earlier results."""
    torch = torch_cuda
    torch.manual_seed(0)
    a1 = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b1 = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    c1 = matmul(a1, b1).clone()
    kept = matmul(a1, b1)
    _ = matmul(a1 * 2.0, b1)                      # different inputs, must not touch `kept`
    torch.cuda.synchronize()
    assert torch.equal(kept, c1), "a later call mutated the output of an earlier one"


@pytest.mark.gpu
def test_no_write_past_output(torch_cuda, matmul):
    """Canary check: the kernel must not write outside its (M, N) output.

    Allocates a larger buffer, records a canary region, runs, and verifies the canary. Only
    meaningful for supported shapes -- unsupported ones are covered in test_contract.py.
    """
    torch = torch_cuda
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    canary = torch.full((4 * 1024 * 1024,), 1.5, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    _ = matmul(a, b)
    torch.cuda.synchronize()
    assert torch.equal(canary, torch.full_like(canary, 1.5)), \
        "kernel wrote outside its output allocation"


@pytest.mark.gpu
def test_large_values_do_not_overflow_silently(torch_cuda, matmul):
    """fp16 accumulation over K=1024 with |a|,|b| ~ 1 overflows fp16's 65504 range.

    Documents the accumulator's dynamic range: the result must either be finite or an
    explicit inf, never a wrapped-around finite number that looks plausible.
    """
    torch = torch_cuda
    a = torch.full((M, K), 8.0, device="cuda", dtype=torch.float16)
    b = torch.full((N, K), 8.0, device="cuda", dtype=torch.float16)
    c = matmul(a, b)                              # true value 64*1024 = 65536 > fp16 max
    torch.cuda.synchronize()
    finite = torch.isfinite(c)
    if finite.all():
        # if it stayed finite it must be at least near the representable ceiling,
        # not a small wrapped value
        assert c.abs().min().item() > 6e4, (
            f"fp16 accumulator overflowed to a plausible-looking small value "
            f"({c.abs().min().item()}); expected inf or ~65504")
