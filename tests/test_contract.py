"""The shape contract, and what happens outside it."""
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

@pytest.mark.parametrize("M,N,K", [(1024, 3000, 3072), (1000, 3072, 3072),
                                   (128, 192, 33), (0, 192, 32)])
def test_indivisible_shape_is_rejected(torch_cuda, matmul, M, N, K):
    torch = torch_cuda
    a = torch.zeros((M, K), device="cuda", dtype=torch.float16)
    b = torch.zeros((N, K), device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        matmul(a, b)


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
    """A transposed view is not contiguous; the kernel assumes row-major K-contiguous."""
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



@pytest.mark.gpu

@pytest.mark.parametrize("bias", [False, True])
def test_fp16_respects_current_stream(torch_cuda, matmul, bias):
    torch = torch_cuda
    stream = torch.cuda.Stream()
    a = torch.zeros((128, 32), device="cuda", dtype=torch.float16)
    b = torch.zeros((192, 32), device="cuda", dtype=torch.float16)
    offset = torch.zeros(192, device="cuda", dtype=torch.float16) if bias else None
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(5_000_000)
        a.fill_(1)
        b.fill_(1)
        if offset is not None:
            offset.fill_(1)
        result = matmul(a, b, offset) if bias else matmul(a, b)
        snapshot = result.clone()
    stream.synchronize()
    assert torch.all(snapshot == (33 if bias else 32))
