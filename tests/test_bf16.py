"""bf16 gates -- the training precision, and the primary target of this repo's tuning work.

The shipped `matmul()` is fp16-only, so bf16 lives in bench/variants3.cu, which is the
parameterised config docs/ROADMAP.md P0-2 asks for: the warp grid and both copy thread
layouts are template parameters instead of hard-coded constants.

Why bf16 needs its own gates rather than reusing the fp16 ones:

  * sm_80/sm_89 offer exactly one bf16 MMA atom, SM80_16x8x16_F32BF16BF16F32_TN, so bf16 is
    always f32-accumulate. Its error profile is nothing like fp16's, and reusing an fp16
    budget either passes garbage or fails good kernels.
  * f32 accumulators are twice as many registers as fp16 ones. acc/thread = TM*TN/threads
    above 128 spills, which costs ~2x and is invisible without checking cudaFuncAttributes.
    The 8-warp configs exist precisely to stay under that line (docs/DESIGN_RULES.md rule 2).
  * changing the warp count changes kMmaPM/kMmaPN, which changes the epilogue thread layout.
    Getting that wrong is silent: measured maxerr 4.06 where correct is 7.8e-3, exit code 0.
"""
import pytest

import tolerance

SHAPES = [(1024, 3072, 3072), (4096, 3072, 3072)]


def _bf16_variants(ext):
    """(index, name) of every bf16 config in the module."""
    return [(v, n) for v, (n, bf) in enumerate(zip(ext.names3(), ext.isbf3())) if bf]


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_every_bf16_config_is_correct(torch_cuda, variants, M, N, K):
    """Every bf16 config must land inside the derived f32-accumulate budget."""
    torch = torch_cuda
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    ref = a.float() @ b.float().T
    rms_a = a.float().pow(2).mean().sqrt().item()
    rms_b = b.float().pow(2).mean().sqrt().item()
    tol = tolerance.budget(M, N, K, "bfloat16", "f32", rms_a, rms_b)

    checked = 0
    for v, name in _bf16_variants(variants):
        tm, tn, tk = variants.attrs_v3(v)[0:3]
        occ = variants.attrs_v3(v)[8]
        if M % tm or N % tn or K % tk or occ == 0:
            continue
        out = variants.forward_v3(a, b, v)
        torch.cuda.synchronize()
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out).all(), f"v{v} '{name}' produced NaN/Inf"
        maxerr = (out.float() - ref).abs().max().item()
        assert maxerr < tol, (
            f"v{v} '{name}' at {M}x{N}x{K}: maxerr {maxerr:.3e} exceeds bf16 budget "
            f"{tol:.3e} ({maxerr / tol:.0f}x over)")
        checked += 1
    assert checked >= 5, f"only {checked} bf16 configs exercised at {M}x{N}x{K}"


@pytest.mark.gpu
def test_bf16_configs_agree_with_each_other(torch_cuda, variants):
    """All bf16 configs compute the same maths, so they must agree to accumulator noise.

    Stronger than each matching an fp32 reference independently: a systematic error shared
    with the reference (wrong scaling, wrong transpose) would pass the budget test but shows
    up here as configs disagreeing among themselves.
    """
    torch = torch_cuda
    torch.manual_seed(0)
    M, N, K = 1024, 3072, 3072
    a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    b = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    outs = {}
    for v, name in _bf16_variants(variants):
        tm, tn, tk = variants.attrs_v3(v)[0:3]
        if M % tm or N % tn or K % tk or variants.attrs_v3(v)[8] == 0:
            continue
        outs[f"v{v}:{name}"] = variants.forward_v3(a, b, v).float()
    torch.cuda.synchronize()
    assert len(outs) >= 2
    ref_name, ref_out = next(iter(outs.items()))
    # all configs accumulate in f32 and round once to bf16, so they differ only by
    # accumulation order -- a couple of bf16 ulps at this magnitude
    limit = 8 * tolerance.EPS["bfloat16"] * ref_out.abs().max().item()
    for name, out in outs.items():
        d = (out - ref_out).abs().max().item()
        assert d < limit, (
            f"{name} disagrees with {ref_name} by {d:.3e} (limit {limit:.3e}) -- "
            f"configs computing different maths, not just different accumulation order")


@pytest.mark.gpu
def test_bf16_recommended_config_does_not_spill(torch_cuda, variants):
    """The 8-warp bf16 configs exist to keep acc/thread <= 128. Assert they actually do.

    A regression here is a 2x performance loss that no numerics test would ever catch:
    docs/BENCHMARK.md measured the spilling 4-warp 128x192 config at 0.40-0.58x cuBLAS and
    the non-spilling 8-warp one at 0.94-1.37x.
    """
    offenders = []
    for v, name in _bf16_variants(variants):
        tm, tn, tk, stages, threads, smem, regs, lmem, occ, acc = variants.attrs_v3(v)
        if threads >= 256 and lmem > 0:
            offenders.append(f"v{v} '{name}': {threads} threads, acc/thr={acc}, "
                             f"regs={regs}, lmem={lmem}B")
        # design rule 2 must explain any spill that does occur
        if lmem > 0:
            assert acc > 128, (
                f"v{v} '{name}' spills {lmem}B with acc/thread={acc} <= 128 -- "
                f"docs/DESIGN_RULES.md rule 2 does not explain this")
    assert not offenders, "8-warp bf16 configs are spilling:\n  " + "\n  ".join(offenders)


@pytest.mark.gpu
def test_bf16_one_hot_is_exact(torch_cuda, variants):
    """Tolerance-free layout gate for bf16, mirroring tests/test_structural.py for fp16.

    A[i,:] = e_j means each dot product has a single non-zero term, exact in f32 accumulate
    and exactly representable in bf16. Any index or thread-layout error is a hard mismatch.
    """
    torch = torch_cuda
    M, N, K = 1024, 3072, 3072
    j = torch.arange(M, device="cuda") % K
    a = torch.zeros((M, K), device="cuda", dtype=torch.bfloat16)
    a[torch.arange(M, device="cuda"), j] = 1.0
    b = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)
    expected = b[:, j].T.contiguous()

    for v, name in _bf16_variants(variants):
        tm, tn, tk = variants.attrs_v3(v)[0:3]
        if M % tm or N % tn or K % tk or variants.attrs_v3(v)[8] == 0:
            continue
        out = variants.forward_v3(a, b, v)
        torch.cuda.synchronize()
        assert torch.equal(out, expected), (
            f"v{v} '{name}': {(out != expected).sum().item()}/{M * N} elements differ from "
            f"an exactly representable result -- indexing or thread layout is wrong")
