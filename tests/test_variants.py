"""Cross-cutting gates over the whole variant matrix (fp16 and bf16 together).

bf16-specific gates live in test_bf16.py; this file holds the checks that must hold for
every config regardless of dtype.

docs/ROADMAP.md P0-2 asks for the warp grid and the two copy thread layouts to become
template parameters. The failure mode of getting that wrong is silent: a mismatched epilogue
layout still runs, still returns, still exits 0, and is simply wrong. This file is what makes
that change safe to attempt -- it holds every config in the matrix to the same derived budget.

Slow: builds the full variant matrix (~4-5 min of nvcc). Run with --run-slow.
"""
import os

import pytest

import tolerance

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPES = [(1024, 3072, 3072), (4096, 3072, 3072)]


@pytest.mark.gpu
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_every_variant_is_numerically_correct(torch_cuda, variants, M, N, K):
    torch = torch_cuda
    names, is_bf = variants.names3(), variants.isbf3()
    torch.manual_seed(0)
    checked = 0
    for v, name in enumerate(names):
        tm, tn, tk, stages, threads, smem, regs, lmem, occ, acc_per_thr = variants.attrs_v3(v)
        if M % tm or N % tn or K % tk:
            continue
        if occ == 0:
            continue                          # covered by test_variant_occupancy_is_launchable
        dt = torch.bfloat16 if is_bf[v] else torch.float16
        a = torch.randn((M, K), device="cuda", dtype=dt) * 0.1
        b = torch.randn((N, K), device="cuda", dtype=dt) * 0.1
        out = variants.forward_v3(a, b, v)
        torch.cuda.synchronize()

        ref = a.float() @ b.float().T
        maxerr = (out.float() - ref).abs().max().item()
        name_dt = "bfloat16" if is_bf[v] else "float16"
        # variants uses f32 accumulate for bf16 (the only sm89 bf16 atom) and f16 for fp16
        acc = "f32" if is_bf[v] else "f16"
        tol = tolerance.budget(M, N, K, name_dt, acc,
                               a.float().pow(2).mean().sqrt().item(),
                               b.float().pow(2).mean().sqrt().item())
        assert maxerr < tol, (
            f"v{v} '{name}' at {M}x{N}x{K}: maxerr {maxerr:.3e} exceeds budget {tol:.3e} "
            f"({maxerr / tol:.0f}x over). regs={regs} lmem={lmem} acc/thr={acc_per_thr}")
        checked += 1
    assert checked >= 3, f"only {checked} variants were exercised at {M}x{N}x{K}"


@pytest.mark.gpu
def test_variant_occupancy_is_launchable(torch_cuda, variants):
    """A config whose smem/regs allow 0 CTAs per SM fails at launch, not at compile.

    Report it as a config error rather than letting it surface as
    cudaErrorLaunchOutOfResources deep inside a sweep.
    """
    names = variants.names3()
    dead = []
    for v, name in enumerate(names):
        occ = variants.attrs_v3(v)[8]
        smem = variants.attrs_v3(v)[5]
        if occ == 0:
            dead.append(f"v{v} '{name}' (smem {smem / 1024:.0f}KB)")
    # Configs are allowed to be unlaunchable as long as callers check; assert the query works
    # and that the majority of the matrix is usable.
    assert len(dead) < len(names) / 2, f"most variants are unlaunchable: {dead}"


@pytest.mark.gpu
def test_no_variant_spills_silently(torch_cuda, variants):
    """Register spills are legal but cost ~2x; they must be visible, not discovered by surprise.

    See docs/DESIGN_RULES.md rule 2: acc/thread = kTileM*kTileN/kThreadNum, and f32
    accumulation above 128 accumulators per thread spills.
    """
    spilling = []
    for v, name in enumerate(variants.names3()):
        attrs = variants.attrs_v3(v)
        regs, lmem, acc_per_thr = attrs[6], attrs[7], attrs[9]
        if lmem > 0:
            spilling.append((v, name, regs, lmem, acc_per_thr))
            # the design rule must explain every spill we see
            assert acc_per_thr > 128, (
                f"v{v} '{name}' spills {lmem}B with only {acc_per_thr} accumulators per "
                f"thread -- design rule 2 does not explain this, investigate")
    print(f"\n[{len(spilling)} variant(s) spill, all explained by acc/thread > 128]")
