"""Derived error tolerance for GEMM correctness gates.

A single hard-coded atol cannot gate this kernel: fp16-accumulate legitimately produces
~2e-2 max error where fp32-accumulate produces ~1e-3, and both grow with K. A threshold
loose enough for the former passes garbage for the latter.

So the budget is derived instead:

    tol = C * eps * scale(K) * rms(A) * rms(B) * order(M*N)

    eps        machine epsilon of the narrowest format a value passes through
                 fp16 -> 2^-11   (10 explicit mantissa bits)
                 bf16 -> 2^-8    (7 explicit mantissa bits)
    scale(K)   K        when the accumulator itself is narrow (fp16 accumulate): every one
                        of the K adds rounds against a partial sum of magnitude ~sqrt(K),
                        so error grows ~K
               sqrt(K)  when the accumulator is fp32: accumulation is exact to the output
                        format's eye and the final cast to fp16/bf16 dominates, acting on a
                        result of magnitude ~sqrt(K)
    order(MN)  sqrt(2 ln(MN)) -- max of MN approximately-gaussian samples. `maxerr` is an
               extreme-value statistic, so this term must be there or the budget is wrong
               by 4-6x on large outputs and the model stops transferring across shapes.

Validated against every maxerr measured on L40S (docs/BENCHMARK.md, bench/data/*.log):
K in {3072, 6144, 12288}, M*N in [0.8M, 100M], all three (input, accumulator) regimes.
Worst measured/model ratio was 1.34, so C = 4 leaves ~3x headroom while still catching
the epilogue thread-layout bug that motivated this file (see tests/README.md) by ~90x.
"""
import math

# half-ulp of 1.0 for each format: 2^-(explicit_mantissa_bits + 1)
EPS = {
    "float16": 2.0 ** -11,        # 10 explicit mantissa bits
    "bfloat16": 2.0 ** -8,        #  7
    "float8_e4m3fn": 2.0 ** -4,   #  3  -- e4m3, the format sm89 FP8 tensor cores take
    "float8_e5m2": 2.0 ** -3,     #  2  -- e5m2 trades mantissa for range
    "float32": 2.0 ** -24,        # 23
}

# Safety factor over the worst ratio observed across the validation set (1.34).
C_DEFAULT = 4.0

# (in_dtype, accumulate, M, N, K) -> measured maxerr on L40S. Used by self_check() so the
# model is itself under test: if someone retunes the constants, this table says whether the
# result still bounds reality.
REFERENCE = [
    ("float16", "f16", 1024, 3072, 3072, 1.973e-02),
    ("float16", "f16", 1024, 3072, 6144, 3.909e-02),
    ("float16", "f16", 1024, 3072, 12288, 7.467e-02),
    ("float16", "f16", 4096, 3072, 3072, 2.054e-02),
    ("float16", "f16", 4096, 6144, 6144, 4.733e-02),
    ("float16", "f16", 8192, 12288, 3072, 2.411e-02),
    ("float16", "f32", 1024, 3072, 3072, 9.892e-04),
    ("float16", "f32", 1024, 3072, 12288, 3.978e-03),
    ("float16", "f32", 4096, 6144, 6144, 1.898e-03),
    ("float16", "f32", 8192, 12288, 3072, 9.956e-04),
    ("bfloat16", "f32", 1024, 3072, 3072, 7.810e-03),
    ("bfloat16", "f32", 4096, 6144, 6144, 1.240e-02),
    ("bfloat16", "f32", 8192, 12288, 3072, 7.820e-03),
]


def budget(M, N, K, in_dtype, accumulate, rms_a, rms_b, C=C_DEFAULT):
    """Max absolute error allowed for a correct MxNxK GEMM. See module docstring.

    For FP8 the caller usually wants `quantisation_budget` instead: when the operands are
    themselves quantised to e4m3, the error against an fp32 reference is dominated by that
    quantisation, not by anything the kernel does, and this budget would be far too tight.
    """
    if in_dtype not in EPS:
        raise ValueError(f"unknown input dtype {in_dtype!r}")
    if accumulate not in ("f16", "f32"):
        raise ValueError(f"accumulate must be 'f16' or 'f32', got {accumulate!r}")
    eps = EPS[in_dtype]
    scale = K if accumulate == "f16" else math.sqrt(K)
    order = math.sqrt(2.0 * math.log(max(M * N, 2)))
    return C * eps * scale * rms_a * rms_b * order


def quantisation_budget(K, in_dtype, rms_a, rms_b, C=C_DEFAULT):
    """Budget when the *operands* were quantised into a narrow format (FP8 workflows).

    Quantising a and b to e4m3 perturbs each by ~eps*|a|. The K products then carry a
    relative error ~2*eps and their sum grows as sqrt(K) with random signs, so

        err ~ C * 2 * eps * sqrt(K) * rms_a * rms_b

    This dominates the accumulator's own error by orders of magnitude (f32 accumulate is
    2^-24), which is why an FP8 GEMM must be gated against a *quantised* reference for
    kernel correctness, and against this budget only when comparing to full-precision truth.
    """
    eps = EPS[in_dtype]
    return C * 2.0 * eps * math.sqrt(K) * rms_a * rms_b


def self_check(C=C_DEFAULT, verbose=False):
    """Assert the model bounds every measured maxerr, and is not absurdly loose."""
    worst_ratio = 0.0
    for in_dtype, acc, M, N, K, measured in REFERENCE:
        # the validation runs used randn * 0.1 for both operands
        tol = budget(M, N, K, in_dtype, acc, 0.1, 0.1, C=C)
        ratio = measured / tol
        worst_ratio = max(worst_ratio, ratio)
        if verbose:
            print(f"  {in_dtype:<9}{acc:<5}{M}x{N}x{K:<7} measured={measured:.3e} "
                  f"budget={tol:.3e} used={ratio:.0%}")
        assert measured < tol, (
            f"model does not bound reality: {in_dtype}/{acc} {M}x{N}x{K} "
            f"measured {measured:.3e} >= budget {tol:.3e}")
    # A budget nobody ever comes close to is not a gate. Require the tightest case to use
    # at least 5% of its budget, i.e. C is not orders of magnitude too generous.
    assert worst_ratio > 0.05, f"budget is vacuously loose (worst case uses {worst_ratio:.1%})"
    return worst_ratio


if __name__ == "__main__":
    print("validating tolerance model against measured L40S data")
    r = self_check(verbose=True)
    print(f"\nOK - worst case uses {r:.0%} of its budget (C={C_DEFAULT})")
