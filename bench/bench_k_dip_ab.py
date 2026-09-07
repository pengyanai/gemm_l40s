"""Paired-ratio A/B for the K=8192 dip.

The previous attempt failed for a measurable reason: clock swung 1860-2490 MHz and the
anchor itself varied 64% across rounds, so 5-10% per-point spread swamped the ~7% effect.
Clock locking is not permitted in this container, so the fix is experimental design rather
than environment control.

Key change: ours and the rival are timed BACK-TO-BACK inside one iteration, so both see the
same instantaneous clock. The per-iteration RATIO is therefore clock-invariant -- common-mode
frequency variation divides out exactly, which is what lets a 7% effect survive 10% absolute
noise. We report the median ratio and its bootstrap CI, plus the absolute spread for contrast.
"""
import random, statistics, sys, torch
sys.path.insert(0, "/tmp/gemm")
from gemm_l40s import ops

KS = [4096, 6144, 8192, 12288]
M, N = 1024, 3072
PAIRS = 400          # paired samples per K
one = None


def paired(fn_a, fn_b, n=PAIRS, warm=30):
    """Return per-iteration ratios b/a, timed adjacently so the clock is common-mode."""
    for _ in range(warm):
        fn_a(); fn_b()
    torch.cuda.synchronize()
    out = []
    for _ in range(n):
        sa = torch.cuda.Event(enable_timing=True); ea = torch.cuda.Event(enable_timing=True)
        sb = torch.cuda.Event(enable_timing=True); eb = torch.cuda.Event(enable_timing=True)
        sa.record(); fn_a(); ea.record()
        sb.record(); fn_b(); eb.record()
        torch.cuda.synchronize()
        ta, tb = sa.elapsed_time(ea), sb.elapsed_time(eb)
        if ta > 0 and tb > 0:
            out.append((tb / ta, ta * 1000, tb * 1000))
    return out


def boot_ci(vals, reps=2000):
    n = len(vals)
    meds = sorted(statistics.median(random.choices(vals, k=n)) for _ in range(reps))
    return meds[int(0.025 * reps)], meds[int(0.975 * reps)]


big = torch.randn((8192, 8192), device="cuda", dtype=torch.bfloat16)
for _ in range(80):
    big @ big.T
torch.cuda.synchronize(); del big; torch.cuda.empty_cache()

torch.manual_seed(0)
one = torch.tensor(1.0, device="cuda")
print(f"{'K':>7}{'ours(us)':>10}{'rival(us)':>11}{'ratio':>8}{'95% CI':>16}"
      f"{'abs spread':>12}{'ratio spread':>14}")
res = {}
for K in KS:
    a16 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    b16 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, b8 = a16.to(torch.float8_e4m3fn), b16.to(torch.float8_e4m3fn)
    ours = lambda: ops.matmul_fp8(a8, b8)                                            # noqa: E731
    rival = lambda: torch._scaled_mm(a8, b8.T, scale_a=one, scale_b=one,             # noqa: E731
                                     out_dtype=torch.bfloat16)
    p = paired(ours, rival)
    ratios = [x[0] for x in p]
    ta = [x[1] for x in p]; tb = [x[2] for x in p]
    r = statistics.median(ratios); lo, hi = boot_ci(ratios)
    abs_spread = (statistics.quantiles(ta, n=20)[18] - statistics.quantiles(ta, n=20)[0]) / statistics.median(ta)
    r_spread = (statistics.quantiles(ratios, n=20)[18] - statistics.quantiles(ratios, n=20)[0]) / r
    res[K] = (r, lo, hi)
    print(f"{K:>7}{statistics.median(ta):>9.1f}u{statistics.median(tb):>10.1f}u{r:>7.3f}x"
          f"  [{lo:.3f}, {hi:.3f}]{abs_spread:>11.1%}{r_spread:>13.1%}", flush=True)
    del a16, b16, a8, b8; torch.cuda.empty_cache()

print("\nverdict: is K=8192 below BOTH neighbours with non-overlapping CIs?")
r6, l6, h6 = res[6144]; r8, l8, h8 = res[8192]; r12, l12, h12 = res[12288]
sep6 = l6 > h8
sep12 = l12 > h8
print(f"  K=6144 {r6:.3f} [{l6:.3f},{h6:.3f}]  vs  K=8192 {r8:.3f} [{l8:.3f},{h8:.3f}]"
      f"  -> {'separated' if sep6 else 'OVERLAP'}")
print(f"  K=12288 {r12:.3f} [{l12:.3f},{h12:.3f}] vs  K=8192 {r8:.3f} [{l8:.3f},{h8:.3f}]"
      f"  -> {'separated' if sep12 else 'OVERLAP'}")
print(f"  => dip is {'REAL (shape property)' if (sep6 and sep12) else 'NOT ESTABLISHED (within noise)'}")
