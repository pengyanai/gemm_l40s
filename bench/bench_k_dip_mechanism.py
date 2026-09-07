"""Locate the mechanism behind the K=8192 dip (established as real in bench_k_dip_ab.py).

Three hypotheses to separate:
  H1 L2 capacity / partition effect  -> dip is confined to a K window, edges visible
  H2 k-loop tail or divisibility     -> dip tracks K/kTileK divisibility, not K magnitude
  H3 the RIVAL got faster at 8192    -> our absolute time is smooth; only the ratio dips

Design: fine sweep of K around 8192 with paired timing (clock is common-mode in the ratio,
as established previously), and report ABSOLUTE times for both sides plus per-K derived
quantities. Absolute time normalised by K ("us per 1k of K") is the discriminator: if ours
rises at 8192 it is H1/H2; if ours is flat and only the rival dips, it is H3.
"""
import statistics, sys, torch
sys.path.insert(0, "/tmp/gemm")
from gemm_l40s import ops

M, N = 1024, 3072
TILE_K = 64
# fine grid around 8192 plus reference points further out
KS = [6144, 7168, 7680, 7936, 8064, 8128, 8192, 8256, 8320, 8448, 8704, 9216, 10240, 12288]
PAIRS = 150


def paired(fa, fb, n=PAIRS, warm=25):
    for _ in range(warm):
        fa(); fb()
    torch.cuda.synchronize()
    out = []
    for _ in range(n):
        sa = torch.cuda.Event(enable_timing=True); ea = torch.cuda.Event(enable_timing=True)
        sb = torch.cuda.Event(enable_timing=True); eb = torch.cuda.Event(enable_timing=True)
        sa.record(); fa(); ea.record()
        sb.record(); fb(); eb.record()
        torch.cuda.synchronize()
        ta, tb = sa.elapsed_time(ea) * 1000, sb.elapsed_time(eb) * 1000
        if ta > 0 and tb > 0:
            out.append((ta, tb))
    return out


big = torch.randn((8192, 8192), device="cuda", dtype=torch.bfloat16)
for _ in range(80):
    big @ big.T
torch.cuda.synchronize(); del big; torch.cuda.empty_cache()

torch.manual_seed(0)
one = torch.tensor(1.0, device="cuda")
print(f"{'K':>7}{'K/64':>6}{'%2':>4}{'B(MB)':>8}{'ours':>10}{'rival':>10}{'ratio':>8}"
      f"{'ours/K':>10}{'rival/K':>10}")
rows = []
for K in KS:
    a16 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
    b16 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
    a8, b8 = a16.to(torch.float8_e4m3fn), b16.to(torch.float8_e4m3fn)
    p = paired(lambda: ops.matmul_fp8(a8, b8),
               lambda: torch._scaled_mm(a8, b8.T, scale_a=one, scale_b=one,
                                        out_dtype=torch.bfloat16))
    ta = statistics.median([x[0] for x in p])
    tb = statistics.median([x[1] for x in p])
    r = statistics.median([x[1] / x[0] for x in p])
    ntile = K // TILE_K
    bmb = N * K / 1e6
    # us per 1000 of K: removes the linear-in-K trend so a local anomaly stands out
    print(f"{K:>7}{ntile:>6}{ntile % 2:>4}{bmb:>8.1f}{ta:>9.1f}u{tb:>9.1f}u{r:>7.3f}x"
          f"{ta / K * 1000:>9.3f}{tb / K * 1000:>9.3f}", flush=True)
    rows.append((K, ta, tb, r, ta / K * 1000, tb / K * 1000))
    del a16, b16, a8, b8; torch.cuda.empty_cache()

print("\n--- discriminator ---")
base = [r for r in rows if r[0] in (7168, 9216)]
mid = [r for r in rows if r[0] == 8192][0]
ob = statistics.mean([r[4] for r in base]); rb = statistics.mean([r[5] for r in base])
print(f"neighbours (7168, 9216) mean us-per-1k-K: ours {ob:.3f}, rival {rb:.3f}")
print(f"K=8192                  us-per-1k-K: ours {mid[4]:.3f} ({mid[4]/ob-1:+.1%}), "
      f"rival {mid[5]:.3f} ({mid[5]/rb-1:+.1%})")
print("H3 (rival got faster) holds if rival deviates negatively while ours is flat;")
print("H1/H2 (we got slower) holds if ours deviates positively.")
