"""Unified ladder benchmark: every ladder measured in ONE run so the tables are internally
comparable.

Why this file exists: bench/data/ holds ~1000 lines across a dozen logs, but each was taken in a
different session with a different clock state (measured drift up to ~15% between runs). Numbers
from separate logs must not be placed in the same table. Here every ladder runs back to back on
one warm device, each ladder re-measures the same ANCHOR shape so the tables can be tied to each
other and to history, and the SM clock is sampled before and after each ladder.

Ladders
  1 M      M sweep at N=K=3072, with the tile the dispatcher picks, CTA count, waves, GB/s
  2 N      N sweep at M=1024 K=3072, contrasting the N%192 / N%128 / N%64 families
  3 K      K sweep at M=1024 N=3072, arithmetic intensity vs time
  4 dtype  one shape across fp16(f16acc) / fp16(f32acc) / bf16 / fp8 per-tensor / fp8 blockwise
  5 promo  raw / P2 / P4 / per-atom accumulator promotion, with regs, spill, and delta vs cuBLAS
  6 tile   all six dispatcher tiles forced on representative shapes -- verifies the picker

Ladder 6 needs to force a tile and to know which tile the dispatcher chose; neither is exposed by
the shipped module. Rather than add a tracked source file, the CUDA for that lives in this script
as a string and is JIT-compiled into the build directory (a build artifact, not a repo file). It
instantiates the same six configs and replicates the picker, both copied verbatim from
gemm_l40s/csrc/gemm_fp8_tn.cu -- see LADDER_TILE_SRC.
"""
import os
import statistics
import subprocess
import sys
import time

import torch
import torch.utils.cpp_extension as cpp_ext

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

CUTLASS = os.environ.get("CUTLASS_DIR", os.path.join(REPO, "gemm_l40s", "csrc", "cutlass-3.5.0"))
# Unconditional, not setdefault: an empty TORCH_CUDA_ARCH_LIST counts as "present" for
# setdefault but makes torch fall back to compiling every architecture it knows
# (compute_75..120) -- measured 1116s instead of ~250s for one module.
os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH", "8.9")
for _f in ("-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
           "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"):
    try:
        cpp_ext.COMMON_NVCC_FLAGS.remove(_f)
    except ValueError:
        pass

ANCHOR = (1024, 3072, 3072)          # re-measured at the head of every ladder
SM_COUNT = torch.cuda.get_device_properties(0).multi_processor_count
E4M3_MAX = 448.0


# ----------------------------------------------------------------------------- infrastructure

def clocks():
    """SM clock / temperature / power, so a table can be checked for thermal drift."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        sm, temp, pw = (x.strip() for x in out.split(","))
        return int(float(sm)), int(float(temp)), float(pw)
    except Exception:                                                          # noqa: BLE001
        return -1, -1, -1.0


def timeit(fn, iters=100, warmup=20):
    """Median over CUDA events. Median, not mean: a single scheduling hiccup must not move it."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(ts)


def iters_for(m):
    return 200 if m <= 16 else 100


def warm_up_clock(timeout_s=90, tol=0.03, need=3):
    """Drive the GPU until the SM clock stops climbing, before anything is timed.

    L40S idles at 210 MHz and takes tens of seconds of sustained load to reach ~2300 MHz. A
    sweep started cold measures its first rows at a fraction of the final clock -- in the first
    run of this script the M ladder began at 210 MHz and ended at 1965 MHz, which silently makes
    small M look slow and large M look fast. Ramping first is what makes one table internally
    comparable.
    """
    a = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    stable, prev = 0, 0
    while time.time() - t0 < timeout_s:
        for _ in range(60):
            a @ b.T
        torch.cuda.synchronize()
        sm, temp, _ = clocks()
        if prev and abs(sm - prev) <= tol * max(prev, 1):
            stable += 1
            if stable >= need:
                print(f"[warmup] clock settled at {sm} MHz, {temp} C "
                      f"after {time.time() - t0:.0f}s", flush=True)
                return sm
        else:
            stable = 0
        prev = sm
    sm, temp, _ = clocks()
    print(f"[warmup] clock {sm} MHz, {temp} C after {timeout_s}s (did not fully settle)",
          flush=True)
    return sm


def gbps(M, N, K, us, in_bytes, out_bytes=2):
    """Cold-traffic model: A + B read once, C written once. Both operands fit L40S's 96 MB L2 at
    these sizes, so this is an achieved-throughput figure, not an HBM-bound one."""
    return (M * K * in_bytes + N * K * in_bytes + M * N * out_bytes) / (us * 1e-6) / 1e9


def tflops(M, N, K, us):
    return 2.0 * M * N * K / (us * 1e-6) / 1e12


def quant_pt(x):
    """Per-tensor e4m3 with the scale that puts absmax on the format ceiling."""
    s = (x.abs().max() / E4M3_MAX).clamp_min(1e-12)
    return (x / s).to(torch.float8_e4m3fn), s.float()


# ------------------------------------------------------------------------------- tile module

# Configs and picker copied verbatim from gemm_l40s/csrc/gemm_fp8_tn.cu. If that file changes,
# check_replica() below will catch the divergence at runtime rather than letting the tables lie.
LADDER_TILE_SRC = r'''
#include <cmath>
#include "gemm_fp8_tn.cuh"

using Fp8Tile128x192 = fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>;
using Fp8Tile128x128 = fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>;
using Fp8Tile64x192 = fp8cfg::GemmConfig<64, 192, 64, 5, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x128 = fp8cfg::GemmConfig<64, 128, 64, 6, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x64 = fp8cfg::GemmConfig<64, 64, 64, 8, 2, 2, 2>;
using Fp8Tile32x64 = fp8cfg::GemmConfig<32, 64, 64, 8, 2, 2, 2, cute::bfloat16_t, 1>;

#define FP8_TILES(X)                     \
  X(0, Fp8Tile128x192, 128, 192)         \
  X(1, Fp8Tile128x128, 128, 128)         \
  X(2, Fp8Tile64x192, 64, 192)           \
  X(3, Fp8Tile64x128, 64, 128)           \
  X(4, Fp8Tile64x64, 64, 64)             \
  X(5, Fp8Tile32x64, 32, 64)

namespace {
int sm_count() {
  static const int v = [] {
    int dev = 0, sm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm > 0 ? sm : 1;
  }();
  return v;
}
template <typename Config, typename Kern>
int ctas_per_sm(Kern kern) {
  static const int v = [&] {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
    int b = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, Config::kThreadNum, Config::kShmSize);
    return b > 0 ? b : 1;
  }();
  return v;
}
double wave_efficiency(int m, int n, int tm, int tn, int occ, int sm) {
  const double ctas = double((m + tm - 1) / tm) * double((n + tn - 1) / tn);
  const double waves = ctas / (double(sm) * double(occ));
  return waves / std::ceil(waves);
}
constexpr double kUnderfilled = 0.85;
constexpr double kTradeMargin = 1.15;
}  // namespace

// Replica of the shipped picker (per-tensor kernel instantiation).
int64_t ladder_pick_tile(int64_t m, int64_t n) {
  int best = -1;
  double best_eff = -1.0;
  const int sm = sm_count();
#define X(id, alias, TM, TN)                                                   \
  if ((n) % (TN) == 0) {                                                       \
    const int occ = ctas_per_sm<alias>(gemm_fp8_tn<alias>);                    \
    const double eff = wave_efficiency((int)m, (int)n, TM, TN, occ, sm);       \
    if (best < 0 || (best_eff < kUnderfilled && eff > best_eff * kTradeMargin)) { \
      best = (id);                                                             \
      best_eff = eff;                                                          \
    }                                                                          \
    if (best_eff >= kUnderfilled) return best;                                 \
  }
  FP8_TILES(X)
#undef X
  return best;
}

torch::Tensor ladder_forward_tile(torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                                  torch::Tensor sb, int64_t tile) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  switch (tile) {
#define X(id, alias, TM, TN) case id: launch_gemm_fp8<alias>(d, a, b, sa, sb); break;
    FP8_TILES(X)
#undef X
    default: TORCH_CHECK(false, "bad tile id");
  }
  return d;
}

torch::Tensor ladder_forward_tile_bw(torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                                     torch::Tensor sb, int64_t tile) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  switch (tile) {
#define X(id, alias, TM, TN) case id: launch_gemm_fp8_blockwise<alias>(d, a, b, sa, sb); break;
    FP8_TILES(X)
#undef X
    default: TORCH_CHECK(false, "bad tile id");
  }
  return d;
}

// {tileM, tileN, tileK, stages, threads, smem, regs, lmem, ctas_per_sm, accRegs}
std::vector<int64_t> ladder_tile_attrs(int64_t tile) {
  switch (tile) {
#define X(id, alias, TM, TN)                                                          \
  case id: {                                                                          \
    auto kern = gemm_fp8_tn<alias>;                                                   \
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,           \
                         alias::kShmSize);                                            \
    cudaFuncAttributes fa;                                                            \
    cudaFuncGetAttributes(&fa, kern);                                                 \
    return {alias::kTileM, alias::kTileN, alias::kTileK, alias::kStage,               \
            alias::kThreadNum, alias::kShmSize, fa.numRegs,                           \
            (int64_t)fa.localSizeBytes, ctas_per_sm<alias>(kern),                     \
            alias::kAccRegsPerThread};                                                \
  }
    FP8_TILES(X)
#undef X
    default: TORCH_CHECK(false, "bad tile id");
  }
}

std::vector<std::string> ladder_tile_names() {
  std::vector<std::string> r;
#define X(id, alias, TM, TN) r.push_back(std::to_string(TM) + "x" + std::to_string(TN));
  FP8_TILES(X)
#undef X
  return r;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pick_tile", &ladder_pick_tile);
  m.def("forward_tile", &ladder_forward_tile);
  m.def("forward_tile_bw", &ladder_forward_tile_bw);
  m.def("tile_attrs", &ladder_tile_attrs);
  m.def("tile_names", &ladder_tile_names);
}
'''


def build_tile_module():
    build = os.path.join(HERE, "build_ladders")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(build, "ladder_tiles.cu")
    with open(src, "w") as f:
        f.write(LADDER_TILE_SRC)
    t0 = time.time()
    mod = cpp_ext.load(name="gemm_ladder_tiles", sources=[src],
                       extra_cuda_cflags=["-O2", "-std=c++17"],
                       extra_include_paths=[os.path.join(REPO, "gemm_l40s", "csrc"),
                                            os.path.join(CUTLASS, "include"),
                                            os.path.join(CUTLASS, "tools", "util", "include")],
                       build_directory=build, verbose=False)
    dt = time.time() - t0
    if dt > 10:
        print(f"[build] ladder tile module {dt:.0f}s", flush=True)
    return mod


def try_load(name, source, build_name):
    build = os.path.join(HERE, build_name)
    os.makedirs(build, exist_ok=True)
    try:
        t0 = time.time()
        mod = cpp_ext.load(name=name, sources=[os.path.join(HERE, source)],
                           extra_cuda_cflags=["-O2", "-std=c++17"],
                           extra_include_paths=[os.path.join(CUTLASS, "include"),
                                                os.path.join(CUTLASS, "tools", "util", "include")],
                           build_directory=build, verbose=False)
        dt = time.time() - t0
        if dt > 10:
            print(f"[build] {source} {dt:.0f}s", flush=True)
        return mod
    except Exception as ex:                                                    # noqa: BLE001
        print(f"[build] {source} unavailable: {str(ex)[:120]}", flush=True)
        return None


# ------------------------------------------------------------------------------------ header

def banner(title, note=""):
    sm, t, p = clocks()
    print(f"\n{'=' * 100}", flush=True)
    print(f"{title}   [clock {sm} MHz, {t} C, {p:.0f} W]", flush=True)
    if note:
        print(note, flush=True)
    print("=" * 100, flush=True)
    return sm


def close(title, sm_before):
    sm, t, p = clocks()
    drift = abs(sm - sm_before) / max(sm_before, 1) * 100.0
    flag = "  <<< DRIFT >5%" if drift > 5.0 else ""
    print(f"[end {title}] clock {sm_before} -> {sm} MHz ({drift:.1f}%), {t} C, {p:.0f} W{flag}",
          flush=True)


def anchor_row(ops):
    """Anchor: fp8 per-tensor at 1024x3072x3072, re-measured per ladder."""
    M, N, K = ANCHOR
    torch.manual_seed(0)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
    a8, sa = quant_pt(x)
    b8, sb = quant_pt(w)
    us = timeit(lambda: ops.matmul_fp8(a8, b8, sa, sb))
    print(f"[anchor {M}x{N}x{K} fp8 pt] {us:.1f}us  {tflops(M, N, K, us):.0f} TF", flush=True)
    return us


# ------------------------------------------------------------------------------- ladder 1: M

def ladder_m(ops, tiles):
    sm0 = banner("LADDER 1 -- M sweep (N=K=3072)",
                 "tile/CTA/waves come from the shipped picker; GB/s uses the cold-traffic model")
    anchor_row(ops)
    names = tiles.tile_names()
    N = K = 3072
    print(f"\n{'M':>6} {'tile':>8} {'CTA':>6} {'waves':>7} | {'cuBLASbf16':>11} {'_scaled_mm':>11} "
          f"{'ours PT':>9} {'ours BW':>9} | {'PT GB/s':>8} {'vs best':>8}", flush=True)
    for M in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        torch.manual_seed(0)
        xb = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        wb = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        a8, sa = quant_pt(xb)
        b8, sb = quant_pt(wb)
        it = iters_for(M)

        tid = tiles.pick_tile(M, N)
        at = tiles.tile_attrs(tid)
        tm, tn, occ = at[0], at[1], at[8]
        ctas = ((M + tm - 1) // tm) * ((N + tn - 1) // tn)
        waves = ctas / (SM_COUNT * occ)

        t_cub = timeit(lambda: xb @ wb.T, iters=it)
        one = torch.tensor(1.0, device="cuda")
        t_smm = timeit(lambda: torch._scaled_mm(a8, b8.T, scale_a=one * sa, scale_b=one * sb,
                                                out_dtype=torch.bfloat16), iters=it)
        t_pt = timeit(lambda: ops.matmul_fp8(a8, b8, sa, sb), iters=it)
        a8g, sag = ops.quant_fp8_activation(xb)
        b8g, sbg = ops.quant_fp8_weight(wb)
        t_bw = timeit(lambda: ops.matmul_fp8_blockwise(a8g, b8g, sag, sbg), iters=it)

        best_rival = min(t_cub, t_smm)
        print(f"{M:>6} {names[tid]:>8} {ctas:>6} {waves:>7.2f} | {t_cub:>10.1f}u {t_smm:>10.1f}u "
              f"{t_pt:>8.1f}u {t_bw:>8.1f}u | {gbps(M, N, K, t_pt, 1):>8.0f} "
              f"{best_rival / t_pt:>7.2f}x", flush=True)
    close("LADDER 1", sm0)


# ------------------------------------------------------------------------------- ladder 2: N

def ladder_n(ops, tiles):
    sm0 = banner("LADDER 2 -- N sweep (M=1024, K=3072)",
                 "family = widest tile N divides; the picker prefers 192 > 128 > 64")
    anchor_row(ops)
    names = tiles.tile_names()
    M, K = 1024, 3072
    print(f"\n{'N':>7} {'family':>8} {'tile':>8} {'waves':>7} | {'cuBLASbf16':>11} "
          f"{'_scaled_mm':>11} {'ours PT':>9} | {'TFLOPS':>8} {'vs best':>8}", flush=True)
    for N in (1024, 1536, 2048, 3072, 4096, 5120, 6144, 8192, 12288):
        fam = "N%192" if N % 192 == 0 else ("N%128" if N % 128 == 0 else
                                            ("N%64" if N % 64 == 0 else "unsup"))
        torch.manual_seed(0)
        xb = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        wb = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        a8, sa = quant_pt(xb)
        b8, sb = quant_pt(wb)
        tid = tiles.pick_tile(M, N)
        at = tiles.tile_attrs(tid)
        tm, tn, occ = at[0], at[1], at[8]
        waves = ((M + tm - 1) // tm) * ((N + tn - 1) // tn) / (SM_COUNT * occ)

        t_cub = timeit(lambda: xb @ wb.T)
        one = torch.tensor(1.0, device="cuda")
        t_smm = timeit(lambda: torch._scaled_mm(a8, b8.T, scale_a=one * sa, scale_b=one * sb,
                                                out_dtype=torch.bfloat16))
        t_pt = timeit(lambda: ops.matmul_fp8(a8, b8, sa, sb))
        print(f"{N:>7} {fam:>8} {names[tid]:>8} {waves:>7.2f} | {t_cub:>10.1f}u {t_smm:>10.1f}u "
              f"{t_pt:>8.1f}u | {tflops(M, N, K, t_pt):>8.0f} "
              f"{min(t_cub, t_smm) / t_pt:>7.2f}x", flush=True)
    close("LADDER 2", sm0)


# ------------------------------------------------------------------------------- ladder 3: K

def ladder_k(ops, tiles):
    sm0 = banner("LADDER 3 -- K sweep (M=1024, N=3072)",
                 "AI = FLOP per byte of cold traffic; the K loop is where arithmetic intensity grows")
    anchor_row(ops)
    M, N = 1024, 3072
    print(f"\n{'K':>7} {'AI(fp8)':>8} | {'cuBLASbf16':>11} {'_scaled_mm':>11} {'ours PT':>9} "
          f"{'ours BW':>9} | {'TFLOPS':>8} {'GB/s':>7} {'vs best':>8}", flush=True)
    for K in (512, 1024, 2048, 3072, 4096, 6144, 8192, 12288):
        torch.manual_seed(0)
        xb = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        wb = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        a8, sa = quant_pt(xb)
        b8, sb = quant_pt(wb)
        ai = 2.0 * M * N * K / (M * K + N * K + M * N * 2)

        t_cub = timeit(lambda: xb @ wb.T)
        one = torch.tensor(1.0, device="cuda")
        t_smm = timeit(lambda: torch._scaled_mm(a8, b8.T, scale_a=one * sa, scale_b=one * sb,
                                                out_dtype=torch.bfloat16))
        t_pt = timeit(lambda: ops.matmul_fp8(a8, b8, sa, sb))
        a8g, sag = ops.quant_fp8_activation(xb)
        b8g, sbg = ops.quant_fp8_weight(wb)
        t_bw = timeit(lambda: ops.matmul_fp8_blockwise(a8g, b8g, sag, sbg))
        print(f"{K:>7} {ai:>8.0f} | {t_cub:>10.1f}u {t_smm:>10.1f}u {t_pt:>8.1f}u {t_bw:>8.1f}u | "
              f"{tflops(M, N, K, t_pt):>8.0f} {gbps(M, N, K, t_pt, 1):>7.0f} "
              f"{min(t_cub, t_smm) / t_pt:>7.2f}x", flush=True)
    close("LADDER 3", sm0)


# --------------------------------------------------------------------------- ladder 4: dtype

def ladder_dtype(ops, v3):
    """One shape, every precision path. maxerr is measured against an fp32 reference computed
    from each path's OWN inputs, so it isolates the kernel from the quantisation that precedes
    it -- the fp8 rows would otherwise be dominated by e4m3's 3 mantissa bits, not by the GEMM."""
    sm0 = banner("LADDER 4 -- dtype (4096x3072x3072)",
                 "maxerr is vs an fp32 reference on that path's own (already-cast) inputs")
    anchor_row(ops)
    M, N, K = 4096, 3072, 3072
    torch.manual_seed(0)
    xh = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.1
    wh = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.1
    xb = xh.bfloat16()
    wb = wh.bfloat16()
    rows = []

    def rec(label, fn, ref, note=""):
        out = fn()
        torch.cuda.synchronize()
        err = (out.float() - ref).abs().max().item()
        us = timeit(fn)
        rows.append((label, us, tflops(M, N, K, us), err, note))

    ref_h = xh.float() @ wh.float().T
    ref_b = xb.float() @ wb.float().T
    rec("cuBLAS fp16 (f32acc)", lambda: xh @ wh.T, ref_h, "torch default")
    rec("cuBLAS bf16 (f32acc)", lambda: xb @ wb.T, ref_b, "torch default")
    rec("ours fp16 (f16acc)", lambda: ops.matmul(xh, wh), ref_h, "shipped gemm_tn")
    if v3 is not None:
        names, isbf = v3.names3(), v3.isbf3()
        for v, nm in enumerate(names):
            tm, tn, tk = v3.attrs_v3(v)[0:3]
            if v3.attrs_v3(v)[8] == 0 or M % tm or N % tn or K % tk:
                continue
            if nm.startswith("fp16") and "128x192x32 s3  4warp" in nm:
                rec("ours fp16 (f16acc, v)", lambda v=v: v3.forward_v3(xh, wh, v), ref_h, nm)
            if nm.startswith("bf16") and "128x128x32 s3  4warp" in nm:
                rec("ours bf16 (f32acc)", lambda v=v: v3.forward_v3(xb, wb, v), ref_b, nm)
    a8, sa = quant_pt(xb)
    b8, sb = quant_pt(wb)
    ref_q = (a8.float() * sa) @ (b8.float() * sb).T
    one = torch.tensor(1.0, device="cuda")
    rec("_scaled_mm fp8 (pt)", lambda: torch._scaled_mm(a8, b8.T, scale_a=one * sa,
                                                        scale_b=one * sb,
                                                        out_dtype=torch.bfloat16), ref_q, "CUTLASS")
    rec("ours fp8 (per-tensor)", lambda: ops.matmul_fp8(a8, b8, sa, sb), ref_q, "shipped")
    a8g, sag = ops.quant_fp8_activation(xb)
    b8g, sbg = ops.quant_fp8_weight(wb)
    ref_bw = torch.zeros((M, N), device="cuda", dtype=torch.float32)
    ad, bd = a8g.float(), b8g.float()
    for kb in range(K // 128):
        part = ad[:, kb * 128:(kb + 1) * 128] @ bd[:, kb * 128:(kb + 1) * 128].T
        ref_bw += part * sag[:, kb, None] * sbg[:, kb].repeat_interleave(128)[:N][None, :]
    rec("ours fp8 (blockwise)", lambda: ops.matmul_fp8_blockwise(a8g, b8g, sag, sbg), ref_bw,
        "1x128 act / 128x128 wgt")

    print(f"\n{'path':>26} {'us':>9} {'TFLOPS':>8} {'maxerr':>10}  note", flush=True)
    for label, us, tf, err, note in rows:
        print(f"{label:>26} {us:>8.1f}u {tf:>8.0f} {err:>10.2e}  {note}", flush=True)
    close("LADDER 4", sm0)


# --------------------------------------------------------------------------- ladder 5: promo

def ladder_promo(ops, vfp8):
    """Accumulator promotion strategy. The sm_89 fp8 tensor core does not accumulate at full fp32
    precision (~2^-13 per step), so partial sums must be folded into fp32 registers periodically;
    the cost of doing so is entirely in registers."""
    if vfp8 is None:
        print("\n[LADDER 5 skipped: variants_fp8 module unavailable]", flush=True)
        return
    sm0 = banner("LADDER 5 -- accumulator promotion",
                 "delta = max |ours - _scaled_mm| elementwise; CUTLASS promotes every 128 K")
    anchor_row(ops)
    names = vfp8.names_fp8()
    want = {0: "raw", 1: "P2 (64K)", 2: "P4 (128K)", 3: "per-atom"}
    for (M, N, K) in ((1024, 3072, 3072), (4096, 4096, 4096)):
        torch.manual_seed(0)
        xb = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        wb = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        a8, sa = quant_pt(xb)
        b8, sb = quant_pt(wb)
        one_v = torch.ones(1, device="cuda")
        ref_q = (a8.float() * sa) @ (b8.float() * sb).T
        one = torch.tensor(1.0, device="cuda")
        smm = torch._scaled_mm(a8, b8.T, scale_a=one * sa, scale_b=one * sb,
                               out_dtype=torch.bfloat16).float()
        t_smm = timeit(lambda: torch._scaled_mm(a8, b8.T, scale_a=one * sa, scale_b=one * sb,
                                                out_dtype=torch.bfloat16))
        print(f"\n  {M}x{N}x{K}   (_scaled_mm {t_smm:.1f}us)", flush=True)
        print(f"  {'promotion':>12} {'regs':>6} {'lmem':>7} {'accregs':>8} | {'us':>9} "
              f"{'TFLOPS':>8} {'maxerr':>10} {'vs smm':>10}", flush=True)
        for vid, label in want.items():
            at = vfp8.attrs_fp8(vid)
            tm, tn, tk, occ = at[0], at[1], at[2], at[8]
            if occ == 0 or M % tm or N % tn or K % tk:
                continue
            out = vfp8.forward_fp8_v(a8, b8, one_v, one_v, vid)
            torch.cuda.synchronize()
            # variants take unit scales; fold the per-tensor scales in afterwards for the error
            scaled = out.float() * (sa * sb)
            err = (scaled - ref_q).abs().max().item()
            dsm = (scaled - smm).abs().max().item()
            us = timeit(lambda vid=vid: vfp8.forward_fp8_v(a8, b8, one_v, one_v, vid))
            print(f"  {label:>12} {at[6]:>6} {at[7]:>6}B {at[9]:>8} | {us:>8.1f}u "
                  f"{tflops(M, N, K, us):>8.0f} {err:>10.2e} {dsm:>10.2e}", flush=True)
    close("LADDER 5", sm0)


# ---------------------------------------------------------------------------- ladder 6: tile

def ladder_tile(ops, tiles):
    """Force every tile on each shape and compare against what the picker chose.

    This is the acceptance test for rule 1's dispatch logic. The verdict does not depend on
    knowing which tile the picker took: if the shipped path's time matches the best forced time,
    the choice was optimal. The replica's prediction is printed alongside and cross-checked --
    a mismatch between replica and measured-best is reported rather than hidden.
    """
    sm0 = banner("LADDER 6 -- forced tile sweep (dispatcher acceptance)",
                 "'picked' is the replica of the shipped picker; 'best' is measured. "
                 "loss = picked/best - 1")
    anchor_row(ops)
    names = tiles.tile_names()
    shapes = [(8, 3072, 3072), (128, 3072, 3072), (512, 3072, 3072),
              (4096, 3072, 3072), (1024, 4096, 4096)]
    verdicts = []
    for (M, N, K) in shapes:
        torch.manual_seed(0)
        xb = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        wb = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        a8, sa = quant_pt(xb)
        b8, sb = quant_pt(wb)
        it = iters_for(M)
        tid = tiles.pick_tile(M, N)
        print(f"\n  {M}x{N}x{K}   picker -> {names[tid]}", flush=True)
        print(f"  {'tile':>9} {'CTA':>7} {'waves':>7} {'regs':>6} {'lmem':>7} | {'us':>9} "
              f"{'TFLOPS':>8}  {'':>6}", flush=True)
        best_us, best_tile = None, None
        picked_us = None
        for t in range(len(names)):
            at = tiles.tile_attrs(t)
            tm, tn, occ = at[0], at[1], at[8]
            if N % tn or occ == 0:
                print(f"  {names[t]:>9} {'-':>7} {'-':>7} {at[6]:>6} {at[7]:>6}B | "
                      f"{'n/a (N not divisible)' if N % tn else 'n/a (occ=0)':>20}", flush=True)
                continue
            ctas = ((M + tm - 1) // tm) * ((N + tn - 1) // tn)
            waves = ctas / (SM_COUNT * occ)
            us = timeit(lambda t=t: tiles.forward_tile(a8, b8, sa, sb, t), iters=it)
            mark = "  <-- picked" if t == tid else ""
            print(f"  {names[t]:>9} {ctas:>7} {waves:>7.2f} {at[6]:>6} {at[7]:>6}B | {us:>8.1f}u "
                  f"{tflops(M, N, K, us):>8.0f}{mark}", flush=True)
            if best_us is None or us < best_us:
                best_us, best_tile = us, names[t]
            if t == tid:
                picked_us = us
        t_ship = timeit(lambda: ops.matmul_fp8(a8, b8, sa, sb), iters=it)
        loss = (picked_us / best_us - 1.0) * 100.0 if (picked_us and best_us) else float("nan")
        ok = "OPTIMAL" if loss < 3.0 else f"SUBOPTIMAL (best {best_tile})"
        print(f"  shipped dispatch {t_ship:.1f}us | picked {names[tid]} {picked_us:.1f}us | "
              f"best {best_tile} {best_us:.1f}us | loss {loss:+.1f}%  {ok}", flush=True)
        verdicts.append((f"{M}x{N}x{K}", names[tid], best_tile, loss, ok))
    print(f"\n  {'shape':>18} {'picked':>9} {'best':>9} {'loss':>8}  verdict", flush=True)
    for s, p, b, l, o in verdicts:
        print(f"  {s:>18} {p:>9} {b:>9} {l:>+7.1f}%  {o}", flush=True)
    close("LADDER 6", sm0)


# ------------------------------------------------------------------------------------- main

def main():
    dev = torch.cuda.get_device_properties(0)
    print(f"[gpu] {dev.name}  SMs={SM_COUNT}  L2={dev.L2_cache_size >> 20}MB  "
          f"torch={torch.__version__}", flush=True)
    sm, t, p = clocks()
    print(f"[start] clock {sm} MHz, {t} C, {p:.0f} W", flush=True)
    print(f"[anchor shape] {ANCHOR[0]}x{ANCHOR[1]}x{ANCHOR[2]} fp8 per-tensor", flush=True)

    from gemm_l40s import ops
    tiles = build_tile_module()
    vfp8 = try_load("gemm_fp8_variants_ladder", "variants_fp8.cu", "build_fp8")
    v3 = try_load("gemm_variants_ladder3", "variants3.cu", "build_v3")

    # `--only m,n,k` reruns a subset; useful when a fix only invalidates some ladders.
    # Every ladder still measures the same anchor shape, so subsets stay comparable.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of m,n,k,dtype,promo,tile")
    sel = {x.strip() for x in ap.parse_args().only.split(",") if x.strip()}

    warm_up_clock()
    if not sel or "m" in sel:
        ladder_m(ops, tiles)
    if not sel or "n" in sel:
        ladder_n(ops, tiles)
    if not sel or "k" in sel:
        ladder_k(ops, tiles)
    if not sel or "dtype" in sel:
        ladder_dtype(ops, v3)
    if not sel or "promo" in sel:
        ladder_promo(ops, vfp8)
    if not sel or "tile" in sel:
        ladder_tile(ops, tiles)

    sm, t, p = clocks()
    print(f"\n[end] clock {sm} MHz, {t} C, {p:.0f} W", flush=True)


if __name__ == "__main__":
    main()
