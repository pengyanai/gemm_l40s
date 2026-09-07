#include <cmath>
#include <vector>

#include "gemm_fp8_tn.cuh"

// Tile menu. All six pass the config's static asserts (MMA footprint, G2S row tiler, epilogue
// thread layout, C-staging fits one A stage); kAccRegsPerThread stays <= 192, the largest value
// measured not to spill (docs/DESIGN_RULES.md rule 2 -- fp8 promotion holds two fp32 fragments).
//
//   tile      warps  stages  threads  acc regs  smem AB   role
//   128x192   (2,4)    3       256      192      60 KB    large-M fast path (49.2us @1024x3072x3072)
//   128x128   (2,4)    3       256      128      48 KB    large-M, N%128 family (4096/8192/...)
//    64x192   (2,4)    5       256       96      80 KB    small-M: half the M tile, deeper pipe
//    64x128   (2,4)    6       256       64      72 KB    small-M, N%128
//    64x64    (2,2)    8       128       64      64 KB    tiny-M: 3x the CTAs of a 192-wide tile
//    32x64    (2,2)    8       128       32      48 KB    tiny-M, fits 2 CTAs/SM
//
// Small tiles exist for occupancy, not for arithmetic: at M=128, N=3072 the 128x192 tile only
// launches 16 CTAs onto 142 SMs (rule 1: 0.11 waves), so most of the machine idles and the
// kernel reaches nowhere near the ~12us bandwidth floor. Shrinking the tile multiplies the CTA
// count; the extra A/B re-reads it costs are served by the 96 MB L2 (both operands fit), so the
// HBM traffic that sets the floor is unchanged.
using Fp8Tile128x192 = fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>;
using Fp8Tile128x128 = fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>;
using Fp8Tile64x192 = fp8cfg::GemmConfig<64, 192, 64, 5, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x128 = fp8cfg::GemmConfig<64, 128, 64, 6, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x64 = fp8cfg::GemmConfig<64, 64, 64, 8, 2, 2, 2>;
using Fp8Tile32x64 = fp8cfg::GemmConfig<32, 64, 64, 8, 2, 2, 2, cute::bfloat16_t, 1>;

// Blockwise wants the same geometry but a different kTileK.
//
// Scales are per-128-K group and blockwise already requires K%128==0, so at kTileK=64 the
// mainloop promotes TWICE per scale block with the SAME scale -- and acc1*s + acc2*s equals
// (acc1+acc2)*s, so the second promotion is arithmetically redundant. Each promotion costs two
// __ldg plus an fmaf per accumulator element, which is ~384 scalar instructions against the 48
// MMA instructions of a k-tile; measured, that is 28% of runtime at kTileK=64.
//
// kTileK=128 (with kPromoteSteps = kTileK/32 = 4, what the blockwise static_assert demands)
// makes one k-tile exactly one scale block and halves the promotion count: the overhead drops
// 28% -> 8% and the path gains 1.11-1.42x end-to-end (bench/data/blockwise_*_ktilek128.log).
// Accumulation depth doubles, but the measured relative error moves 1.41e-3 -> 1.42e-3: fp8
// quantisation dominates, not accumulation.
//
// Two entries deliberately stay at kTileK=64:
//   128x192 -- at kTileK=128 it cannot fit 3 stages (120KB > the 99KB cap) and spills 56B; the
//              k64 tile's 0.90-wave fit at N=3072 beats the promotion saving (64.4 vs 70.1us).
// The per-tensor path keeps the whole k64 table: its promotion carries no scale loads, so
// turning promotion off entirely is worth ~0 there (369.5 vs 368.3us, bench/data/
// pertensor_ktilek128.log) and kTileK=128 is a wash or a loss below M=4096.
//
// Stage counts are re-derived rather than carried over, because kTileK=128 doubles smem per
// stage. Occupancy for the 256-thread tiles is register-bound at 1 CTA/SM regardless; the
// 128-thread 64x64 and 32x64 keep 2 CTAs/SM only at 48KB, hence s3 and s4.
using Fp8BwTile128x192 = Fp8Tile128x192;                                                  // k64
using Fp8BwTile128x128 = fp8cfg::GemmConfig<128, 128, 128, 2, 2, 4, 4>;                   // 64 KB
using Fp8BwTile64x192 = fp8cfg::GemmConfig<64, 192, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;   // 96 KB
using Fp8BwTile64x128 = fp8cfg::GemmConfig<64, 128, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;   // 72 KB
using Fp8BwTile64x64 = fp8cfg::GemmConfig<64, 64, 128, 3, 2, 2, 4>;                       // 48 KB
using Fp8BwTile32x64 = fp8cfg::GemmConfig<32, 64, 128, 4, 2, 2, 4, cute::bfloat16_t, 1>;  // 48 KB

// id, alias, kTileM, kTileN -- ordered widest-first; the picker only leaves a wider tile for a
// materially better one, so this order encodes "prefer the least redundant work".
#define FP8_TILES(X)                     \
  X(0, Fp8Tile128x192, 128, 192)         \
  X(1, Fp8Tile128x128, 128, 128)         \
  X(2, Fp8Tile64x192, 64, 192)           \
  X(3, Fp8Tile64x128, 64, 128)           \
  X(4, Fp8Tile64x64, 64, 64)             \
  X(5, Fp8Tile32x64, 32, 64)

#define FP8_BW_TILES(X)                    \
  X(0, Fp8BwTile128x192, 128, 192)         \
  X(1, Fp8BwTile128x128, 128, 128)         \
  X(2, Fp8BwTile64x192, 64, 192)           \
  X(3, Fp8BwTile64x128, 64, 128)           \
  X(4, Fp8BwTile64x64, 64, 64)             \
  X(5, Fp8BwTile32x64, 32, 64)

namespace {

// Single-GPU cache. This repo targets one L40S; a multi-device process would need per-device
// caching (the values would otherwise be taken from whichever device ran first).
int sm_count() {
  static const int v = [] {
    int dev = 0, sm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm > 0 ? sm : 1;
  }();
  return v;
}

// Occupancy is a property of (config, kernel), and both are template parameters here, so the
// static is per-instantiation and the driver query happens once per kernel per process.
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

// Rule 1: waves = CTAs / (SMs * CTAs-per-SM). waves/ceil(waves) is the fraction of the launched
// capacity that does useful work -- it penalises both an idle machine (waves < 1) and a ragged
// tail (waves just over an integer), which is exactly the pair of failure modes small M hits.
double wave_efficiency(int m, int n, int tm, int tn, int occ, int sm) {
  const double ctas = double((m + tm - 1) / tm) * double((n + tn - 1) / tn);
  const double waves = ctas / (double(sm) * double(occ));
  return waves / std::ceil(waves);
}

// A narrow tile is a remedy for an idle machine, not a general optimisation: once the launch
// already fills the GPU several times over, every tile's tail loss is negligible and the only
// remaining difference is arithmetic intensity, which the widest tile wins. So: start from the
// widest divisible tile and only trade down while the machine is measurably underfilled.
//
// Without kUnderfilled the metric inverts at large M -- at M=4096 every tile scores ~0.98 and a
// 64x64 tile would edge out 128x192 on rounding alone, while doing 3x the A and 2x the B
// re-reads (128x192 is the measured best there at 204us).
//
// best_eff only ever grows, and a candidate is only adopted while best_eff < kUnderfilled, so
// once the bar is cleared no later tile can win -- the loop returns early. That keeps the
// large-M path (which takes the very first candidate) down to a single occupancy lookup;
// dispatch overhead is ~2us and shows up at small M, where the kernel itself is only ~15us.
constexpr double kUnderfilled = 0.85;   // below this the SMs are idling; trading down can pay
constexpr double kTradeMargin = 1.15;   // and the narrower tile must be clearly better

// The two paths now carry different tables, so the picker is generated once per table. The
// kernel is a template *name* and a macro parameter cannot carry one through a nested
// expansion, so it is passed in _PICK_KERNEL (same convention as bench/tile_table.hpp).
#define _PICK_ROW(id, alias, TM, TN)                                               \
  if ((n) % (TN) == 0) {                                                           \
    const int occ = ctas_per_sm<alias>(_PICK_KERNEL<alias>);                       \
    const double eff = wave_efficiency(m, n, TM, TN, occ, sm);                     \
    if (best < 0 || (best_eff < kUnderfilled && eff > best_eff * kTradeMargin)) {   \
      best = (id);                                                                 \
      best_eff = eff;                                                              \
    }                                                                              \
    if (best_eff >= kUnderfilled) return best;  /* nothing narrower can win now */  \
  }

#define DEFINE_PICKER(FN, TABLE)  \
  int FN(int m, int n) {          \
    int best = -1;                \
    double best_eff = -1.0;       \
    const int sm = sm_count();    \
    TABLE(_PICK_ROW)              \
    return best;                  \
  }

#define _PICK_KERNEL gemm_fp8_tn
DEFINE_PICKER(pick_tile_pt, FP8_TILES)
#undef _PICK_KERNEL

#define _PICK_KERNEL gemm_fp8_blockwise_tn
DEFINE_PICKER(pick_tile_bw, FP8_BW_TILES)
#undef _PICK_KERNEL

#undef DEFINE_PICKER
#undef _PICK_ROW

[[noreturn]] void reject_n(int64_t n) {
  TORCH_CHECK(false, "gemm_fp8: N=", n, " must be a multiple of 64 (192 and 128 are the fast "
              "paths; M is unconstrained and K must be a multiple of 64)");
  __builtin_unreachable();
}

}  // namespace

torch::Tensor forward_fp8(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                          torch::Tensor scale_b) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  const int m = static_cast<int>(a.size(0)), n = static_cast<int>(b.size(0));
  switch (pick_tile_pt(m, n)) {
#define X(id, alias, TM, TN) \
  case id:                   \
    launch_gemm_fp8<alias>(d, a, b, scale_a, scale_b); \
    break;
    FP8_TILES(X)
#undef X
    default:
      reject_n(n);
  }
  return d;
}

torch::Tensor forward_fp8_blockwise(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                                    torch::Tensor scale_b) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  const int m = static_cast<int>(a.size(0)), n = static_cast<int>(b.size(0));
  switch (pick_tile_bw(m, n)) {
#define X(id, alias, TM, TN) \
  case id:                   \
    launch_gemm_fp8_blockwise<alias>(d, a, b, scale_a, scale_b); \
    break;
    FP8_BW_TILES(X)
#undef X
    default:
      reject_n(n);
  }
  return d;
}

// Which tile would dispatch choose? The choice is a deterministic integer, so exposing it lets
// tests pin the dispatch table directly instead of inferring it from timings -- an inference
// that does not survive the 4-15% run-to-run drift between benchmark rounds.
// Returns {id, kTileM, kTileN, kTileK, kStage}.
std::vector<int64_t> fp8_tile_choice(int64_t m, int64_t n, bool blockwise) {
  const int mm = static_cast<int>(m), nn = static_cast<int>(n);
  const int id = blockwise ? pick_tile_bw(mm, nn) : pick_tile_pt(mm, nn);
  if (id < 0) reject_n(nn);
#define X(i, alias, TM, TN) \
  case i: return {i, TM, TN, alias::kTileK, alias::kStage};
  if (blockwise) {
    switch (id) { FP8_BW_TILES(X) default: break; }
  } else {
    switch (id) { FP8_TILES(X) default: break; }
  }
#undef X
  reject_n(nn);
}
