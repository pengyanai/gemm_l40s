#include <cmath>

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

// id, alias, kTileM, kTileN -- ordered widest-first; the picker only leaves a wider tile for a
// materially better one, so this order encodes "prefer the least redundant work".
#define FP8_TILES(X)                     \
  X(0, Fp8Tile128x192, 128, 192)         \
  X(1, Fp8Tile128x128, 128, 128)         \
  X(2, Fp8Tile64x192, 64, 192)           \
  X(3, Fp8Tile64x128, 64, 128)           \
  X(4, Fp8Tile64x64, 64, 64)             \
  X(5, Fp8Tile32x64, 32, 64)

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

template <bool Blockwise>
int pick_tile(int m, int n) {
  int best = -1;
  double best_eff = -1.0;
  const int sm = sm_count();
#define X(id, alias, TM, TN)                                                       \
  if ((n) % (TN) == 0) {                                                           \
    int occ;                                                                       \
    if constexpr (Blockwise) {                                                     \
      occ = ctas_per_sm<alias>(gemm_fp8_blockwise_tn<alias>);                       \
    } else {                                                                       \
      occ = ctas_per_sm<alias>(gemm_fp8_tn<alias>);                                 \
    }                                                                              \
    const double eff = wave_efficiency(m, n, TM, TN, occ, sm);                      \
    if (best < 0 ||                                                                 \
        (best_eff < kUnderfilled && eff > best_eff * kTradeMargin)) {                \
      best = (id);                                                                  \
      best_eff = eff;                                                               \
    }                                                                              \
    if (best_eff >= kUnderfilled) return best;   /* nothing narrower can win now */  \
  }
  FP8_TILES(X)
#undef X
  return best;
}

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
  switch (pick_tile<false>(m, n)) {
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
  switch (pick_tile<true>(m, n)) {
#define X(id, alias, TM, TN) \
  case id:                   \
    launch_gemm_fp8_blockwise<alias>(d, a, b, scale_a, scale_b); \
    break;
    FP8_TILES(X)
#undef X
    default:
      reject_n(n);
  }
  return d;
}
