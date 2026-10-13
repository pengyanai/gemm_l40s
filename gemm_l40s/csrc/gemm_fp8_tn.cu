#include <cmath>
#include <optional>
#include <vector>

#include "fp8_tiles.hpp"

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

// Estimated cost of running (m, n) on a given tile. Lower wins; the picker is an argmin.
//
//   time ~ (sequential CTA rounds) x (cost of one CTA)
//
//   rounds    = ceil(CTAs / SMs). Deliberately NOT SMs x occupancy: two co-resident CTAs share
//               the SM's tensor cores, so occupancy hides latency but does not multiply
//               throughput. Dividing by it is what broke the previous score -- at M=16 a
//               2-CTA/SM tile launches exactly twice the CTAs, the division cancelled that, so
//               every narrow tile tied with 128x128 and "widest wins" kept the worst candidate
//               (measured 4.68x off the best tile).
//   per CTA   = tm*tn (MACs, tensor-core bound) + (tm+tn)*kBytePrice (the operand bytes it has
//               to read). K is common to every candidate at a given shape, so it cancels out.
//   blockwise = x (kTileK + kPromoBias)/kTileK. Promotion runs once per k-tile and costs two
//               scale __ldg per accumulator element, so its share of a CTA goes as 1/kTileK.
//               Per-tensor gets no such factor: promotion without scale loads is free there
//               (369.5 vs 368.3us with it switched off, bench/data/pertensor_ktilek128.log).
//
// kBytePrice is the machine balance in MACs per operand byte; 50 corresponds to ~3.7 TB/s of L2
// read against the fp8 tensor-core rate, the right order for Ada. kPromoBias is not fitted --
// it is what the measured blockwise overheads (+31% at kTileK=64, +11% at 128) imply:
// (1+g/64)/(1+g/128) = 1.31/1.11 gives g = 28.
//
// Constants chosen on the K=4096 half of bench/data/grid_sweep.csv (96 shapes per path) and
// checked against the K=8192 half they never saw. Worst-case regret against the measured best
// tile: blockwise 4.03x -> 1.09x fitted, 4.68x -> 1.24x held out; per-tensor 1.50x -> 1.06x and
// 1.51x -> 1.19x. Both constants sit mid-plateau, so the choice is not on a knife edge.
constexpr double kBytePrice = 50.0;   // MACs per byte of operand traffic
constexpr double kPromoBias = 28.0;   // blockwise promotion, in kTileK units

double tile_cost(int m, int n, int tm, int tn, int tk, int sm, bool blockwise) {
  const double ctas = double((m + tm - 1) / tm) * double((n + tn - 1) / tn);
  const double rounds = std::ceil(ctas / double(sm));
  const double per_cta = double(tm) * double(tn) + double(tm + tn) * kBytePrice;
  const double promo = blockwise ? (double(tk) + kPromoBias) / double(tk) : 1.0;
  return rounds * per_cta * promo;
}

// One picker per table. Strict < keeps the earlier row on a tie, and the tables are ordered
// widest-first, so equal-cost candidates resolve to the least redundant work.
#define _PICK_ROW(id, alias, TM, TN)                                                    \
  if ((n) % (TN) == 0) {                                                                \
    const double c = tile_cost(m, n, TM, TN, alias::kTileK, sm, _PICK_BLOCKWISE);        \
    if (best < 0 || c < best_cost) {                                                    \
      best = (id);                                                                      \
      best_cost = c;                                                                    \
    }                                                                                   \
  }

#define DEFINE_PICKER(FN, TABLE)   \
  int FN(int m, int n) {           \
    int best = -1;                 \
    double best_cost = 0.0;        \
    const int sm = sm_count();     \
    TABLE(_PICK_ROW)               \
    return best;                   \
  }

#define _PICK_BLOCKWISE false
DEFINE_PICKER(pick_tile_pt, FP8_TILES)
#undef _PICK_BLOCKWISE

#define _PICK_BLOCKWISE true
DEFINE_PICKER(pick_tile_bw, FP8_BW_TILES)
#undef _PICK_BLOCKWISE

#undef DEFINE_PICKER
#undef _PICK_ROW

[[noreturn]] void reject_n(int64_t n) {
  TORCH_CHECK(false, "gemm_fp8: N=", n, " must be a multiple of 64 (192 and 128 are the fast "
              "paths; M is unconstrained and K must be a multiple of 64)");
  __builtin_unreachable();
}

}  // namespace

// Output buffer for the entry points below.
//
// An `out` a caller owns is what makes these ops usable inside a CUDA graph and inside vLLM:
// capture needs the address fixed across replays, and allocating here would either pull the
// caching allocator into the graph's private pool or hand back a fresh pointer each call.
// It also removes the allocation from the measured path -- at decode shapes the whole eager
// call is ~18us of which only 3-8us is GPU work (bench/data/graph_vs_eager.log).
torch::Tensor resolve_out(const std::optional<torch::Tensor> &out, const torch::Tensor &a,
                          const torch::Tensor &b) {
  const auto m = a.size(0), n = b.size(0);
  if (!out.has_value()) {
    return torch::empty({m, n}, a.options().dtype(torch::kBFloat16));
  }
  const torch::Tensor &d = *out;
  TORCH_CHECK(d.scalar_type() == at::kBFloat16 && d.is_cuda() && d.is_contiguous(),
              "out must be a contiguous bf16 CUDA tensor, got ", d.scalar_type(), " on ",
              d.device());
  TORCH_CHECK(d.dim() == 2 && d.size(0) == m && d.size(1) == n,
              "out must be (", m, ",", n, "), got ", d.sizes());
  return d;
}

torch::Tensor forward_fp8(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                          torch::Tensor scale_b,
                          std::optional<torch::Tensor> out) {
  auto d = resolve_out(out, a, b);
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
                                    torch::Tensor scale_b,
                                    std::optional<torch::Tensor> out) {
  auto d = resolve_out(out, a, b);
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

std::vector<torch::Tensor> forward_fp8_act(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                                           torch::Tensor scale_b,
                                           std::optional<torch::Tensor> act_out,
                                           std::optional<torch::Tensor> scale_out) {
  const int m = static_cast<int>(a.size(0)), n = static_cast<int>(b.size(0));
  int best = -1;
  const int sm = sm_count();
  double best_cost = 0.0;
#define X(id, alias, TM, TN)                                                             \
  if (n % (TN) == 0) {                                                                    \
    const double c = tile_cost(m, n, TM, TN, alias::kTileK, sm, true);                    \
    if (best < 0 || c < best_cost) {                                                      \
      best = (id);                                                                        \
      best_cost = c;                                                                      \
    }                                                                                     \
  }
  FP8_ACT_TILES(X)
#undef X
  TORCH_CHECK(best >= 0, "gemm_fp8_act: no 128-wide tile divides N=", n,
              " (B2 needs N%128==0); got ", n);
  // caller-owned output buffers (CUDA-graph friendly): fixed addresses, no allocation per call.
  auto act = act_out.has_value()
                 ? *act_out
                 : torch::empty({m, n}, a.options().dtype(torch::kFloat8_e4m3fn));
  auto act_scale = scale_out.has_value()
                       ? *scale_out
                       : torch::empty({m, n / 128}, a.options().dtype(torch::kFloat));
  switch (best) {
#define X(id, alias, TM, TN)                                                             \
  case id:                                                                               \
    launch_gemm_fp8_act<alias>(act, act_scale, a, b, scale_a, scale_b);                  \
    break;
    FP8_ACT_TILES(X)
#undef X
    default:
      reject_n(n);
  }
  return {act, act_scale};
}

std::vector<torch::Tensor> forward_fp8_moe_act(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                                               torch::Tensor scale_b, torch::Tensor sorted_token_ids,
                                               torch::Tensor expert_ids,
                                               std::optional<torch::Tensor> act_out,
                                               std::optional<torch::Tensor> scale_out) {
  const int64_t p = sorted_token_ids.size(0), n = b.size(1);
  int best = -1;
  const int sm = sm_count();
  double best_cost = 0.0;
#define X(id, alias, TM, TN)                                                             \
  if (n % (TN) == 0) {                                                                    \
    const double c = tile_cost(static_cast<int>(p), static_cast<int>(n), TM, TN,          \
                               alias::kTileK, sm, true);                                 \
    if (best < 0 || c < best_cost) {                                                      \
      best = (id);                                                                        \
      best_cost = c;                                                                      \
    }                                                                                     \
  }
  FP8_ACT_TILES(X)
#undef X
  TORCH_CHECK(best >= 0, "gemm_fp8_moe_act: no 128-wide tile divides N=", n,
              " (B2 needs N%128==0); got ", n);
  auto act = act_out.has_value()
                 ? *act_out
                 : torch::empty({p, n}, a.options().dtype(torch::kFloat8_e4m3fn));
  auto act_scale = scale_out.has_value()
                       ? *scale_out
                       : torch::empty({p, n / 128}, a.options().dtype(torch::kFloat));
  switch (best) {
#define X(id, alias, TM, TN)                                                             \
  case id:                                                                               \
    launch_gemm_fp8_moe_act<alias>(act, act_scale, a, b, scale_a, scale_b,               \
                                   sorted_token_ids, expert_ids);                        \
    break;
    FP8_ACT_TILES(X)
#undef X
    default:
      reject_n(n);
  }
  return {act, act_scale};
}

// ---- B2 + SwiGLU fused entry: w1 = [2F, K] gate_up projection, output (M, F) fp8 activation ----
std::vector<torch::Tensor> forward_fp8_swiglu_act(torch::Tensor a, torch::Tensor b,
                                                  torch::Tensor scale_a, torch::Tensor scale_b,
                                                  std::optional<torch::Tensor> act_out,
                                                  std::optional<torch::Tensor> scale_out) {
  const int m = static_cast<int>(a.size(0));
  const int n_full = static_cast<int>(b.size(0));  // B = [2F, K]
  const int n = n_full / 2;                        // output F
  int best = -1;
  const int sm = sm_count();
  double best_cost = 0.0;
#define X(id, alias, TM, TN)                                                             \
  if (n_full % (TN) == 0) {                                                               \
    const double c = tile_cost(m, n, TM, TN, alias::kTileK, sm, true);                    \
    if (best < 0 || c < best_cost) {                                                      \
      best = (id);                                                                        \
      best_cost = c;                                                                      \
    }                                                                                     \
  }
  FP8_SWIGLU_TILES(X)
#undef X
  TORCH_CHECK(best >= 0, "gemm_fp8_swiglu_act: no tile divides 2F=", n_full,
              " (need F%", 128, "==0)");
  auto act = act_out.has_value() ? *act_out
                                 : torch::empty({m, n}, a.options().dtype(torch::kFloat8_e4m3fn));
  auto act_scale = scale_out.has_value()
                       ? *scale_out
                       : torch::empty({m, n / 128}, a.options().dtype(torch::kFloat));
  switch (best) {
#define X(id, alias, TM, TN)                                                             \
  case id:                                                                               \
    launch_gemm_fp8_swiglu_act<alias>(act, act_scale, a, b, scale_a, scale_b);           \
    break;
    FP8_SWIGLU_TILES(X)
#undef X
    default:
      reject_n(n);
  }
  return {act, act_scale};
}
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

// Grouped (MoE) entry point.
//
// The tile is not the cost model's choice here: moe_align_block_size pads each expert's run up
// to a fixed block, and that block IS kTileM. The caller therefore names block_m and the only
// freedom left is kTileN, chosen among the tiles of that height by the same cost model.
torch::Tensor forward_fp8_moe(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                              torch::Tensor scale_b, torch::Tensor sorted_token_ids,
                              torch::Tensor expert_ids, int64_t block_m,
                              std::optional<torch::Tensor> out) {
  const int64_t p = sorted_token_ids.size(0), n = b.size(1);
  torch::Tensor d;
  if (out.has_value()) {
    d = *out;
    TORCH_CHECK(d.scalar_type() == at::kBFloat16 && d.is_cuda() && d.is_contiguous() &&
                d.dim() == 2 && d.size(0) == p && d.size(1) == n,
                "out must be a contiguous bf16 (", p, ",", n, ") tensor, got ", d.sizes());
  } else {
    d = torch::empty({p, n}, a.options().dtype(torch::kBFloat16));
  }
  const int sm = sm_count();
  int best = -1;
  double best_cost = 0.0;
#define X(id, alias, TM, TN)                                                             \
  if ((TM) == block_m && n % (TN) == 0) {                                                \
    const double c = tile_cost(static_cast<int>(block_m), static_cast<int>(n), TM, TN,    \
                               alias::kTileK, sm, true);                                 \
    if (best < 0 || c < best_cost) {                                                     \
      best = (id);                                                                       \
      best_cost = c;                                                                     \
    }                                                                                    \
  }
  FP8_BW_TILES(X)
#undef X
  TORCH_CHECK(best >= 0, "no fp8 MoE tile with block size ", block_m, " divides N=", n,
              "; call fp8_moe_block_sizes() for the usable pairs");
  switch (best) {
#define X(id, alias, TM, TN)                                                             \
  case id:                                                                               \
    launch_gemm_fp8_moe<alias>(d, a, b, scale_a, scale_b, sorted_token_ids, expert_ids);  \
    break;
    FP8_BW_TILES(X)
#undef X
    default:
      break;
  }
  return d;
}

// (block_m, kTileN) pairs the grouped path can serve, so the caller can pick an alignment.
std::vector<int64_t> fp8_moe_block_sizes() {
  std::vector<int64_t> r;
#define X(id, alias, TM, TN) r.push_back(TM); r.push_back(TN);
  FP8_BW_TILES(X)
#undef X
  return r;
}
