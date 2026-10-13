#include <cmath>
#include <optional>
#include <vector>

#include "fp8_tiles.hpp"

namespace {

int sm_count() {
  static thread_local std::vector<int> sm_by_device;
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  if (sm_by_device.size() <= size_t(device)) sm_by_device.resize(device + 1, 0);
  if (sm_by_device[device] == 0) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_by_device[device], cudaDevAttrMultiProcessorCount, device));
  }
  return sm_by_device[device];
}

constexpr double kBytePrice = 50.0;
constexpr double kPromoBias = 28.0;

double tile_cost(int m, int n, int tm, int tn, int tk, int sm, bool blockwise) {
  const double ctas = double((m + tm - 1) / tm) * double((n + tn - 1) / tn);
  const double rounds = std::ceil(ctas / double(sm));
  const double per_cta = double(tm) * double(tn) + double(tm + tn) * kBytePrice;
  const double promo = blockwise ? (double(tk) + kPromoBias) / double(tk) : 1.0;
  return rounds * per_cta * promo;
}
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
torch::Tensor resolve_out(const std::optional<torch::Tensor> &out, const torch::Tensor &a,
                          const torch::Tensor &b) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "A and B must be rank 2");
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
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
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
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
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
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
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
                                               torch::Tensor expert_ids, int64_t block_m,
                                               std::optional<torch::Tensor> act_out,
                                               std::optional<torch::Tensor> scale_out) {
  check_fp8_inputs(a, b, scale_a, scale_b, true);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_routing(sorted_token_ids, expert_ids, a);
  const int64_t p = sorted_token_ids.size(0), n = b.size(1);
  int best = -1;
  const int sm = sm_count();
  double best_cost = 0.0;
#define X(id, alias, TM, TN)                                                             \
  if ((TM) == block_m && n % (TN) == 0) {                                                                    \
    const double c = tile_cost(static_cast<int>(p), static_cast<int>(n), TM, TN,          \
                               alias::kTileK, sm, true);                                 \
    if (best < 0 || c < best_cost) {                                                      \
      best = (id);                                                                        \
      best_cost = c;                                                                      \
    }                                                                                     \
  }
  FP8_ACT_TILES(X)
#undef X
  TORCH_CHECK(best >= 0, "gemm_fp8_moe_act: no 128-wide tile with block_m=", block_m,
              " divides N=", n);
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
std::vector<torch::Tensor> forward_fp8_swiglu_act(torch::Tensor a, torch::Tensor b,
                                                  torch::Tensor scale_a, torch::Tensor scale_b,
                                                  std::optional<torch::Tensor> act_out,
                                                  std::optional<torch::Tensor> scale_out) {
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
  const int m = static_cast<int>(a.size(0));
  const int n_full = static_cast<int>(b.size(0));  // B = [2F, K]
  const int n = n_full / 2;                        // output F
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
  FP8_SWIGLU_TILES(X)
#undef X
  TORCH_CHECK(best >= 0, "gemm_fp8_swiglu_act: no tile divides F=", n,
              " (B is the fused [2F, K] projection, 2F=", n_full, ")");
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
torch::Tensor forward_fp8_moe(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                              torch::Tensor scale_b, torch::Tensor sorted_token_ids,
                              torch::Tensor expert_ids, int64_t block_m,
                              std::optional<torch::Tensor> out) {
  check_fp8_inputs(a, b, scale_a, scale_b, true);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_routing(sorted_token_ids, expert_ids, a);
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
std::vector<int64_t> fp8_moe_block_sizes() {
  std::vector<int64_t> r;
#define X(id, alias, TM, TN) r.push_back(TM); r.push_back(TN);
  FP8_BW_TILES(X)
#undef X
  return r;
}
