// Does the per-tensor path want kTileK=128 too?
//
// The blockwise sweep showed kTileK=128 buys 1.06-1.27x there by halving the promotion count.
// Per-tensor runs the same promotion cadence (kPromoteSteps = kTileK/32) but promotes with a
// scalar rather than loaded scales, so the saving should be smaller -- how much smaller is the
// question. Wider tiles cannot reach kTileK=128 at 3 stages: smem is kStage*(M+N)*kTileK.
#include "tile_table.hpp"

#include "../gemm_l40s/csrc/gemm_fp8_tn.cuh"

namespace ptk {
using T128x192s3 = fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>;    // shipped, N%192
using T128x128s3 = fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>;    // shipped, N%128
using T64x192s5 = fp8cfg::GemmConfig<64, 192, 64, 5, 2, 4, 2, cute::bfloat16_t, 1>;
using T64x128s6 = fp8cfg::GemmConfig<64, 128, 64, 6, 2, 4, 2, cute::bfloat16_t, 1>;
using T128x128k128s3 = fp8cfg::GemmConfig<128, 128, 128, 3, 2, 4, 4>;   // 96K
using T128x128k128s2 = fp8cfg::GemmConfig<128, 128, 128, 2, 2, 4, 4>;   // 64K
using T128x192k128s2 = fp8cfg::GemmConfig<128, 192, 128, 2, 2, 4, 4>;   // 80K
using T64x128k128s3 = fp8cfg::GemmConfig<64, 128, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;   // 72K
using T64x192k128s3 = fp8cfg::GemmConfig<64, 192, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;   // 96K
// Promotion off entirely: the ceiling this optimisation is chasing. Numerically unsafe at
// large K (sm_89 fp8 MMA accumulates at ~2^-13), so it is a reference point, not a candidate.
using T128x128k128s3np = fp8cfg::GemmConfig<128, 128, 128, 3, 2, 4, 0>;
}  // namespace ptk

#define PT_TILES(X)                              \
  X(0, "128x192 s3", ptk::T128x192s3)            \
  X(1, "128x128 s3", ptk::T128x128s3)            \
  X(2, "64x192 s5", ptk::T64x192s5)              \
  X(3, "64x128 s6", ptk::T64x128s6)              \
  X(4, "128x128 K128 s3", ptk::T128x128k128s3)   \
  X(5, "128x128 K128 s2", ptk::T128x128k128s2)   \
  X(6, "128x192 K128 s2", ptk::T128x192k128s2)   \
  X(7, "64x128 K128 s3", ptk::T64x128k128s3)     \
  X(8, "64x192 K128 s3", ptk::T64x192k128s3)     \
  X(9, "128x128 K128 noprom", ptk::T128x128k128s3np)

torch::Tensor pt_forced(torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor sb,
                        int64_t v) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  switch (v) {
#define X(id, name, ...) case id: launch_gemm_fp8<__VA_ARGS__>(d, a, b, sa, sb); break;
    PT_TILES(X)
#undef X
    default: TORCH_CHECK(false, "pt_forced: no such tile ", v);
  }
  return d;
}

TILE_TABLE_NAMES(PT_TILES, pt_names)

#define _TT_KERNEL gemm_fp8_tn
TILE_TABLE_ATTRS(PT_TILES, pt_attrs)
#undef _TT_KERNEL

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pt_forced", &pt_forced);
  m.def("pt_attrs", &pt_attrs);
  m.def("pt_names", &pt_names);
}
