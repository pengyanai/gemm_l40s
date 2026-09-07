// Forced-tile blockwise sweep.
//
// The shipped picker shares one tile table with the per-tensor path, but blockwise carries a
// second fp32 accumulator fragment plus per-promotion scale loads, so its optimum need not
// coincide. Expose every tile so the choice is measured rather than assumed.
//
// Rows use escape route (b) from tile_table.hpp: each Config gets a type alias first, so no
// row carries a comma and the X-macro sees exactly 3 arguments.
#include "tile_table.hpp"

#include "../gemm_l40s/csrc/gemm_fp8_tn.cuh"

namespace bwt {
// Mirrors of the shipped tile aliases (gemm_fp8_tn.cu). Narrow tiles need kSmemLayoutCBatch=1:
// the epilogue stages C inside one pipeline stage of sA, which is kTileM*kTileK bytes in fp8,
// so halving kTileM halves the budget the bf16 C tile has to fit in.
using T128x192s3 = fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>;
using T128x128s3 = fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>;
using T64x192s5 = fp8cfg::GemmConfig<64, 192, 64, 5, 2, 4, 2, cute::bfloat16_t, 1>;
using T64x128s6 = fp8cfg::GemmConfig<64, 128, 64, 6, 2, 4, 2, cute::bfloat16_t, 1>;
using T64x64s8 = fp8cfg::GemmConfig<64, 64, 64, 8, 2, 2, 2>;
using T32x64s8 = fp8cfg::GemmConfig<32, 64, 64, 8, 2, 2, 2, cute::bfloat16_t, 1>;
// Stage variants: blockwise spills at 128x192, so trade pipeline depth for registers.
// smem = kStage*(kTileM+kTileN)*kTileK bytes must stay under the 99KB sm_89 dynamic cap.
using T128x192s4 = fp8cfg::GemmConfig<128, 192, 64, 4, 2, 4, 2>;
using T128x128s4 = fp8cfg::GemmConfig<128, 128, 64, 4, 2, 4, 2>;
using T128x128s5 = fp8cfg::GemmConfig<128, 128, 64, 5, 2, 4, 2>;
using T128x128s2 = fp8cfg::GemmConfig<128, 128, 64, 2, 2, 4, 2>;
}  // namespace bwt

#define BW_TILES(X)                        \
  X(0, "128x192 s3", bwt::T128x192s3)      \
  X(1, "128x192 s4", bwt::T128x192s4)      \
  X(2, "128x128 s2", bwt::T128x128s2)      \
  X(3, "128x128 s3", bwt::T128x128s3)      \
  X(4, "128x128 s4", bwt::T128x128s4)      \
  X(5, "128x128 s5", bwt::T128x128s5)      \
  X(6, "64x192 s5", bwt::T64x192s5)        \
  X(7, "64x128 s6", bwt::T64x128s6)        \
  X(8, "64x64 s8", bwt::T64x64s8)          \
  X(9, "32x64 s8", bwt::T32x64s8)

torch::Tensor bw_forced(torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor sb,
                        int64_t v) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  switch (v) {
#define X(id, name, ...) \
  case id: launch_gemm_fp8_blockwise<__VA_ARGS__>(d, a, b, sa, sb); break;
    BW_TILES(X)
#undef X
    default: TORCH_CHECK(false, "bw_forced: no such tile ", v);
  }
  return d;
}

TILE_TABLE_NAMES(BW_TILES, bw_names)

#define _TT_KERNEL gemm_fp8_blockwise_tn
TILE_TABLE_ATTRS(BW_TILES, bw_attrs)
#undef _TT_KERNEL

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bw_forced", &bw_forced);
  m.def("bw_attrs", &bw_attrs);
  m.def("bw_names", &bw_names);
}
