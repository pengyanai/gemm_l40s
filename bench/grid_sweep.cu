// Forced-tile sweep over an M x N grid, for both fp8 paths.
//
// Purpose: the dispatcher scores candidates with wave_efficiency, and that score is wrong when
// the launch is underfilled and the tile has occupancy > 1 -- it divides CTAs by (SM * occ),
// so a tile that keeps 2 CTAs/SM scores WORSE even though 128 CTAs cover 128 SMs either way.
// Fixing the score needs the ground truth it should reproduce: for every (M, N), which of the
// shipped tiles is actually fastest.
//
// The tile menus come from the shipped header, so this measures what dispatch can actually
// choose rather than a copy that can drift.
#include "tile_table.hpp"

#include "../gemm_l40s/csrc/fp8_tiles.hpp"

// Output is preallocated by the caller: at 8192x8192 the bf16 result is 128 MB, and allocating
// it inside the timed region would measure the caching allocator, not the tile.
torch::Tensor pt_forced(torch::Tensor d, torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                        torch::Tensor sb, int64_t v) {
  switch (v) {
#define X(id, alias, TM, TN) case id: launch_gemm_fp8<alias>(d, a, b, sa, sb); break;
    FP8_TILES(X)
#undef X
    default: TORCH_CHECK(false, "pt_forced: no such tile ", v);
  }
  return d;
}

torch::Tensor bw_forced(torch::Tensor d, torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                        torch::Tensor sb, int64_t v) {
  switch (v) {
#define X(id, alias, TM, TN) case id: launch_gemm_fp8_blockwise<alias>(d, a, b, sa, sb); break;
    FP8_BW_TILES(X)
#undef X
    default: TORCH_CHECK(false, "bw_forced: no such tile ", v);
  }
  return d;
}

// The shipped tables put the Config second (id, alias, TM, TN), not last, so they do not fit
// tile_table.hpp's row convention -- routing them through it would need more plumbing than the
// eight lines below. The reusable half, base_attrs, is still used directly.
#define DEFINE_QUERIES(SUFFIX, TABLE)                                                  \
  std::vector<std::string> SUFFIX##_names() {                                          \
    std::vector<std::string> r;                                                        \
    TABLE(_ROW_NAME)                                                                   \
    return r;                                                                          \
  }                                                                                    \
  std::vector<int64_t> SUFFIX##_attrs(int64_t v) {                                     \
    switch (v) { TABLE(_ROW_ATTR) default: break; }                                    \
    TORCH_CHECK(false, #SUFFIX "_attrs: no such tile ", v);                            \
  }

#define _ROW_NAME(id, alias, TM, TN) r.push_back(#TM "x" #TN);

#define _ROW_ATTR(id, alias, TM, TN) \
  case id: return tiletable::base_attrs<alias>(_QUERY_KERNEL<alias>);

#define _QUERY_KERNEL gemm_fp8_tn
DEFINE_QUERIES(pt, FP8_TILES)
#undef _QUERY_KERNEL

#define _QUERY_KERNEL gemm_fp8_blockwise_tn
DEFINE_QUERIES(bw, FP8_BW_TILES)
#undef _QUERY_KERNEL

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pt_forced", &pt_forced);
  m.def("bw_forced", &bw_forced);
  m.def("pt_attrs", &pt_attrs);
  m.def("bw_attrs", &bw_attrs);
  m.def("pt_names", &pt_names);
  m.def("bw_names", &bw_names);
}
