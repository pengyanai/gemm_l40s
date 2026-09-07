// Does making M the fast grid axis pay, and only where the premise says it should?
//
// docs/APPENDIX_PITFALLS.md #1 records that L2 rasterisation buys nothing on this card, with a
// stated premise: the 96 MB L2 holds all of B. An lm_head-sized N violates it (B = 311 MB), and
// there the default N-fast grid re-reads all of B once per M row. This forces both mappings on
// the tile dispatch would actually pick, so the two regimes can be separated rather than argued.
#include "../gemm_l40s/csrc/fp8_tiles.hpp"

torch::Tensor bw_mfast(torch::Tensor d, torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                       torch::Tensor sb, int64_t tile, int64_t m_fast) {
  switch (tile) {
#define X(id, alias, TM, TN)                                                     \
  case id:                                                                       \
    launch_gemm_fp8_blockwise<alias>(d, a, b, sa, sb, static_cast<int>(m_fast));  \
    break;
    FP8_BW_TILES(X)
#undef X
    default: TORCH_CHECK(false, "bw_mfast: no such tile ", tile);
  }
  return d;
}

torch::Tensor pt_mfast(torch::Tensor d, torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                       torch::Tensor sb, int64_t tile, int64_t m_fast) {
  switch (tile) {
#define X(id, alias, TM, TN)                                                \
  case id:                                                                  \
    launch_gemm_fp8<alias>(d, a, b, sa, sb, static_cast<int>(m_fast));       \
    break;
    FP8_TILES(X)
#undef X
    default: TORCH_CHECK(false, "pt_mfast: no such tile ", tile);
  }
  return d;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bw_mfast", &bw_mfast);
  m.def("pt_mfast", &pt_mfast);
}
