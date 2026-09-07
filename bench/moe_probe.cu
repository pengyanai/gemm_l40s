// Grouped (MoE) blockwise GEMM: correctness and speed of the kGather path.
//
// The tile has to match the caller's alignment block, so the tile is chosen by the caller here
// rather than by the cost model -- moe_align_block_size pads each expert's run up to a fixed
// block size, and that size IS kTileM.
#include "../gemm_l40s/csrc/fp8_tiles.hpp"

torch::Tensor moe_gemm(torch::Tensor d, torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                       torch::Tensor sb, torch::Tensor sorted_ids, torch::Tensor expert_ids,
                       int64_t tile, int64_t force_m_fast) {
  switch (tile) {
#define X(id, alias, TM, TN)                                                             \
  case id:                                                                               \
    launch_gemm_fp8_moe<alias>(d, a, b, sa, sb, sorted_ids, expert_ids,                  \
                               static_cast<int>(force_m_fast));                          \
    break;
    FP8_BW_TILES(X)
#undef X
    default: TORCH_CHECK(false, "moe_gemm: no such tile ", tile);
  }
  return d;
}

// Same tile through the dense path, so a gathered-by-hand A can be compared bit for bit.
torch::Tensor bw_forced(torch::Tensor d, torch::Tensor a, torch::Tensor b, torch::Tensor sa,
                        torch::Tensor sb, int64_t tile) {
  switch (tile) {
#define X(id, alias, TM, TN) case id: launch_gemm_fp8_blockwise<alias>(d, a, b, sa, sb); break;
    FP8_BW_TILES(X)
#undef X
    default: TORCH_CHECK(false, "bw_forced: no such tile ", tile);
  }
  return d;
}

std::vector<int64_t> tile_shape(int64_t tile) {
  switch (tile) {
#define X(id, alias, TM, TN) case id: return {TM, TN, alias::kTileK, alias::kStage};
    FP8_BW_TILES(X)
#undef X
    default: break;
  }
  TORCH_CHECK(false, "tile_shape: no such tile ", tile);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_gemm", &moe_gemm);
  m.def("bw_forced", &bw_forced);
  m.def("tile_shape", &tile_shape);
}
