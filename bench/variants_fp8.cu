// FP8 config sweep: tile x stages x warp grid, all built on gemm_fp8_tn.cuh.
#include "../gemm_l40s/csrc/gemm_fp8_tn.cuh"

//   id  name                     <TM, TN, TK, stages, warpM, warpN, promoteSteps[, TOut, CBatch]>
//   promoteSteps: 0 = raw tensor-core accumulation, n = full scratch every n k-steps (32 K),
//   -1 = per-atom scratch (see gemm_fp8_tn.cuh header)
#define VARFP8(X)                                                                        \
  X(0,  "128x192 s3  8w raw",       fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 0>)         \
  X(1,  "128x192 s3  8w P2 (64K)",  fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>)         \
  X(2,  "128x192 s3  8w P4 (128K)", fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 4>)         \
  X(3,  "128x192 s3  8w atom",      fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, -1>)        \
  X(4,  "128x256 s3  8w atom",      fp8cfg::GemmConfig<128, 256, 64, 3, 2, 4, -1>)        \
  X(5,  "256x128 s3  8w atom",      fp8cfg::GemmConfig<256, 128, 64, 3, 4, 2, -1>)        \
  X(6,  "128x128 s3  8w atom",      fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, -1>)        \
  X(7,  "128x128 s3  4w atom",      fp8cfg::GemmConfig<128, 128, 64, 3, 2, 2, -1>)        \
  X(8,  "128x192 s4  8w atom",      fp8cfg::GemmConfig<128, 192, 64, 4, 2, 4, -1>)        \
  X(9,  "128x192 s2  8w atom",      fp8cfg::GemmConfig<128, 192, 64, 2, 2, 4, -1>)        \
  X(10, "128x256 s3 16w atom",      fp8cfg::GemmConfig<128, 256, 64, 3, 4, 4, -1, cute::bfloat16_t, 1>) \
  X(11, "256x128 s3 16w atom",      fp8cfg::GemmConfig<256, 128, 64, 3, 4, 4, -1>)        \
  X(12, "128x256 s3  8w raw",       fp8cfg::GemmConfig<128, 256, 64, 3, 2, 4, 0>)         \
  X(13, "256x128 s3  8w raw",       fp8cfg::GemmConfig<256, 128, 64, 3, 4, 2, 0>)         \
  X(14, "128x128 s3  8w P2 (64K)",  fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>)

torch::Tensor forward_fp8_v(torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor sb,
                            int64_t v) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  switch (v) {
#define X(id, name, ...) case id: launch_gemm_fp8<__VA_ARGS__>(d, a, b, sa, sb); break;
    VARFP8(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
  return d;
}

std::vector<std::string> names_fp8() {
  std::vector<std::string> r;
#define X(id, name, ...) r.push_back(name);
  VARFP8(X)
#undef X
  return r;
}

template <typename Config>
static std::vector<int64_t> attrs() {
  auto kern = gemm_fp8_tn<Config>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  int blocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, Config::kThreadNum, Config::kShmSize);
  return {Config::kTileM, Config::kTileN, Config::kTileK, Config::kStage, Config::kThreadNum,
          Config::kShmSize, fa.numRegs, (int64_t)fa.localSizeBytes, blocks, Config::kAccRegsPerThread,
          Config::kPromoteSteps};
}

std::vector<int64_t> attrs_fp8(int64_t v) {
  switch (v) {
#define X(id, name, ...) case id: return attrs<__VA_ARGS__>();
    VARFP8(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_fp8_v", &forward_fp8_v);
  m.def("names_fp8", &names_fp8);
  m.def("attrs_fp8", &attrs_fp8);
}
