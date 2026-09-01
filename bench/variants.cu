// Parameterized variants of the original gemm_tn kernel for A/B benchmarking on L40S.
// Kernel body is verbatim from gemm_l40s/csrc/gemm_tn.cu (see gemm_kernel.cuh);
// only the config struct gains an MmaOp template parameter (f16 vs f32 accumulate).
#include "gemm_kernel.cuh"

namespace cfg {
using namespace cute;

template <typename T_, int kTileM_, int kTileN_, int kTileK_, int kStage_,
          typename MmaOp_ = SM80_16x8x16_F16F16F16F16_TN, int kSmemLayoutCBatch_ = 2>
struct GemmConfig {
  using T = T_;
  static constexpr int kTileM = kTileM_;
  static constexpr int kTileN = kTileN_;
  static constexpr int kTileK = kTileK_;
  static constexpr int kStage = kStage_;
  static constexpr int kSmemLayoutCBatch = kSmemLayoutCBatch_;

  static constexpr int kShmLoadSwizzleM = 3;
  static constexpr int kShmLoadSwizzleS = 3;
  static constexpr int kShmLoadSwizzleB = 3;

  using SmemLayoutAtom = decltype(composition(
      Swizzle<kShmLoadSwizzleB, kShmLoadSwizzleM, kShmLoadSwizzleS>{},
      make_layout(make_shape(Int<8>{}, Int<kTileK>{}),
                  make_stride(Int<kTileK>{}, Int<1>{}))));
  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtom{}, make_shape(Int<kTileM>{}, Int<kTileK>{}, Int<kStage>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtom{}, make_shape(Int<kTileN>{}, Int<kTileK>{}, Int<kStage>{})));

  using mma_op = MmaOp_;
  using mma_traits = MMA_Traits<mma_op>;
  using mma_atom = MMA_Atom<mma_traits>;

  static constexpr int kMmaEURepeatM = 2;
  static constexpr int kMmaEURepeatN = 2;
  static constexpr int kMmaEURepeatK = 1;

  using mma_atom_shape = typename mma_traits::Shape_MNK;
  static constexpr int kMmaPM = 1 * kMmaEURepeatM * get<0>(mma_atom_shape{});
  static constexpr int kMmaPN = 2 * kMmaEURepeatN * get<1>(mma_atom_shape{});
  static constexpr int kMmaPK = 1 * kMmaEURepeatK * get<2>(mma_atom_shape{});

  using MMA_EU_RepeatT = decltype(make_layout(
      make_shape(Int<kMmaEURepeatM>{}, Int<kMmaEURepeatN>{}, Int<kMmaEURepeatK>{})));
  using MMA_P_T = Tile<Int<kMmaPM>, Int<kMmaPN>, Int<kMmaPK>>;
  using MMA = decltype(make_tiled_mma(mma_atom{}, MMA_EU_RepeatT{}, MMA_P_T{}));

  using g2s_copy_op = SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>;
  using g2s_copy_traits = Copy_Traits<g2s_copy_op>;
  using g2s_copy_atom = Copy_Atom<g2s_copy_traits, T>;
  using G2SCopyA = decltype(make_tiled_copy(
      g2s_copy_atom{},
      make_layout(make_shape(Int<32>{}, Int<4>{}), make_stride(Int<4>{}, Int<1>{})),
      make_layout(make_shape(Int<1>{}, Int<8>{}))));
  using G2SCopyB = G2SCopyA;

  using s2r_copy_op = SM75_U32x4_LDSM_N;
  using s2r_copy_traits = Copy_Traits<s2r_copy_op>;
  using s2r_copy_atom = Copy_Atom<s2r_copy_traits, T>;
  using S2RCopyAtomA = s2r_copy_atom;
  using S2RCopyAtomB = s2r_copy_atom;

  using SmemLayoutAtomC = decltype(composition(
      Swizzle<2, 3, 3>{}, make_layout(make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}),
                                      make_stride(Int<kMmaPN>{}, Int<1>{}))));
  using SmemLayoutC = decltype(tile_to_shape(
      SmemLayoutAtomC{}, make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}, Int<kSmemLayoutCBatch>{})));
  static_assert(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) >= size(SmemLayoutC{}),
                "C shared memory request is large than A's one pipe");

  using R2SCopyAtomC = Copy_Atom<UniversalCopy<int>, T>;
  using S2GCopyAtomC = Copy_Atom<UniversalCopy<cute::uint128_t>, T>;
  using S2GCopyC = decltype(make_tiled_copy(
      S2GCopyAtomC{},
      make_layout(make_shape(Int<32>{}, Int<4>{}), make_stride(Int<4>{}, Int<1>{})),
      make_layout(make_shape(Int<1>{}, Int<8>{}))));

  static constexpr int kThreadNum = size(MMA{});
  static constexpr int shm_size_AB = cute::cosize(SmemLayoutA{}) + cute::cosize(SmemLayoutB{});
  static constexpr int shm_size_C = cute::cosize(SmemLayoutC{});
  static constexpr int kShmSize = cute::max(shm_size_AB, shm_size_C) * sizeof(T);
};
}  // namespace cfg

using F16ACC = cute::SM80_16x8x16_F16F16F16F16_TN;
using F32ACC = cute::SM80_16x8x16_F32F16F16F32_TN;

template <typename Config>
static void launch(torch::Tensor &c, const torch::Tensor &a, const torch::Tensor &b) {
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  TORCH_CHECK(m % Config::kTileM == 0 && n % Config::kTileN == 0 && k % Config::kTileK == 0,
              "shape must be divisible by tile (", Config::kTileM, ",", Config::kTileN, ",",
              Config::kTileK, ")");
  dim3 block = Config::kThreadNum;
  dim3 grid(n / Config::kTileN, m / Config::kTileM);
  auto kern = gemm_tn<Config>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
  kern<<<grid, block, Config::kShmSize>>>((void *)c.data_ptr<at::Half>(),
                                          (const void *)a.data_ptr<at::Half>(),
                                          (const void *)b.data_ptr<at::Half>(), m, n, k);
}

template <typename Config>
static std::vector<int64_t> attrs() {
  auto kern = gemm_tn<Config>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  int blocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, Config::kThreadNum, Config::kShmSize);
  return {Config::kTileM, Config::kTileN, Config::kTileK, Config::kStage, Config::kThreadNum,
          Config::kShmSize, fa.numRegs, (int64_t)fa.localSizeBytes, blocks};
}

// variant table: id -> config
#define VARIANTS(X)                                                        \
  X(0, "orig_128x192x32_s3_f16acc", cfg::GemmConfig<cute::half_t, 128, 192, 32, 3, F16ACC>) \
  X(1, "128x192x32_s3_f32acc",      cfg::GemmConfig<cute::half_t, 128, 192, 32, 3, F32ACC>) \
  X(2, "128x128x32_s3_f16acc",      cfg::GemmConfig<cute::half_t, 128, 128, 32, 3, F16ACC>) \
  X(3, "128x128x32_s4_f16acc",      cfg::GemmConfig<cute::half_t, 128, 128, 32, 4, F16ACC>) \
  X(4, "128x256x32_s3_f16acc",      cfg::GemmConfig<cute::half_t, 128, 256, 32, 3, F16ACC>) \
  X(5, "128x192x32_s4_f16acc",      cfg::GemmConfig<cute::half_t, 128, 192, 32, 4, F16ACC>) \
  X(6, "256x128x32_s3_f16acc",      cfg::GemmConfig<cute::half_t, 256, 128, 32, 3, F16ACC>) \
  X(7, "128x96x32_s3_f16acc",       cfg::GemmConfig<cute::half_t, 128, 96, 32, 3, F16ACC>)  \
  X(8, "64x192x32_s4_f16acc",       cfg::GemmConfig<cute::half_t, 64, 192, 32, 4, F16ACC>)  \
  X(9, "128x128x32_s3_f32acc",      cfg::GemmConfig<cute::half_t, 128, 128, 32, 3, F32ACC>) \
  X(10, "128x192x32_s2_f16acc",     cfg::GemmConfig<cute::half_t, 128, 192, 32, 2, F16ACC>) \
  X(11, "128x256x32_s2_f16acc",     cfg::GemmConfig<cute::half_t, 128, 256, 32, 2, F16ACC>)

torch::Tensor forward_v(torch::Tensor a, torch::Tensor b, int64_t v) {
  auto c = torch::empty({a.size(0), b.size(0)}, a.options());
  switch (v) {
#define X(id, name, ...) case id: launch<__VA_ARGS__>(c, a, b); break;
    VARIANTS(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
  return c;
}

std::vector<std::string> names() {
  std::vector<std::string> r;
#define X(id, name, ...) r.push_back(name);
  VARIANTS(X)
#undef X
  return r;
}

std::vector<int64_t> attrs_v(int64_t v) {
  switch (v) {
#define X(id, name, ...) case id: return attrs<__VA_ARGS__>();
    VARIANTS(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_v", &forward_v);
  m.def("names", &names);
  m.def("attrs_v", &attrs_v);
}
