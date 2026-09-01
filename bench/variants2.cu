// Round-2 variants: bf16 datatype, L2 group-M rasterization (swizzle), __launch_bounds__.
// Kernel bodies are byte-identical to gemm_l40s/csrc/gemm_tn.cu apart from the CTA->tile mapping
// in the _swz copy. Config gains: MmaOp_, kGroupM_.
#include "gemm_kernel.cuh"
#include "gemm_kernel_swz.cuh"

namespace cfg2 {
using namespace cute;

template <typename T_, int kTileM_, int kTileN_, int kTileK_, int kStage_, typename MmaOp_,
          int kGroupM_ = 8, int kSmemLayoutCBatch_ = 2>
struct GemmConfig {
  using T = T_;
  static constexpr int kTileM = kTileM_;
  static constexpr int kTileN = kTileN_;
  static constexpr int kTileK = kTileK_;
  static constexpr int kStage = kStage_;
  static constexpr int kGroupM = kGroupM_;
  static constexpr int kSmemLayoutCBatch = kSmemLayoutCBatch_;

  static constexpr int kShmLoadSwizzleM = 3;
  static constexpr int kShmLoadSwizzleS = 3;
  static constexpr int kShmLoadSwizzleB = 3;

  using SmemLayoutAtom = decltype(composition(
      Swizzle<kShmLoadSwizzleB, kShmLoadSwizzleM, kShmLoadSwizzleS>{},
      make_layout(make_shape(Int<8>{}, Int<kTileK>{}), make_stride(Int<kTileK>{}, Int<1>{}))));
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
  using g2s_copy_atom = Copy_Atom<Copy_Traits<g2s_copy_op>, T>;
  using G2SCopyA = decltype(make_tiled_copy(
      g2s_copy_atom{},
      make_layout(make_shape(Int<32>{}, Int<4>{}), make_stride(Int<4>{}, Int<1>{})),
      make_layout(make_shape(Int<1>{}, Int<8>{}))));
  using G2SCopyB = G2SCopyA;

  using s2r_copy_atom = Copy_Atom<Copy_Traits<SM75_U32x4_LDSM_N>, T>;
  using S2RCopyAtomA = s2r_copy_atom;
  using S2RCopyAtomB = s2r_copy_atom;

  using SmemLayoutAtomC = decltype(composition(
      Swizzle<2, 3, 3>{}, make_layout(make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}),
                                      make_stride(Int<kMmaPN>{}, Int<1>{}))));
  using SmemLayoutC = decltype(tile_to_shape(
      SmemLayoutAtomC{}, make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}, Int<kSmemLayoutCBatch>{})));
  static_assert(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) >= size(SmemLayoutC{}), "C smem too large");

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
}  // namespace cfg2

using F16ACC = cute::SM80_16x8x16_F16F16F16F16_TN;
using F32ACC = cute::SM80_16x8x16_F32F16F16F32_TN;
using BF16ACC32 = cute::SM80_16x8x16_F32BF16BF16F32_TN;  // the ONLY bf16 atom on sm80/sm89

template <typename Config, bool SWZ>
static void launch2(torch::Tensor &c, const torch::Tensor &a, const torch::Tensor &b) {
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  TORCH_CHECK(m % Config::kTileM == 0 && n % Config::kTileN == 0 && k % Config::kTileK == 0, "bad shape");
  void *dp = c.data_ptr();
  const void *ap = a.data_ptr();
  const void *bp = b.data_ptr();
  dim3 block = Config::kThreadNum;
  if constexpr (SWZ) {
    auto kern = gemm_tn_swz<Config>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
    dim3 grid((m / Config::kTileM) * (n / Config::kTileN));
    kern<<<grid, block, Config::kShmSize>>>(dp, ap, bp, m, n, k);
  } else {
    auto kern = gemm_tn<Config>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
    dim3 grid(n / Config::kTileN, m / Config::kTileM);
    kern<<<grid, block, Config::kShmSize>>>(dp, ap, bp, m, n, k);
  }
}

template <typename Config, bool SWZ>
static std::vector<int64_t> attrs2() {
  cudaFuncAttributes fa;
  int blocks = 0;
  if constexpr (SWZ) {
    auto kern = gemm_tn_swz<Config>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
    cudaFuncGetAttributes(&fa, kern);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, Config::kThreadNum, Config::kShmSize);
  } else {
    auto kern = gemm_tn<Config>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
    cudaFuncGetAttributes(&fa, kern);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, Config::kThreadNum, Config::kShmSize);
  }
  return {Config::kTileM, Config::kTileN, Config::kTileK, Config::kStage, Config::kThreadNum,
          Config::kShmSize, fa.numRegs, (int64_t)fa.localSizeBytes, blocks};
}

// id, name, is_bf16, swizzle, config
#define VARIANTS2(X)                                                                                    \
  X(0,  "fp16 orig 128x192s3 f16acc",     0, 0, cfg2::GemmConfig<cute::half_t, 128, 192, 32, 3, F16ACC>) \
  X(1,  "fp16 128x192s3 f16acc SWZ8",     0, 1, cfg2::GemmConfig<cute::half_t, 128, 192, 32, 3, F16ACC, 8>)  \
  X(2,  "fp16 256x128s3 f16acc",          0, 0, cfg2::GemmConfig<cute::half_t, 256, 128, 32, 3, F16ACC>) \
  X(3,  "fp16 256x128s3 f16acc SWZ8",     0, 1, cfg2::GemmConfig<cute::half_t, 256, 128, 32, 3, F16ACC, 8>)  \
  X(4,  "fp16 128x256s3 f16acc SWZ8",     0, 1, cfg2::GemmConfig<cute::half_t, 128, 256, 32, 3, F16ACC, 8>)  \
  X(5,  "fp16 128x256s3 f16acc SWZ4",     0, 1, cfg2::GemmConfig<cute::half_t, 128, 256, 32, 3, F16ACC, 4>)  \
  X(6,  "fp16 128x256s3 f16acc SWZ16",    0, 1, cfg2::GemmConfig<cute::half_t, 128, 256, 32, 3, F16ACC, 16>) \
  X(7,  "fp16 128x192s3 f32acc",          0, 0, cfg2::GemmConfig<cute::half_t, 128, 192, 32, 3, F32ACC>) \
  X(8,  "bf16 128x192s3 f32acc(only)",    1, 0, cfg2::GemmConfig<cute::bfloat16_t, 128, 192, 32, 3, BF16ACC32>) \
  X(9,  "bf16 128x128s3 f32acc(only)",    1, 0, cfg2::GemmConfig<cute::bfloat16_t, 128, 128, 32, 3, BF16ACC32>) \
  X(10, "bf16 256x128s3 f32acc SWZ8",     1, 1, cfg2::GemmConfig<cute::bfloat16_t, 256, 128, 32, 3, BF16ACC32, 8>) \
  X(11, "bf16 128x256s3 f32acc SWZ8",     1, 1, cfg2::GemmConfig<cute::bfloat16_t, 128, 256, 32, 3, BF16ACC32, 8>)

torch::Tensor forward_v2(torch::Tensor a, torch::Tensor b, int64_t v) {
  auto c = torch::empty({a.size(0), b.size(0)}, a.options());
  switch (v) {
#define X(id, name, isbf, swz, ...) case id: launch2<__VA_ARGS__, (bool)swz>(c, a, b); break;
    VARIANTS2(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
  return c;
}

std::vector<std::string> names2() {
  std::vector<std::string> r;
#define X(id, name, isbf, swz, ...) r.push_back(name);
  VARIANTS2(X)
#undef X
  return r;
}

std::vector<int64_t> is_bf16() {
  std::vector<int64_t> r;
#define X(id, name, isbf, swz, ...) r.push_back(isbf);
  VARIANTS2(X)
#undef X
  return r;
}

std::vector<int64_t> attrs_v2(int64_t v) {
  switch (v) {
#define X(id, name, isbf, swz, ...) case id: return attrs2<__VA_ARGS__, (bool)swz>();
    VARIANTS2(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_v2", &forward_v2);
  m.def("names2", &names2);
  m.def("is_bf16", &is_bf16);
  m.def("attrs_v2", &attrs_v2);
}
