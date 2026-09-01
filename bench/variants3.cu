// Round-3: bf16-specific tuning. The bf16 problem is accumulator register pressure:
//   accumulators/thread = kTileM * kTileN / kThreadNum, and f32 accumulators cost 2x the
//   registers of f16 ones. The original config fixes kThreadNum=128 (2x2 warps), so
//   128x192 => 192 f32 accumulators/thread => regs=255 + spill.
// Lever explored here: make the warp grid (and therefore kThreadNum) a template parameter,
// plus derive the G2S/S2G thread layouts from it. 8 warps halves accumulators/thread.
#include "gemm_kernel.cuh"

namespace cfg3 {
using namespace cute;

template <typename T_, int kTileM_, int kTileN_, int kTileK_, int kStage_, typename MmaOp_,
          int kWarpM_ = 2, int kWarpN_ = 2, int kValRepN_ = 2, int kSmemLayoutCBatch_ = 2>
struct GemmConfig {
  using T = T_;
  static constexpr int kTileM = kTileM_;
  static constexpr int kTileN = kTileN_;
  static constexpr int kTileK = kTileK_;
  static constexpr int kStage = kStage_;
  static constexpr int kSmemLayoutCBatch = kSmemLayoutCBatch_;

  using SmemLayoutAtom = decltype(composition(
      Swizzle<3, 3, 3>{},
      make_layout(make_shape(Int<8>{}, Int<kTileK>{}), make_stride(Int<kTileK>{}, Int<1>{}))));
  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtom{}, make_shape(Int<kTileM>{}, Int<kTileK>{}, Int<kStage>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtom{}, make_shape(Int<kTileN>{}, Int<kTileK>{}, Int<kStage>{})));

  using mma_op = MmaOp_;
  using mma_traits = MMA_Traits<mma_op>;
  using mma_atom = MMA_Atom<mma_traits>;
  using mma_atom_shape = typename mma_traits::Shape_MNK;

  static constexpr int kMmaEURepeatM = kWarpM_;
  static constexpr int kMmaEURepeatN = kWarpN_;
  static constexpr int kMmaEURepeatK = 1;
  static constexpr int kMmaPM = 1 * kMmaEURepeatM * get<0>(mma_atom_shape{});
  static constexpr int kMmaPN = kValRepN_ * kMmaEURepeatN * get<1>(mma_atom_shape{});
  static constexpr int kMmaPK = 1 * kMmaEURepeatK * get<2>(mma_atom_shape{});

  using MMA_EU_RepeatT = decltype(make_layout(
      make_shape(Int<kMmaEURepeatM>{}, Int<kMmaEURepeatN>{}, Int<kMmaEURepeatK>{})));
  using MMA_P_T = Tile<Int<kMmaPM>, Int<kMmaPN>, Int<kMmaPK>>;
  using MMA = decltype(make_tiled_mma(mma_atom{}, MMA_EU_RepeatT{}, MMA_P_T{}));

  static constexpr int kThreadNum = size(MMA{});
  // gmem->smem: 8 elements (16B) per thread along K, so kTileK/8 threads span K.
  static constexpr int kG2SThrK = kTileK / 8;
  static constexpr int kG2SThrM = kThreadNum / kG2SThrK;
  static_assert(kG2SThrM * kG2SThrK == kThreadNum, "thread layout mismatch");

  using g2s_copy_atom = Copy_Atom<Copy_Traits<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>>, T>;
  using G2SCopyA = decltype(make_tiled_copy(
      g2s_copy_atom{},
      make_layout(make_shape(Int<kG2SThrM>{}, Int<kG2SThrK>{}),
                  make_stride(Int<kG2SThrK>{}, Int<1>{})),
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
  static_assert(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) >= size(SmemLayoutC{}), "C smem");

  using R2SCopyAtomC = Copy_Atom<UniversalCopy<int>, T>;
  using S2GCopyAtomC = Copy_Atom<UniversalCopy<cute::uint128_t>, T>;
  // Epilogue S2G must tile exactly (kMmaPM, kMmaPN) with 8 elements per thread.
  // The original hard-coded (32,4) silently assumes kMmaPM==kMmaPN==32 and kThreadNum==128.
  static constexpr int kS2GThrN = kMmaPN / 8;
  static_assert(kMmaPM * kS2GThrN == kThreadNum,
                "epilogue thread layout must cover kMmaPM x kMmaPN exactly");
  using S2GCopyC = decltype(make_tiled_copy(
      S2GCopyAtomC{},
      make_layout(make_shape(Int<kMmaPM>{}, Int<kS2GThrN>{}),
                  make_stride(Int<kS2GThrN>{}, Int<1>{})),
      make_layout(make_shape(Int<1>{}, Int<8>{}))));

  static constexpr int shm_size_AB = cute::cosize(SmemLayoutA{}) + cute::cosize(SmemLayoutB{});
  static constexpr int shm_size_C = cute::cosize(SmemLayoutC{});
  static constexpr int kShmSize = cute::max(shm_size_AB, shm_size_C) * sizeof(T);
  // accumulators per thread (the quantity that decides whether f32 accumulation spills)
  static constexpr int kAccPerThread = kTileM * kTileN / kThreadNum;
};
}  // namespace cfg3

using BF32 = cute::SM80_16x8x16_F32BF16BF16F32_TN;   // only bf16 atom on sm80/sm89
using F16A = cute::SM80_16x8x16_F16F16F16F16_TN;
using BF16T = cute::bfloat16_t;
using F16T = cute::half_t;

template <typename Config>
static void launch3(torch::Tensor &c, const torch::Tensor &a, const torch::Tensor &b) {
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  TORCH_CHECK(m % Config::kTileM == 0 && n % Config::kTileN == 0 && k % Config::kTileK == 0, "shape");
  auto kern = gemm_tn<Config>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
  dim3 grid(n / Config::kTileN, m / Config::kTileM);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize>>>(c.data_ptr(), a.data_ptr(),
                                                             b.data_ptr(), m, n, k);
}

template <typename Config>
static std::vector<int64_t> attrs3() {
  auto kern = gemm_tn<Config>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  int blocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, Config::kThreadNum, Config::kShmSize);
  return {Config::kTileM, Config::kTileN, Config::kTileK, Config::kStage, Config::kThreadNum,
          Config::kShmSize, fa.numRegs, (int64_t)fa.localSizeBytes, blocks, Config::kAccPerThread};
}

//    id  name                                   bf16 config
#define VAR3(X)                                                                                   \
  X(0,  "bf16 128x128x32 s3  4warp",  1, cfg3::GemmConfig<BF16T, 128, 128, 32, 3, BF32, 2, 2>)     \
  X(1,  "bf16 128x192x32 s3  4warp*", 1, cfg3::GemmConfig<BF16T, 128, 192, 32, 3, BF32, 2, 2>)     \
  X(2,  "bf16 128x256x32 s3  8warp",  1, cfg3::GemmConfig<BF16T, 128, 256, 32, 3, BF32, 2, 4>)     \
  X(3,  "bf16 256x128x32 s3  8warp",  1, cfg3::GemmConfig<BF16T, 256, 128, 32, 3, BF32, 4, 2>)     \
  X(4,  "bf16 128x192x32 s3  8warp",  1, cfg3::GemmConfig<BF16T, 128, 192, 32, 3, BF32, 2, 4>)     \
  X(5,  "bf16 128x256x32 s4  8warp",  1, cfg3::GemmConfig<BF16T, 128, 256, 32, 4, BF32, 2, 4>)     \
  X(6,  "bf16 128x256x32 s2  8warp",  1, cfg3::GemmConfig<BF16T, 128, 256, 32, 2, BF32, 2, 4>)     \
  X(7,  "bf16 128x192x32 s4  8warp",  1, cfg3::GemmConfig<BF16T, 128, 192, 32, 4, BF32, 2, 4>)     \
  X(8,  "bf16 128x128x64 s3  4warp",  1, cfg3::GemmConfig<BF16T, 128, 128, 64, 3, BF32, 2, 2>)     \
  X(9,  "bf16 128x192x64 s3  8warp",  1, cfg3::GemmConfig<BF16T, 128, 192, 64, 3, BF32, 2, 4>)     \
  X(10, "bf16 128x128x32 s3  8warp",  1, cfg3::GemmConfig<BF16T, 128, 128, 32, 3, BF32, 2, 4>)     \
  X(11, "bf16 256x128x32 s4  8warp",  1, cfg3::GemmConfig<BF16T, 256, 128, 32, 4, BF32, 4, 2>)     \
  X(12, "bf16 64x256x32  s3  8w cb1", 1, cfg3::GemmConfig<BF16T, 64, 256, 32, 3, BF32, 2, 4, 2, 1>) \
  X(13, "fp16 128x192x32 s3  4warp*", 0, cfg3::GemmConfig<F16T, 128, 192, 32, 3, F16A, 2, 2>)      \
  X(14, "fp16 128x256x32 s3  8warp",  0, cfg3::GemmConfig<F16T, 128, 256, 32, 3, F16A, 2, 4>)      \
  X(15, "fp16 128x192x32 s3  8warp",  0, cfg3::GemmConfig<F16T, 128, 192, 32, 3, F16A, 2, 4>)

torch::Tensor forward_v3(torch::Tensor a, torch::Tensor b, int64_t v) {
  auto c = torch::empty({a.size(0), b.size(0)}, a.options());
  switch (v) {
#define X(id, name, isbf, ...) case id: launch3<__VA_ARGS__>(c, a, b); break;
    VAR3(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
  return c;
}
std::vector<std::string> names3() {
  std::vector<std::string> r;
#define X(id, name, isbf, ...) r.push_back(name);
  VAR3(X)
#undef X
  return r;
}
std::vector<int64_t> isbf3() {
  std::vector<int64_t> r;
#define X(id, name, isbf, ...) r.push_back(isbf);
  VAR3(X)
#undef X
  return r;
}
std::vector<int64_t> attrs_v3(int64_t v) {
  switch (v) {
#define X(id, name, isbf, ...) case id: return attrs3<__VA_ARGS__>();
    VAR3(X)
#undef X
    default: TORCH_CHECK(false, "bad variant");
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_v3", &forward_v3);
  m.def("names3", &names3);
  m.def("isbf3", &isbf3);
  m.def("attrs_v3", &attrs_v3);
}
