#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <torch/types.h>
#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <type_traits>

#include <cute/tensor.hpp>
#include "cutlass-3.5.0/examples/common/gather_tensor.hpp"
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cutlass/numeric_conversion.h>

namespace fp8cfg {

using namespace cute;

struct SafeTokenGather {
  example::IndexedGather<int> gather;
  template <class I>
  CUTE_HOST_DEVICE int operator()(I i) const {
    const int token = gather(i);
    return token < 0 ? 0 : token;
  }
};

template <int kTileM_, int kTileN_, int kTileK_, int kStage_, int kWarpM_, int kWarpN_,
          int kPromoteSteps_ = 2, typename TOut_ = cute::bfloat16_t, int kSmemLayoutCBatch_ = 2>
struct GemmConfig {
  using TIn = cute::float_e4m3_t;
  using TOut = TOut_;
  using TAcc = float;

  static constexpr int kTileM = kTileM_;
  static constexpr int kTileN = kTileN_;
  static constexpr int kTileK = kTileK_;
  static constexpr int kStage = kStage_;
  static constexpr int kSmemLayoutCBatch = kSmemLayoutCBatch_;
  static constexpr int kPromoteSteps = kPromoteSteps_;
  static_assert(kPromoteSteps >= -1, "kPromoteSteps: -1 (per-atom), 0 (off) or a positive interval");
  static_assert(kStage >= 2, "pipeline needs at least 2 stages");
  static_assert(kTileK == 64 || kTileK == 128,
                "smem swizzle below is derived for 64- or 128-byte rows (e4m3)");
  using CurrentSmemLayoutAtom = decltype(composition(
      Swizzle<3, 4, 3>{},
      make_layout(make_shape(Int<8>{}, Int<kTileK>{}), make_stride(Int<kTileK>{}, Int<1>{}))));
  using CanonicalSw128 = decltype(as_position_independent_swizzle_layout(
      cute::SM90::GMMA::Layout_K_SW128_Atom<TIn>{}));
  static_assert(kTileK != 128 || std::is_same_v<CurrentSmemLayoutAtom, CanonicalSw128>,
                "Canonical SW128 must preserve the existing layout");
  using SmemLayoutAtom = std::conditional_t<kTileK == 128, CanonicalSw128, CurrentSmemLayoutAtom>;
  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtom{}, make_shape(Int<kTileM>{}, Int<kTileK>{}, Int<kStage>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtom{}, make_shape(Int<kTileN>{}, Int<kTileK>{}, Int<kStage>{})));

  using mma_op = SM89_16x8x32_F32E4M3E4M3F32_TN;
  using mma_traits = MMA_Traits<mma_op>;
  using mma_atom = MMA_Atom<mma_traits>;
  using mma_atom_shape = typename mma_traits::Shape_MNK;

  static constexpr int kMmaEURepeatM = kWarpM_;
  static constexpr int kMmaEURepeatN = kWarpN_;
  static constexpr int kMmaEURepeatK = 1;
  static constexpr int kValRepN = 2;   // ldmatrix.x4 needs >= 2 value repeats along N
  static constexpr int kMmaPM = 1 * kMmaEURepeatM * get<0>(mma_atom_shape{});
  static constexpr int kMmaPN = kValRepN * kMmaEURepeatN * get<1>(mma_atom_shape{});
  static constexpr int kMmaPK = 1 * kMmaEURepeatK * get<2>(mma_atom_shape{});
  static_assert(kTileM % kMmaPM == 0 && kTileN % kMmaPN == 0 && kTileK % kMmaPK == 0,
                "tile must be a multiple of the tiled-MMA footprint");

  using MMA_EU_RepeatT = decltype(make_layout(
      make_shape(Int<kMmaEURepeatM>{}, Int<kMmaEURepeatN>{}, Int<kMmaEURepeatK>{})));
  using MMA_P_T = Tile<Int<kMmaPM>, Int<kMmaPN>, Int<kMmaPK>>;
  using MMA = decltype(make_tiled_mma(mma_atom{}, MMA_EU_RepeatT{}, MMA_P_T{}));
  static constexpr int kThreadNum = size(MMA{});
  static constexpr int kAccPerThread = kTileM * kTileN / kThreadNum;   // per fragment
  static constexpr int kAccRegsPerThread = kAccPerThread * (kPromoteSteps > 0 ? 2 : 1)
                                           + (kPromoteSteps == -1 ? 4 : 0);
  static constexpr int kG2SVec = 16;
  static constexpr int kG2SThrK = kTileK / kG2SVec;
  static constexpr int kG2SThrM = kThreadNum / kG2SThrK;
  static_assert(kG2SThrM * kG2SThrK == kThreadNum, "G2S layout must cover kThreadNum exactly");
  static_assert(kTileM % kG2SThrM == 0 && kTileN % kG2SThrM == 0,
                "kTileM and kTileN must be multiples of the G2S row tiler kThreadNum/(kTileK/16)");
  using g2s_copy_atom_a =
      Copy_Atom<Copy_Traits<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>>, TIn>;
  using g2s_copy_atom_b =
      Copy_Atom<Copy_Traits<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>>, TIn>;
  using G2SThrLayout = decltype(make_layout(make_shape(Int<kG2SThrM>{}, Int<kG2SThrK>{}),
                                            make_stride(Int<kG2SThrK>{}, Int<1>{})));
  using G2SValLayout = decltype(make_layout(make_shape(Int<1>{}, Int<kG2SVec>{})));
  using G2SCopyA = decltype(make_tiled_copy(g2s_copy_atom_a{}, G2SThrLayout{}, G2SValLayout{}));
  using G2SCopyB = decltype(make_tiled_copy(g2s_copy_atom_b{}, G2SThrLayout{}, G2SValLayout{}));
  using s2r_copy_atom = Copy_Atom<Copy_Traits<SM75_U32x4_LDSM_N>, TIn>;
  using S2RCopyAtomA = s2r_copy_atom;
  using S2RCopyAtomB = s2r_copy_atom;
  using SmemLayoutAtomC = decltype(composition(
      Swizzle<2, 3, 3>{}, make_layout(make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}),
                                      make_stride(Int<kMmaPN>{}, Int<1>{}))));
  using SmemLayoutC = decltype(tile_to_shape(
      SmemLayoutAtomC{}, make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}, Int<kSmemLayoutCBatch>{})));
  static_assert(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * sizeof(TIn) >=
                    size(SmemLayoutC{}) * sizeof(TOut),
                "epilogue C tile does not fit in one pipeline stage of sA");

  using R2SCopyAtomC = Copy_Atom<UniversalCopy<int>, TOut>;               // 2 x bf16
  static constexpr int kS2GThrN = kThreadNum / kMmaPM;
  static_assert(kS2GThrN * kMmaPM == kThreadNum,
                "epilogue thread layout must cover kMmaPM x kMmaPN exactly");
  static constexpr int kS2GVec = kMmaPN / kS2GThrN;
  using S2GCopyAtomC = std::conditional_t<
      (kS2GVec * sizeof(TOut)) == 16,
      Copy_Atom<UniversalCopy<cute::uint128_t>, TOut>,
      Copy_Atom<UniversalCopy<cute::uint64_t>, TOut>>;
  using S2GCopyC = decltype(make_tiled_copy(
      S2GCopyAtomC{},
      make_layout(make_shape(Int<kMmaPM>{}, Int<kS2GThrN>{}),
                  make_stride(Int<kS2GThrN>{}, Int<1>{})),
      make_layout(make_shape(Int<1>{}, Int<kS2GVec>{}))));

  static constexpr int kShmBytesAB =
      (cute::cosize(SmemLayoutA{}) + cute::cosize(SmemLayoutB{})) * sizeof(TIn);
  static constexpr int kShmBytesAB2 =
      (cute::cosize(SmemLayoutA{}) + 2 * cute::cosize(SmemLayoutB{})) * sizeof(TIn);
  static constexpr int kShmBytesC = cute::cosize(SmemLayoutC{}) * sizeof(TOut);
  static constexpr int kShmSize = kShmBytesAB > kShmBytesC ? kShmBytesAB : kShmBytesC;
  static constexpr int kShmSize2 = kShmBytesAB2 > kShmBytesC ? kShmBytesAB2 : kShmBytesC;
  static constexpr int kStageBytesA = cute::cosize(SmemLayoutA{}) / kStage * sizeof(TIn);
};

}  // namespace fp8cfg
template <typename Config>
__global__ void __launch_bounds__(Config::kThreadNum)
gemm_fp8_tn(void *Dptr, const void *Aptr, const void *Bptr,
            const float *sa, int sa_stride, const float *sb, int sb_stride,
            int m, int n, int k, int m_fast) {
  using namespace cute;
  using TIn = typename Config::TIn;
  using TOut = typename Config::TOut;
  using SmemLayoutA = typename Config::SmemLayoutA;
  using SmemLayoutB = typename Config::SmemLayoutB;
  using SmemLayoutC = typename Config::SmemLayoutC;
  using TiledMMA = typename Config::MMA;
  using S2RCopyAtomA = typename Config::S2RCopyAtomA;
  using S2RCopyAtomB = typename Config::S2RCopyAtomB;
  using G2SCopyA = typename Config::G2SCopyA;
  using G2SCopyB = typename Config::G2SCopyB;
  using R2SCopyAtomC = typename Config::R2SCopyAtomC;
  using S2GCopyC = typename Config::S2GCopyC;

  constexpr int kTileM = Config::kTileM;
  constexpr int kTileN = Config::kTileN;
  constexpr int kTileK = Config::kTileK;
  constexpr int kStage = Config::kStage;

  extern __shared__ __align__(128) char smem_raw[];
  TIn *Ashm = reinterpret_cast<TIn *>(smem_raw);
  TIn *Bshm = Ashm + cute::cosize(SmemLayoutA{});

  int idx = threadIdx.x;
  int ix = m_fast ? blockIdx.y : blockIdx.x;   // N tile
  int iy = m_fast ? blockIdx.x : blockIdx.y;   // M tile

  Tensor A = make_tensor(make_gmem_ptr((const TIn *)Aptr), make_shape(m, k), make_stride(k, Int<1>{}));
  Tensor B = make_tensor(make_gmem_ptr((const TIn *)Bptr), make_shape(n, k), make_stride(k, Int<1>{}));
  Tensor D = make_tensor(make_gmem_ptr((TOut *)Dptr), make_shape(m, n), make_stride(n, Int<1>{}));

  Tensor gA = local_tile(A, make_tile(Int<kTileM>{}, Int<kTileK>{}), make_coord(iy, _));
  Tensor gB = local_tile(B, make_tile(Int<kTileN>{}, Int<kTileK>{}), make_coord(ix, _));
  Tensor gD = local_tile(D, make_tile(Int<kTileM>{}, Int<kTileN>{}), make_coord(iy, ix));
  Tensor cD = make_identity_tensor(make_shape(m, n));
  Tensor gcD = local_tile(cD, make_tile(Int<kTileM>{}, Int<kTileN>{}), make_coord(iy, ix));

  auto sA = make_tensor(make_smem_ptr(Ashm), SmemLayoutA{});
  auto sB = make_tensor(make_smem_ptr(Bshm), SmemLayoutB{});

  TiledMMA tiled_mma;
  auto thr_mma = tiled_mma.get_slice(idx);
  auto tCrA = thr_mma.partition_fragment_A(gA(_, _, 0));   // (MMA, MMA_M, MMA_K)  e4m3
  auto tCrB = thr_mma.partition_fragment_B(gB(_, _, 0));   // (MMA, MMA_N, MMA_K)  e4m3
  auto tCrD = thr_mma.partition_fragment_C(gD);            // (MMA, MMA_M, MMA_N)  fp32, final
  auto tCrAcc = thr_mma.partition_fragment_C(gD);          // full-size tensor-core scratch
  constexpr int kPromote = Config::kPromoteSteps;
  auto &tCrMma = kPromote > 0 ? tCrAcc : tCrD;             // where cute::gemm accumulates (n>0 / 0)
  clear(tCrD);
  if constexpr (kPromote > 0) clear(tCrAcc);
  int kstep = 0;

  auto s2r_tiled_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
  auto s2r_thr_copy_a = s2r_tiled_copy_a.get_slice(idx);
  auto tAsA = s2r_thr_copy_a.partition_S(sA);
  auto tCrA_view = s2r_thr_copy_a.retile_D(tCrA);

  auto s2r_tiled_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma);
  auto s2r_thr_copy_b = s2r_tiled_copy_b.get_slice(idx);
  auto tBsB = s2r_thr_copy_b.partition_S(sB);
  auto tCrB_view = s2r_thr_copy_b.retile_D(tCrB);

  G2SCopyA g2s_tiled_copy_a;
  auto g2s_thr_copy_a = g2s_tiled_copy_a.get_slice(idx);
  auto tAgA_copy = g2s_thr_copy_a.partition_S(gA);
  auto tAsA_copy = g2s_thr_copy_a.partition_D(sA);

  G2SCopyB g2s_tiled_copy_b;
  auto g2s_thr_copy_b = g2s_tiled_copy_b.get_slice(idx);
  auto tBgB_copy = g2s_thr_copy_b.partition_S(gB);
  auto tBsB_copy = g2s_thr_copy_b.partition_D(sB);
  Tensor cA = make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileK>{}));
  Tensor tAcA = g2s_thr_copy_a.partition_S(cA);
  Tensor tApA = make_tensor<bool>(make_shape(size<1>(tAsA_copy), size<2>(tAsA_copy)),
                                  Stride<_1, _0>{});
  const int residue_m = m - iy * kTileM;
#pragma unroll
  for (int mi = 0; mi < size<0>(tApA); ++mi) {
    tApA(mi, 0) = get<0>(tAcA(0, mi, 0)) < residue_m;
  }

  const int ntile = k / kTileK;
  int itile_to_read = 0;
  int ismem_read = 0;
  int ismem_write = 0;
#pragma unroll
  for (int istage = 0; istage < kStage - 1; ++istage) {
    const int source_tile = istage < ntile ? istage : ntile - 1;
    cute::copy_if(g2s_tiled_copy_a, tApA, tAgA_copy(_, _, _, source_tile), tAsA_copy(_, _, _, istage));
    cute::copy(g2s_tiled_copy_b, tBgB_copy(_, _, _, source_tile), tBsB_copy(_, _, _, istage));
    cp_async_fence();
    ++itile_to_read;
    ++ismem_write;
  }
  cp_async_wait<kStage - 2>();
  __syncthreads();

  int ik = 0;
  cute::copy(s2r_tiled_copy_a, tAsA(_, _, ik, ismem_read), tCrA_view(_, _, ik));
  cute::copy(s2r_tiled_copy_b, tBsB(_, _, ik, ismem_read), tCrB_view(_, _, ik));

#pragma unroll 1
  for (int itile = 0; itile < ntile; ++itile) {
    int nk = size<2>(tCrA);
#pragma unroll
    for (int ik = 0; ik < nk; ++ik) {
      int ik_next = (ik + 1) % nk;
      if (ik == nk - 1) {
        cp_async_wait<kStage - 2>();     // only the oldest stage must have landed
        __syncthreads();
        ismem_read = (ismem_read + 1) % kStage;
      }
      cute::copy(s2r_tiled_copy_a, tAsA(_, _, ik_next, ismem_read), tCrA_view(_, _, ik_next));
      cute::copy(s2r_tiled_copy_b, tBsB(_, _, ik_next, ismem_read), tCrB_view(_, _, ik_next));
      if (ik == 0) {
        if (itile_to_read < ntile) {
          cute::copy_if(g2s_tiled_copy_a, tApA, tAgA_copy(_, _, _, itile_to_read),
                        tAsA_copy(_, _, _, ismem_write));
          cute::copy(g2s_tiled_copy_b, tBgB_copy(_, _, _, itile_to_read), tBsB_copy(_, _, _, ismem_write));
          ++itile_to_read;
          ismem_write = (ismem_write + 1) % kStage;
        }
        cp_async_fence();                // unconditional: keeps the wait<> count aligned
      }
      if constexpr (kPromote == -1) {
#pragma unroll
        for (int im = 0; im < size<1>(tCrD); ++im) {
#pragma unroll
          for (int in = 0; in < size<2>(tCrD); ++in) {
            auto acc1 = make_fragment_like(tCrD(_, im, in));
            clear(acc1);
            cute::gemm(tiled_mma, acc1, tCrA(_, im, ik), tCrB(_, in, ik), acc1);
#pragma unroll
            for (int e = 0; e < size(acc1); ++e) tCrD(e, im, in) += acc1(e);
          }
        }
      } else {
        cute::gemm(tiled_mma, tCrMma, tCrA(_, _, ik), tCrB(_, _, ik), tCrMma);
        if constexpr (kPromote > 0) {
          if (++kstep == kPromote) {
#pragma unroll
            for (int i = 0; i < size(tCrD); ++i) tCrD(i) += tCrAcc(i);
            clear(tCrAcc);
            kstep = 0;
          }
        }
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  if constexpr (kPromote > 0) {                              // residue (steps % kPromote != 0)
#pragma unroll
    for (int i = 0; i < size(tCrD); ++i) tCrD(i) += tCrAcc(i);
  }
  auto tCcD = thr_mma.partition_C(gcD);
  const int m_last = m - 1;
#pragma unroll
  for (int i = 0; i < size(tCrD); ++i) {
    auto c = tCcD(i);
    const int mr = get<0>(c) < m_last ? get<0>(c) : m_last;
    tCrD(i) = tCrD(i) * sa[mr * sa_stride] * sb[get<1>(c) * sb_stride];
  }
  TOut *Cshm = reinterpret_cast<TOut *>(smem_raw + ismem_read * Config::kStageBytesA);
  auto sC = make_tensor(make_smem_ptr(Cshm), SmemLayoutC{});

  auto r2s_tiled_copy_c = make_tiled_copy_C(R2SCopyAtomC{}, tiled_mma);
  auto r2s_thr_copy_c = r2s_tiled_copy_c.get_slice(idx);
  auto tCrC_r2s = r2s_thr_copy_c.retile_S(tCrD);
  auto tCsC_r2s = r2s_thr_copy_c.partition_D(sC);

  S2GCopyC s2g_tiled_copy_c;
  auto s2g_thr_copy_c = s2g_tiled_copy_c.get_thread_slice(idx);
  auto tCsC_s2g = s2g_thr_copy_c.partition_S(sC);
  auto tCgC_s2g = s2g_thr_copy_c.partition_D(gD);

  auto tCgC_s2gx = group_modes<1, 3>(tCgC_s2g);
  auto tCrC_r2sx = group_modes<1, 3>(tCrC_r2s);
  auto tCcC_s2gx = group_modes<1, 3>(s2g_thr_copy_c.partition_D(gcD));
  Tensor tCpC = make_tensor<bool>(make_shape(size<0>(tCgC_s2gx), size<1>(tCgC_s2gx)),
                                  Stride<_0, _1>{});
#pragma unroll
  for (int i = 0; i < size<1>(tCgC_s2gx); ++i) {
    tCpC(0, i) = get<0>(tCcC_s2gx(0, i)) < m;
  }

  int step = size<3>(tCsC_r2s);
#pragma unroll
  for (int i = 0; i < size<1>(tCrC_r2sx); i += step) {
#pragma unroll
    for (int j = 0; j < step; ++j) {
      auto src = tCrC_r2sx(_, i + j);
      auto t = make_tensor_like<TOut>(src);
#pragma unroll
      for (int e = 0; e < size(src); ++e) {
        t(e) = TOut(src(e));
      }
      cute::copy(r2s_tiled_copy_c, t, tCsC_r2s(_, 0, 0, j));
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < step; ++j) {
      cute::copy_if(s2g_tiled_copy_c, tCpC(_, i + j), tCsC_s2g(_, 0, 0, j), tCgC_s2gx(_, i + j));
    }
    __syncthreads();
  }
}
template <typename Config, bool kGather = false, bool kWriteAct = false, bool kSwiglu = false>
__global__ void __launch_bounds__(Config::kThreadNum)
gemm_fp8_blockwise_tn(void *Dptr, const void *Aptr, const void *Bptr,
                      const float *sa, const float *sb, int m, int n, int k, int m_fast,
                      const int *row_map = nullptr, const int *expert_ids = nullptr,
                      int a_rows = 0, void *act_f8 = nullptr, float *act_scale = nullptr,
                      int act_groups = 0) {
  using namespace cute;
  using TIn = typename Config::TIn;
  using TOut = typename Config::TOut;
  using SmemLayoutA = typename Config::SmemLayoutA;
  using SmemLayoutB = typename Config::SmemLayoutB;
  using SmemLayoutC = typename Config::SmemLayoutC;
  using TiledMMA = typename Config::MMA;
  using S2RCopyAtomA = typename Config::S2RCopyAtomA;
  using S2RCopyAtomB = typename Config::S2RCopyAtomB;
  using G2SCopyA = typename Config::G2SCopyA;
  using G2SCopyB = typename Config::G2SCopyB;
  using R2SCopyAtomC = typename Config::R2SCopyAtomC;
  using S2GCopyC = typename Config::S2GCopyC;

  constexpr int kTileM = Config::kTileM;
  constexpr int kTileN = Config::kTileN;
  constexpr int kTileK = Config::kTileK;
  constexpr int kStage = Config::kStage;
  constexpr int kScaleBlk = 128;
  static_assert(Config::kPromoteSteps == kTileK / 32,
                "blockwise kernel promotes exactly at k-tile boundaries");
  static_assert(kScaleBlk % kTileK == 0, "scale block must be a whole number of k-tiles");

  extern __shared__ __align__(128) char smem_raw[];
  TIn *Ashm = reinterpret_cast<TIn *>(smem_raw);
  TIn *Bshm = Ashm + cute::cosize(SmemLayoutA{});

  int idx = threadIdx.x;
  int ix = m_fast ? blockIdx.y : blockIdx.x;   // N tile
  int iy = m_fast ? blockIdx.x : blockIdx.y;   // M tile
  const int kb_stride = k / kScaleBlk;   // columns of both scale tensors
  if constexpr (kGather) {
    const int e = expert_ids[iy];
    Bptr = static_cast<const void *>(static_cast<const TIn *>(Bptr) + size_t(e) * n * k);
    sb += size_t(e) * size_t((n + kScaleBlk - 1) / kScaleBlk) * size_t(kb_stride);
  }
  auto A = [&] {
    if constexpr (kGather) {
      return example::make_gather_tensor(
          make_gmem_ptr(static_cast<const TIn *>(Aptr)), make_shape(m, k),
          make_stride(k, Int<1>{}),
          fp8cfg::SafeTokenGather{example::IndexedGather<int>{row_map}});
    } else {
      return make_tensor(make_gmem_ptr(static_cast<const TIn *>(Aptr)), make_shape(m, k),
                         make_stride(k, Int<1>{}));
    }
  }();
  Tensor B = make_tensor(make_gmem_ptr((const TIn *)Bptr),
                         make_shape(kSwiglu ? 2 * n : n, k), make_stride(k, Int<1>{}));
  Tensor D = make_tensor(make_gmem_ptr((TOut *)Dptr), make_shape(m, n), make_stride(n, Int<1>{}));

  Tensor gA = local_tile(A, make_tile(Int<kTileM>{}, Int<kTileK>{}), make_coord(iy, _));
  constexpr int kOutN = Config::kTileN;
  Tensor gB = local_tile(B, make_tile(Int<kOutN>{}, Int<kTileK>{}), make_coord(ix, _));
  Tensor gB2 = local_tile(B, make_tile(Int<kOutN>{}, Int<kTileK>{}),
                          make_coord(ix + (kSwiglu ? n / kOutN : 0), _));
  Tensor gD = local_tile(D, make_tile(Int<kTileM>{}, Int<kOutN>{}), make_coord(iy, ix));
  Tensor cD = make_identity_tensor(make_shape(m, n));
  Tensor gcD = local_tile(cD, make_tile(Int<kTileM>{}, Int<kOutN>{}), make_coord(iy, ix));

  auto sA = make_tensor(make_smem_ptr(Ashm), SmemLayoutA{});
  auto sB = make_tensor(make_smem_ptr(Bshm), SmemLayoutB{});
  auto sB2 = [&] {
    if constexpr (kSwiglu) {
      return make_tensor(make_smem_ptr(Bshm + cute::cosize(SmemLayoutB{})), SmemLayoutB{});
    } else {
      return sB;
    }
  }();

  TiledMMA tiled_mma;
  auto thr_mma = tiled_mma.get_slice(idx);
  auto tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));
  auto tCrB = thr_mma.partition_fragment_B(gB(_, _, 0));
  auto tCrB2 = thr_mma.partition_fragment_B(gB2(_, _, 0));
  auto tCrD = thr_mma.partition_fragment_C(gD);            // final fp32 accumulator
  auto tCrAcc = thr_mma.partition_fragment_C(gD);          // tensor-core scratch (rule 4)
  auto tCcD = thr_mma.partition_C(gcD);                    // (m, n) coordinate per element
  clear(tCrD);
  clear(tCrAcc);
  auto tCrD2 = [&] {
    if constexpr (kSwiglu) return thr_mma.partition_fragment_C(gD);
    else return make_tensor<float>(Layout<_0>{});
  }();
  auto tCrAcc2 = [&] {
    if constexpr (kSwiglu) return thr_mma.partition_fragment_C(gD);
    else return make_tensor<float>(Layout<_0>{});
  }();
  if constexpr (kSwiglu) {
    clear(tCrD2);
    clear(tCrAcc2);
  }

  auto s2r_tiled_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
  auto s2r_thr_copy_a = s2r_tiled_copy_a.get_slice(idx);
  auto tAsA = s2r_thr_copy_a.partition_S(sA);
  auto tCrA_view = s2r_thr_copy_a.retile_D(tCrA);

  auto s2r_tiled_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma);
  auto s2r_thr_copy_b = s2r_tiled_copy_b.get_slice(idx);
  auto tBsB = s2r_thr_copy_b.partition_S(sB);
  auto tCrB_view = s2r_thr_copy_b.retile_D(tCrB);
  auto tCrB2_view = s2r_thr_copy_b.retile_D(tCrB2);
  auto tBsB2 = s2r_thr_copy_b.partition_S(sB2);

  G2SCopyA g2s_tiled_copy_a;
  auto g2s_thr_copy_a = g2s_tiled_copy_a.get_slice(idx);
  auto tAgA_copy = g2s_thr_copy_a.partition_S(gA);
  auto tAsA_copy = g2s_thr_copy_a.partition_D(sA);

  G2SCopyB g2s_tiled_copy_b;
  auto g2s_thr_copy_b = g2s_tiled_copy_b.get_slice(idx);
  auto tBgB_copy = g2s_thr_copy_b.partition_S(gB);
  auto tBsB_copy = g2s_thr_copy_b.partition_D(sB);
  auto tBgB2_copy = g2s_thr_copy_b.partition_S(gB2);
  auto tBsB2_copy = g2s_thr_copy_b.partition_D(sB2);
  Tensor cA = make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileK>{}));
  Tensor tAcA = g2s_thr_copy_a.partition_S(cA);
  Tensor tApA = make_tensor<bool>(make_shape(size<1>(tAsA_copy), size<2>(tAsA_copy)),
                                  Stride<_1, _0>{});
  const int residue_m = m - iy * kTileM;
#pragma unroll
  for (int mi = 0; mi < size<0>(tApA); ++mi) {
    const int local_row = get<0>(tAcA(0, mi, 0));
    if constexpr (kGather) {
      tApA(mi, 0) = row_map[iy * kTileM + local_row] >= 0;
    } else {
      tApA(mi, 0) = local_row < residue_m;
    }
  }
  auto copy_a_tile = [&](int src_tile, int dst_stage) {
    cute::copy_if(g2s_tiled_copy_a, tApA, tAgA_copy(_, _, _, src_tile),
                  tAsA_copy(_, _, _, dst_stage));
  };

  const int ntile = k / kTileK;
  int itile_to_read = 0;
  int ismem_read = 0;
  int ismem_write = 0;

#pragma unroll
  for (int istage = 0; istage < kStage - 1; ++istage) {
    const int source_tile = istage < ntile ? istage : ntile - 1;
    copy_a_tile(source_tile, istage);
    cute::copy(g2s_tiled_copy_b, tBgB_copy(_, _, _, source_tile), tBsB_copy(_, _, _, istage));
    if constexpr (kSwiglu) {
      cute::copy(g2s_tiled_copy_b, tBgB2_copy(_, _, _, source_tile), tBsB2_copy(_, _, _, istage));
    }
    cp_async_fence();
    ++itile_to_read;
    ++ismem_write;
  }
  cp_async_wait<kStage - 2>();
  __syncthreads();

  int ik = 0;
  cute::copy(s2r_tiled_copy_a, tAsA(_, _, ik, ismem_read), tCrA_view(_, _, ik));
  cute::copy(s2r_tiled_copy_b, tBsB(_, _, ik, ismem_read), tCrB_view(_, _, ik));
  if constexpr (kSwiglu) {
    cute::copy(s2r_tiled_copy_b, tBsB2(_, _, ik, ismem_read), tCrB2_view(_, _, ik));
  }

#pragma unroll 1
  for (int itile = 0; itile < ntile; ++itile) {
    int nk = size<2>(tCrA);
#pragma unroll
    for (int ik = 0; ik < nk; ++ik) {
      int ik_next = (ik + 1) % nk;
      if (ik == nk - 1) {
        cp_async_wait<kStage - 2>();
        __syncthreads();
        ismem_read = (ismem_read + 1) % kStage;
      }
      cute::copy(s2r_tiled_copy_a, tAsA(_, _, ik_next, ismem_read), tCrA_view(_, _, ik_next));
      cute::copy(s2r_tiled_copy_b, tBsB(_, _, ik_next, ismem_read), tCrB_view(_, _, ik_next));
      if constexpr (kSwiglu) {
        cute::copy(s2r_tiled_copy_b, tBsB2(_, _, ik_next, ismem_read), tCrB2_view(_, _, ik_next));
      }
      if (ik == 0) {
        if (itile_to_read < ntile) {
          copy_a_tile(itile_to_read, ismem_write);
          cute::copy(g2s_tiled_copy_b, tBgB_copy(_, _, _, itile_to_read), tBsB_copy(_, _, _, ismem_write));
          if constexpr (kSwiglu) {
            cute::copy(g2s_tiled_copy_b, tBgB2_copy(_, _, _, itile_to_read), tBsB2_copy(_, _, _, ismem_write));
          }
          ++itile_to_read;
          ismem_write = (ismem_write + 1) % kStage;
        }
        cp_async_fence();
      }
      cute::gemm(tiled_mma, tCrAcc, tCrA(_, _, ik), tCrB(_, _, ik), tCrAcc);
      if constexpr (kSwiglu) {
        cute::gemm(tiled_mma, tCrAcc2, tCrA(_, _, ik), tCrB2(_, _, ik), tCrAcc2);
      }
    }
    {
      const int kb = (itile * kTileK) / kScaleBlk;
      const float *sa_kb = sa + kb;   // sa[m, kb] at m * kb_stride + kb
      const float *sb_kb = sb + kb;   // sb[nb, kb] at nb * kb_stride + kb
      const int m_last = m - 1;
#pragma unroll
      for (int i = 0; i < size(tCrD); ++i) {
        auto c = tCcD(i);
        int mr = get<0>(c) < m_last ? get<0>(c) : m_last;
        if constexpr (kGather) {
          const int tok = row_map[mr];   // mr is already the clamped global row
          mr = tok < 0 ? 0 : tok;        // padded rows carry a zero accumulator; any row works
        }
        const float s = __ldg(sa_kb + mr * kb_stride) *
                        __ldg(sb_kb + (get<1>(c) / kScaleBlk) * kb_stride);
        tCrD(i) = fmaf(tCrAcc(i), s, tCrD(i));
      }
      clear(tCrAcc);
      if constexpr (kSwiglu) {
        const int up_off = n;
#pragma unroll
        for (int i = 0; i < size(tCrD); ++i) {
          const int mr = get<0>(tCcD(i)) < m_last ? get<0>(tCcD(i)) : m_last;
          const float s = __ldg(sa_kb + mr * kb_stride) *
                          __ldg(sb_kb + ((up_off + get<1>(tCcD(i))) / kScaleBlk) * kb_stride);
          tCrD2(i) = fmaf(tCrAcc2(i), s, tCrD2(i));
        }
        clear(tCrAcc2);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  if constexpr (kWriteAct) {
    static_assert(kWriteAct ? (Config::kTileN % kScaleBlk == 0) : true,
                  "B2 output group is 128 columns; kTileN must be a multiple of 128");
    __shared__ float row_amax_s[128];
    float *row_amax = row_amax_s;
    if (idx == 0) {
#pragma unroll
      for (int r = 0; r < Config::kTileM; ++r) row_amax[r] = 0.0f;
    }
    __syncthreads();
    if constexpr (kSwiglu) {
#pragma unroll
      for (int i = 0; i < size(tCrD); ++i) {
        const float g = tCrD(i), u = tCrD2(i);
        tCrD(i) = (g / (1.0f + __expf(-g))) * u;
      }
    }
    const int row_base = iy * Config::kTileM;
#pragma unroll
    for (int i = 0; i < size(tCrD); ++i) {
      const int lr = get<0>(tCcD(i)) - row_base;
      if (lr >= 0 && lr < Config::kTileM && get<0>(tCcD(i)) < m) {
        atomicMax(reinterpret_cast<int *>(row_amax + lr),
                  __float_as_int(fabsf(tCrD(i))));
      }
    }
    __syncthreads();
    {
      TOut *Cshm = reinterpret_cast<TOut *>(smem_raw + ismem_read * Config::kStageBytesA);
      auto sC = make_tensor(make_smem_ptr(Cshm), SmemLayoutC{});
      auto r2s_tiled_copy_c = make_tiled_copy_C(R2SCopyAtomC{}, tiled_mma);
      auto r2s_thr_copy_c = r2s_tiled_copy_c.get_slice(idx);
      auto tCrC_r2s = r2s_thr_copy_c.retile_S(tCrD);
      auto tCsC_r2s = r2s_thr_copy_c.partition_D(sC);
      S2GCopyC s2g_tiled_copy_c;
      auto s2g_thr_copy_c = s2g_tiled_copy_c.get_thread_slice(idx);
      auto tCsC_s2g = s2g_thr_copy_c.partition_S(sC);
      auto tCrC_r2sx = group_modes<1, 3>(tCrC_r2s);
      auto tCcC_s2gx = group_modes<1, 3>(s2g_thr_copy_c.partition_D(gcD));
      int step = size<3>(tCsC_r2s);
#pragma unroll
      for (int i = 0; i < size<1>(tCrC_r2sx); i += step) {
#pragma unroll
        for (int j = 0; j < step; ++j) {
          auto src = tCrC_r2sx(_, i + j);
          auto t = make_tensor_like<TOut>(src);
#pragma unroll
          for (int e = 0; e < size(src); ++e) {
            t(e) = TOut(src(e));
          }
          cute::copy(r2s_tiled_copy_c, t, tCsC_r2s(_, 0, 0, j));
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < step; ++j) {
          auto s_sub = tCsC_s2g(_, 0, 0, j);
          auto c_sub = tCcC_s2gx(_, i + j);
          static_assert(Config::kS2GVec == 8, "FP8 output stores eight contiguous columns");
          CUTE_STATIC_ASSERT_V(size(c_sub) == Int<8>{});
          const auto coord = c_sub(0);
          const int mr = get<0>(coord);
          if (mr < m) {
            const float scale = fmaxf(row_amax[mr - row_base], 1e-12f) / 448.0f;
            cutlass::Array<float, 8> values;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              values[e] = static_cast<float>(s_sub(e)) / scale;
            }
            auto packed = cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 8>{}(values);
            auto src = make_tensor(make_rmem_ptr(packed.data()), Layout<_8>{});
            auto dst = make_tensor(
                make_gmem_ptr(static_cast<cutlass::float_e4m3_t *>(act_f8) +
                              size_t(mr) * n + get<1>(coord)), Layout<_8>{});
            cute::copy(Copy_Atom<UniversalCopy<cute::uint64_t>, cutlass::float_e4m3_t>{}, src, dst);
          }
        }
        __syncthreads();
      }
    }
    if (idx < Config::kTileM && row_base + idx < m) {
      const float scale = fmaxf(row_amax[idx], 1e-12f) / 448.0f;
      act_scale[size_t(row_base + idx) * act_groups + ix] = scale;
    }
    return;
  }

  TOut *Cshm = reinterpret_cast<TOut *>(smem_raw + ismem_read * Config::kStageBytesA);
  auto sC = make_tensor(make_smem_ptr(Cshm), SmemLayoutC{});

  auto r2s_tiled_copy_c = make_tiled_copy_C(R2SCopyAtomC{}, tiled_mma);
  auto r2s_thr_copy_c = r2s_tiled_copy_c.get_slice(idx);
  auto tCrC_r2s = r2s_thr_copy_c.retile_S(tCrD);
  auto tCsC_r2s = r2s_thr_copy_c.partition_D(sC);

  S2GCopyC s2g_tiled_copy_c;
  auto s2g_thr_copy_c = s2g_tiled_copy_c.get_thread_slice(idx);
  auto tCsC_s2g = s2g_thr_copy_c.partition_S(sC);
  auto tCgC_s2g = s2g_thr_copy_c.partition_D(gD);

  auto tCgC_s2gx = group_modes<1, 3>(tCgC_s2g);
  auto tCrC_r2sx = group_modes<1, 3>(tCrC_r2s);
  auto tCcC_s2gx = group_modes<1, 3>(s2g_thr_copy_c.partition_D(gcD));
  Tensor tCpC = make_tensor<bool>(make_shape(size<0>(tCgC_s2gx), size<1>(tCgC_s2gx)),
                                  Stride<_0, _1>{});
#pragma unroll
  for (int i = 0; i < size<1>(tCgC_s2gx); ++i) {
    tCpC(0, i) = get<0>(tCcC_s2gx(0, i)) < m;
  }

  int step = size<3>(tCsC_r2s);
#pragma unroll
  for (int i = 0; i < size<1>(tCrC_r2sx); i += step) {
#pragma unroll
    for (int j = 0; j < step; ++j) {
      auto src = tCrC_r2sx(_, i + j);
      auto t = make_tensor_like<TOut>(src);
#pragma unroll
      for (int e = 0; e < size(src); ++e) {
        t(e) = TOut(src(e));
      }
      cute::copy(r2s_tiled_copy_c, t, tCsC_r2s(_, 0, 0, j));
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < step; ++j) {
      cute::copy_if(s2g_tiled_copy_c, tCpC(_, i + j), tCsC_s2g(_, 0, 0, j), tCgC_s2gx(_, i + j));
    }
    __syncthreads();
  }
}
template <typename Config, auto Kern, int kShmBytes = Config::kShmSize>
static inline void ensure_smem_cap() {
  static thread_local std::vector<bool> configured;
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  if (configured.size() <= size_t(device)) configured.resize(device + 1, false);
  if (!configured[device]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(Kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kShmBytes));
    configured[device] = true;
  }
}
inline bool prefer_m_fast(int m, int n, int k, int tile_m, int tile_n) {
  static thread_local std::vector<int> l2_by_device;
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  if (l2_by_device.size() <= size_t(device)) l2_by_device.resize(device + 1, 0);
  if (l2_by_device[device] == 0) {
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&l2_by_device[device], cudaDevAttrL2CacheSize, device));
  }
  const size_t l2_bytes = size_t(l2_by_device[device]);
  const int m_blocks = (m + tile_m - 1) / tile_m;
  const int n_blocks = n / tile_n;
  return m_blocks > 1 && n_blocks <= 65535 && size_t(n) * size_t(k) > l2_bytes;
}

inline void check_fp8_inputs(const torch::Tensor &a, const torch::Tensor &b,
                             const torch::Tensor &sa, const torch::Tensor &sb,
                             bool grouped) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == (grouped ? 3 : 2),
              "A must be rank 2; B must be rank ", grouped ? 3 : 2);
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && sa.is_cuda() && sb.is_cuda(),
              "inputs and scales must be CUDA tensors");
  TORCH_CHECK(b.device() == a.device() && sa.device() == a.device() && sb.device() == a.device(),
              "inputs and scales must be on the same CUDA device");
  TORCH_CHECK(a.size(0) > 0 && a.size(1) > 0 && b.numel() > 0,
              "GEMM dimensions must be positive");
}

inline void check_fp8_output(const torch::Tensor &out, const torch::Tensor &a) {
  TORCH_CHECK(out.is_cuda() && out.device() == a.device(),
              "output must be on the same CUDA device as A");
  TORCH_CHECK(out.dim() == 2, "output must be rank 2");
}

inline void check_fp8_output_overlap(const torch::Tensor &out, const torch::Tensor &a,
                                      const torch::Tensor &b, const torch::Tensor &sa,
                                      const torch::Tensor &sb) {
  at::assert_no_overlap(out, a);
  at::assert_no_overlap(out, b);
  at::assert_no_overlap(out, sa);
  at::assert_no_overlap(out, sb);
}

inline void check_fp8_routing(const torch::Tensor &slots, const torch::Tensor &experts,
                              const torch::Tensor &a) {
  TORCH_CHECK(slots.dim() == 1 && experts.dim() == 1 && slots.numel() > 0,
              "routing tensors must be nonempty rank-1 tensors");
  TORCH_CHECK(slots.is_cuda() && experts.is_cuda() && slots.device() == a.device() &&
              experts.device() == a.device(), "routing tensors must be on A's CUDA device");
}
template <typename Config>
inline void launch_gemm_fp8(torch::Tensor &d, const torch::Tensor &a, const torch::Tensor &b,
                            const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                            int force_m_fast = -1) {
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_output(d, a);
  check_fp8_output_overlap(d, a, b, scale_a, scale_b);
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "gemm_fp8 expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.is_contiguous() && b.is_contiguous(),
              "gemm_fp8 expects contiguous CUDA tensors; A is (M,K), B is (N,K)");
  TORCH_CHECK(b.size(1) == k, "K mismatch: A is (", m, ",", k, "), B is (", n, ",", b.size(1), ")");
  TORCH_CHECK(m > 0 && n % Config::kTileN == 0 && k % Config::kTileK == 0,
              "gemm_fp8 requires M>0 (any M -- predicated), N%", Config::kTileN, "==0, K%",
              Config::kTileK, "==0; got ", m, "x", n, "x", k);
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_b.scalar_type() == at::kFloat &&
              scale_a.is_cuda() && scale_b.is_cuda() && scale_a.is_contiguous() && scale_b.is_contiguous(),
              "scales must be contiguous float32 CUDA tensors");
  TORCH_CHECK(scale_a.numel() == 1 || scale_a.numel() == m,
              "scale_a must have 1 (per-tensor) or M (per-row) elements, got ", scale_a.numel());
  TORCH_CHECK(scale_b.numel() == 1 || scale_b.numel() == n,
              "scale_b must have 1 (per-tensor) or N (per-column) elements, got ", scale_b.numel());
  TORCH_CHECK(d.scalar_type() == at::kBFloat16 && d.size(0) == m && d.size(1) == n && d.is_contiguous(),
              "output must be a contiguous bf16 (M,N) tensor");

  auto kern = gemm_fp8_tn<Config>;
  ensure_smem_cap<Config, gemm_fp8_tn<Config>>();
  const int n_blocks = n / Config::kTileN;
  const int m_blocks = (m + Config::kTileM - 1) / Config::kTileM;
  const int m_fast = force_m_fast >= 0
                         ? force_m_fast
                         : prefer_m_fast(m, n, k, Config::kTileM, Config::kTileN);
  dim3 grid(m_fast ? m_blocks : n_blocks, m_fast ? n_blocks : m_blocks);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize, c10::cuda::getCurrentCUDAStream()>>>(
      d.data_ptr(), a.data_ptr(), b.data_ptr(),
      scale_a.data_ptr<float>(), scale_a.numel() == 1 ? 0 : 1,
      scale_b.data_ptr<float>(), scale_b.numel() == 1 ? 0 : 1, m, n, k, m_fast);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename Config>
inline void launch_gemm_fp8_blockwise(torch::Tensor &d, const torch::Tensor &a,
                                      const torch::Tensor &b, const torch::Tensor &scale_a,
                                      const torch::Tensor &scale_b, int force_m_fast = -1) {
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_output(d, a);
  check_fp8_output_overlap(d, a, b, scale_a, scale_b);
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "gemm_fp8_blockwise expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.is_contiguous() && b.is_contiguous(),
              "gemm_fp8_blockwise expects contiguous CUDA tensors; A is (M,K), B is (N,K)");
  TORCH_CHECK(b.size(1) == k, "K mismatch: A is (", m, ",", k, "), B is (", n, ",", b.size(1), ")");
  TORCH_CHECK(k % 128 == 0, "blockwise scales use 128-wide K groups; K=", k, " is not a multiple");
  TORCH_CHECK(m > 0 && n % Config::kTileN == 0 && k % Config::kTileK == 0,
              "gemm_fp8_blockwise requires M>0 (any M -- predicated), N%", Config::kTileN,
              "==0, K%", Config::kTileK, "==0; got ", m, "x", n, "x", k);
  const int kb = k / 128, nb = (n + 127) / 128;
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.is_cuda() && scale_a.is_contiguous() &&
              scale_a.dim() == 2 && scale_a.size(0) == m && scale_a.size(1) == kb,
              "scale_a must be a contiguous float32 (M, K/128) tensor, got ", scale_a.sizes());
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat && scale_b.is_cuda() && scale_b.is_contiguous() &&
              scale_b.dim() == 2 && scale_b.size(0) == nb && scale_b.size(1) == kb,
              "scale_b must be a contiguous float32 (ceil(N/128), K/128) tensor, got ", scale_b.sizes());
  TORCH_CHECK(d.scalar_type() == at::kBFloat16 && d.size(0) == m && d.size(1) == n && d.is_contiguous(),
              "output must be a contiguous bf16 (M,N) tensor");

  auto kern = gemm_fp8_blockwise_tn<Config>;
  ensure_smem_cap<Config, gemm_fp8_blockwise_tn<Config>>();
  const int n_blocks = n / Config::kTileN;
  const int m_blocks = (m + Config::kTileM - 1) / Config::kTileM;
  const int m_fast = force_m_fast >= 0
                         ? force_m_fast
                         : prefer_m_fast(m, n, k, Config::kTileM, Config::kTileN);
  dim3 grid(m_fast ? m_blocks : n_blocks, m_fast ? n_blocks : m_blocks);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize, c10::cuda::getCurrentCUDAStream()>>>(
      d.data_ptr(), a.data_ptr(), b.data_ptr(),
      scale_a.data_ptr<float>(), scale_b.data_ptr<float>(), m, n, k, m_fast,
      nullptr, nullptr, m, /*act_f8=*/nullptr, /*act_scale=*/nullptr, /*act_groups=*/0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename Config>
inline void launch_gemm_fp8_moe(torch::Tensor &d, const torch::Tensor &a, const torch::Tensor &b,
                                const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                                const torch::Tensor &sorted_token_ids,
                                const torch::Tensor &expert_ids, int force_m_fast = -1) {
  check_fp8_inputs(a, b, scale_a, scale_b, true);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_output(d, a);
  check_fp8_routing(sorted_token_ids, expert_ids, a);
  check_fp8_output_overlap(d, a, b, scale_a, scale_b);
  at::assert_no_overlap(d, sorted_token_ids);
  at::assert_no_overlap(d, expert_ids);
  const int t = a.size(0), k = a.size(1), e = b.size(0), n = b.size(1), p = sorted_token_ids.size(0);
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "moe gemm expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && b.is_cuda() && b.is_contiguous() && b.dim() == 3,
              "moe gemm expects contiguous CUDA tensors; a is (T,K), b is (E,N,K)");
  TORCH_CHECK(b.size(2) == k, "K mismatch: a is (", t, ",", k, "), b is (", e, ",", n, ",",
              b.size(2), ")");
  TORCH_CHECK(k % 128 == 0, "blockwise scales use 128-wide K groups; K=", k, " is not a multiple");
  TORCH_CHECK(n % Config::kTileN == 0 && k % Config::kTileK == 0,
              "moe gemm requires N%", Config::kTileN, "==0 and K%", Config::kTileK, "==0; got N=",
              n, " K=", k);
  TORCH_CHECK(p % Config::kTileM == 0,
              "sorted_token_ids length ", p, " must be a multiple of the tile's block size ",
              Config::kTileM, " -- align with this block size upstream");
  TORCH_CHECK(expert_ids.numel() == p / Config::kTileM,
              "expert_ids must have one entry per M block: expected ", p / Config::kTileM,
              ", got ", expert_ids.numel());
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt && expert_ids.scalar_type() == at::kInt &&
              sorted_token_ids.is_contiguous() && expert_ids.is_contiguous(),
              "sorted_token_ids and expert_ids must be contiguous int32");
  const int kb = k / 128, nb = (n + 127) / 128;
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.dim() == 2 &&
              scale_a.size(0) == t && scale_a.size(1) == kb && scale_a.is_contiguous(),
              "scale_a must be a contiguous float32 (T, K/128) tensor, got ", scale_a.sizes());
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat && scale_b.dim() == 3 && scale_b.size(0) == e &&
              scale_b.size(1) == nb && scale_b.size(2) == kb && scale_b.is_contiguous(),
              "scale_b must be a contiguous float32 (E, ceil(N/128), K/128) tensor, got ",
              scale_b.sizes());
  TORCH_CHECK(d.scalar_type() == at::kBFloat16 && d.dim() == 2 && d.size(0) == p &&
              d.size(1) == n && d.is_contiguous(),
              "out must be a contiguous bf16 (P, N) tensor");

  auto kern = gemm_fp8_blockwise_tn<Config, true>;
  ensure_smem_cap<Config, gemm_fp8_blockwise_tn<Config, true>>();
  const int n_blocks = n / Config::kTileN, m_blocks = p / Config::kTileM;
  const int m_fast = force_m_fast >= 0 ? force_m_fast
                                       : prefer_m_fast(p, n, k, Config::kTileM, Config::kTileN);
  dim3 grid(m_fast ? m_blocks : n_blocks, m_fast ? n_blocks : m_blocks);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize, c10::cuda::getCurrentCUDAStream()>>>(
      d.data_ptr(), a.data_ptr(), b.data_ptr(), scale_a.data_ptr<float>(),
      scale_b.data_ptr<float>(), p, n, k, m_fast, sorted_token_ids.data_ptr<int>(),
      expert_ids.data_ptr<int>(), t, /*act_f8=*/nullptr, /*act_scale=*/nullptr, /*act_groups=*/0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename Config>
inline void launch_gemm_fp8_act(torch::Tensor &act, torch::Tensor &act_scale,
                                const torch::Tensor &a, const torch::Tensor &b,
                                const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                                int force_m_fast = -1) {
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_output(act, a);
  check_fp8_output(act_scale, a);
  check_fp8_output_overlap(act, a, b, scale_a, scale_b);
  check_fp8_output_overlap(act_scale, a, b, scale_a, scale_b);
  at::assert_no_overlap(act, act_scale);
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "gemm_fp8_act expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && b.is_cuda() && b.is_contiguous(),
              "gemm_fp8_act expects contiguous CUDA tensors; A is (M,K), B is (N,K)");
  TORCH_CHECK(b.size(1) == k, "K mismatch: A is (", m, ",", k, "), B is (", n, ",", b.size(1), ")");
  TORCH_CHECK(k % 128 == 0, "blockwise scales use 128-wide K groups; K=", k, " is not a multiple");
  TORCH_CHECK(n % Config::kTileN == 0 && Config::kTileN == 128 && k % Config::kTileK == 0,
              "gemm_fp8_act requires N%128==0 and K%", Config::kTileK, "==0; got N=", n, " K=", k);
  const int kb = k / 128, ng = n / 128;
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.dim() == 2 &&
              scale_a.size(0) == m && scale_a.size(1) == kb && scale_a.is_contiguous(),
              "scale_a must be a contiguous float32 (M, K/128) tensor, got ", scale_a.sizes());
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat && scale_b.dim() == 2 &&
              scale_b.size(0) == ng && scale_b.size(1) == kb && scale_b.is_contiguous(),
              "scale_b must be a contiguous float32 (N/128, K/128) tensor, got ", scale_b.sizes());
  TORCH_CHECK(act.scalar_type() == at::kFloat8_e4m3fn && act.is_cuda() && act.size(0) == m &&
              act.size(1) == n && act.is_contiguous(),
              "act must be a contiguous float8_e4m3fn CUDA (M,N) tensor");
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.is_cuda() &&
              act_scale.dim() == 2 && act_scale.size(0) == m && act_scale.size(1) == ng &&
              act_scale.is_contiguous(),
              "act_scale must be a contiguous float32 CUDA (M, N/128) tensor");

  auto kern = gemm_fp8_blockwise_tn<Config, false, true>;
  ensure_smem_cap<Config, gemm_fp8_blockwise_tn<Config, false, true>>();
  const int n_blocks = n / Config::kTileN, m_blocks = (m + Config::kTileM - 1) / Config::kTileM;
  const int m_fast = force_m_fast >= 0 ? force_m_fast
                                       : prefer_m_fast(m, n, k, Config::kTileM, Config::kTileN);
  dim3 grid(m_fast ? m_blocks : n_blocks, m_fast ? n_blocks : m_blocks);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize, c10::cuda::getCurrentCUDAStream()>>>(
      /*Dptr=*/nullptr, a.data_ptr(), b.data_ptr(), scale_a.data_ptr<float>(),
      scale_b.data_ptr<float>(), m, n, k, m_fast,
      /*row_map=*/nullptr, /*expert_ids=*/nullptr, /*a_rows=*/m,
      act.data_ptr(), act_scale.data_ptr<float>(), ng);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename Config>
inline void launch_gemm_fp8_swiglu_act(torch::Tensor &act, torch::Tensor &act_scale,
                                       const torch::Tensor &a, const torch::Tensor &b,
                                       const torch::Tensor &scale_a, const torch::Tensor &scale_b) {
  check_fp8_inputs(a, b, scale_a, scale_b, false);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_output(act, a);
  check_fp8_output(act_scale, a);
  check_fp8_output_overlap(act, a, b, scale_a, scale_b);
  check_fp8_output_overlap(act_scale, a, b, scale_a, scale_b);
  at::assert_no_overlap(act, act_scale);
  const int m = a.size(0), k = a.size(1), n = b.size(0) / 2;   // output F = B rows / 2
  TORCH_CHECK(b.size(0) % 2 == 0, "SwiGLU B rows must be even");
  const int n_full = b.size(0);                                 // B = [2F, K]
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "gemm_fp8_swiglu_act expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && b.is_cuda() && b.is_contiguous(),
              "gemm_fp8_swiglu_act expects contiguous CUDA tensors; A (M,K), B (2F,K)");
  TORCH_CHECK(b.size(1) == k && k % 128 == 0, "K=", k, " must be a multiple of 128");
  TORCH_CHECK(n % Config::kTileN == 0, "F=", n, " must be a multiple of the tile width ",
              Config::kTileN, " (B is the fused [2F, K] projection, 2F=", n_full, ")");
  const int kb = k / 128, ng = n / 128;
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.dim() == 2 &&
              scale_a.size(0) == m && scale_a.size(1) == kb && scale_a.is_contiguous(),
              "scale_a must be a contiguous float32 (M, K/128) tensor");
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat && scale_b.dim() == 2 &&
              scale_b.size(0) == n_full / 128 && scale_b.size(1) == kb && scale_b.is_contiguous(),
              "scale_b must be a contiguous float32 (2F/128, K/128) tensor");
  TORCH_CHECK(act.scalar_type() == at::kFloat8_e4m3fn && act.is_cuda() && act.size(0) == m &&
              act.size(1) == n && act.is_contiguous(),
              "act must be a contiguous float8_e4m3fn CUDA (M,F) tensor");
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.is_cuda() &&
              act_scale.dim() == 2 && act_scale.size(0) == m && act_scale.size(1) == ng &&
              act_scale.is_contiguous(),
              "act_scale must be a contiguous float32 CUDA (M, F/128) tensor");

  auto kern = gemm_fp8_blockwise_tn<Config, false, true, true>;
  ensure_smem_cap<Config, gemm_fp8_blockwise_tn<Config, false, true, true>, Config::kShmSize2>();
  const int n_blocks = n / Config::kTileN, m_blocks = (m + Config::kTileM - 1) / Config::kTileM;
  const int m_fast = prefer_m_fast(m, n, k, Config::kTileM, Config::kTileN);
  dim3 grid(m_fast ? m_blocks : n_blocks, m_fast ? n_blocks : m_blocks);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize2, c10::cuda::getCurrentCUDAStream()>>>(
      /*Dptr=*/nullptr, a.data_ptr(), b.data_ptr(), scale_a.data_ptr<float>(),
      scale_b.data_ptr<float>(), m, n, k, m_fast,
      /*row_map=*/nullptr, /*expert_ids=*/nullptr, /*a_rows=*/m,
      act.data_ptr(), act_scale.data_ptr<float>(), ng);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename Config>
inline void launch_gemm_fp8_moe_act(torch::Tensor &act, torch::Tensor &act_scale,
                                    const torch::Tensor &a, const torch::Tensor &b,
                                    const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                                    const torch::Tensor &sorted_token_ids,
                                    const torch::Tensor &expert_ids) {
  check_fp8_inputs(a, b, scale_a, scale_b, true);
  const c10::cuda::CUDAGuard device_guard(a.device());
  check_fp8_output(act, a);
  check_fp8_output(act_scale, a);
  check_fp8_routing(sorted_token_ids, expert_ids, a);
  check_fp8_output_overlap(act, a, b, scale_a, scale_b);
  check_fp8_output_overlap(act_scale, a, b, scale_a, scale_b);
  at::assert_no_overlap(act, act_scale);
  at::assert_no_overlap(act, sorted_token_ids);
  at::assert_no_overlap(act, expert_ids);
  at::assert_no_overlap(act_scale, sorted_token_ids);
  at::assert_no_overlap(act_scale, expert_ids);
  const int t = a.size(0), k = a.size(1), e = b.size(0), n = b.size(1), p = sorted_token_ids.size(0);
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "moe gemm_act expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && b.is_cuda() && b.is_contiguous() && b.dim() == 3,
              "moe gemm_act expects contiguous CUDA tensors; a is (T,K), b is (E,N,K)");
  TORCH_CHECK(b.size(2) == k, "K mismatch: a is (", t, ",", k, "), b is (", e, ",", n, ",",
              b.size(2), ")");
  TORCH_CHECK(k % 128 == 0, "blockwise scales use 128-wide K groups; K=", k, " is not a multiple");
  TORCH_CHECK(n % Config::kTileN == 0 && Config::kTileN == 128 && k % Config::kTileK == 0,
              "moe gemm_act requires N%128==0 and K%", Config::kTileK, "==0; got N=", n, " K=", k);
  TORCH_CHECK(p % Config::kTileM == 0,
              "sorted_token_ids length ", p, " must be a multiple of the tile's block size ",
              Config::kTileM, " -- align with this block size upstream");
  TORCH_CHECK(expert_ids.numel() == p / Config::kTileM,
              "expert_ids must have one entry per M block: expected ", p / Config::kTileM,
              ", got ", expert_ids.numel());
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt && expert_ids.scalar_type() == at::kInt &&
              sorted_token_ids.is_contiguous() && expert_ids.is_contiguous(),
              "sorted_token_ids and expert_ids must be contiguous int32");
  const int kb = k / 128, nb = (n + 127) / 128, ng = n / 128;
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.dim() == 2 &&
              scale_a.size(0) == t && scale_a.size(1) == kb && scale_a.is_contiguous(),
              "scale_a must be a contiguous float32 (T, K/128) tensor, got ", scale_a.sizes());
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat && scale_b.dim() == 3 && scale_b.size(0) == e &&
              scale_b.size(1) == nb && scale_b.size(2) == kb && scale_b.is_contiguous(),
              "scale_b must be a contiguous float32 (E, ceil(N/128), K/128) tensor, got ",
              scale_b.sizes());
  TORCH_CHECK(act.scalar_type() == at::kFloat8_e4m3fn && act.is_cuda() && act.dim() == 2 &&
              act.size(0) == p && act.size(1) == n && act.is_contiguous(),
              "act must be a contiguous float8_e4m3fn CUDA (P, N) tensor");
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.is_cuda() &&
              act_scale.dim() == 2 && act_scale.size(0) == p && act_scale.size(1) == ng &&
              act_scale.is_contiguous(),
              "act_scale must be a contiguous float32 CUDA (P, N/128) tensor");

  auto kern = gemm_fp8_blockwise_tn<Config, true, true>;
  ensure_smem_cap<Config, gemm_fp8_blockwise_tn<Config, true, true>>();
  const int n_blocks = n / Config::kTileN, m_blocks = p / Config::kTileM;
  const int m_fast = prefer_m_fast(p, n, k, Config::kTileM, Config::kTileN);
  dim3 grid(m_fast ? m_blocks : n_blocks, m_fast ? n_blocks : m_blocks);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize, c10::cuda::getCurrentCUDAStream()>>>(
      /*Dptr=*/nullptr, a.data_ptr(), b.data_ptr(), scale_a.data_ptr<float>(),
      scale_b.data_ptr<float>(), p, n, k, m_fast, sorted_token_ids.data_ptr<int>(),
      expert_ids.data_ptr<int>(), t, act.data_ptr(), act_scale.data_ptr<float>(), ng);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

