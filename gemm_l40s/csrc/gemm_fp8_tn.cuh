// FP8 (e4m3) GEMM for sm_89:  D[M,N] = (A[M,K] @ B[N,K]^T) * scale_a[M] * scale_b[N]
//
// A, B are OCP float8_e4m3fn, K-contiguous ("TN" like gemm_tn.cu). Accumulation is fp32
// (the only fp8 tensor-core accumulator with usable precision on sm_89), the epilogue applies
// per-tensor or per-row/per-column scales in fp32, and the result is written as bf16.
//
// Structure is deliberately identical to gemm_tn.cu (multi-stage cp.async pipeline, ldmatrix,
// smem-staged epilogue) so the two can be diffed side by side. What changes for 1-byte elements:
//
//   MMA atom       SM89_16x8x32_F32E4M3E4M3F32_TN  -- same operand layouts as the int8 atom
//                  SM80_16x8x32_S32S8S8S32_TN, so ldmatrix.x4 partitions exactly as for int8
//   kTileK         64 (two K=32 atoms per stage, keeps the 2-deep register pipeline)
//   smem swizzle   Swizzle<3,4,3>: byte-for-byte the same permutation gemm_tn.cu gets from
//                  Swizzle<3,3,3> on halfs (M=3 <=> 8 halfs = 16B; for 1-byte elements 16B is
//                  16 elements <=> M=4). ldmatrix reads 16B per thread-row regardless of the
//                  element type, so keeping the byte-level swizzle is what keeps it bank-free.
//   thread layouts derived from the config (docs/DESIGN_RULES.md rule 3), never hard-coded:
//                  G2S covers 16 elements (16B) per thread along K, S2G covers (kMmaPM, kMmaPN)
//   warp grid      a template parameter (rule 2): fp32 accumulators mean acc/thread must stay
//                  <= 128, which for 128x192 needs 8 warps.
//   promotion      the sm_89 fp8 tensor core does NOT accumulate at full fp32 precision: measured
//                  ~2^-13 relative error per mma step against the running sum (the same effect
//                  DeepSeek-V3 documents on H800 and CUTLASS handles in fp8_accumulation.hpp /
//                  mma_multistage_blockwise.h). So the mma writes into a zeroed scratch fragment
//                  that is added into the real fp32 accumulator with plain FADDs. kPromoteSteps:
//                     0   off: accumulate in the tensor core only (fast, ~2^-13 error)
//                     n>0 full-size scratch, promoted every n k-steps of 32 (n=4 <=> 128 K, the
//                         DeepSeek/CUTLASS blockwise granularity; bit-identical to _scaled_mm).
//                         Holds TWO fp32 fragments per thread -- rule 2 must count 2*acc/thread.
//                    -1   per-atom scratch: one 4-register fragment per mma, promoted at once.
//                         Register cost ~0 but 8 ALU ops per mma; measured slower than n=2 on
//                         every shape (bench/data/fp8_sweep.log). Kept for reference.
//                  Measured on L40S, 128x192 8 warps: raw 47.5us, n=2 49.2us (+3.5%, no spill),
//                  n=4 58.1us (spills), per-atom 54.5us. n=2 is the shipped default.
//   M predication  M is arbitrary (decode batch sizes are 1, 7, 33...). The A-operand G2S copy
//                  uses SM80_CP_ASYNC_CACHEGLOBAL_ZFILL driven by copy_if: Copy_Atom::call
//                  detects traits.with(bool) and routes the predicate into cp.async's src_size
//                  operand, so out-of-range rows are zero-filled in smem rather than skipped --
//                  no smem pre-clear, and it composes with the rotating pipeline. Zeroed A rows
//                  make their accumulators exactly 0, so the epilogue only has to suppress the
//                  stores (copy_if on UniversalCopy has no with(bool) -> it skips) and clamp the
//                  per-row scale index so no out-of-range scale is dereferenced.
//                  N and K keep their divisibility contract (N%kTileN, K%64); only M is free.
#pragma once

// Bisection switches for the grouped path. Bit 0: take the dense copy instead of the gather.
// Bit 1: skip the A-scale row remap. Bit 2: skip the expert base offsets.
// With an identity row_map and one expert every one of these is supposed to be a no-op, so any
// bit that changes the answer names the bug.
#ifndef GATHER_DISABLE
#define GATHER_DISABLE 0
#endif
#define GATHER_VIA_DENSE_COPY (GATHER_DISABLE & 1)
#define GATHER_SKIP_REMAP     (GATHER_DISABLE & 2)
#define GATHER_SKIP_PROLOGUE  (GATHER_DISABLE & 4)
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <torch/types.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <type_traits>

#include <cute/tensor.hpp>

namespace fp8cfg {

using namespace cute;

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
  // see header: 0 = off, n>0 = full scratch promoted every n k-steps (32 K each), -1 = per-atom
  static constexpr int kPromoteSteps = kPromoteSteps_;
  static_assert(kPromoteSteps >= -1, "kPromoteSteps: -1 (per-atom), 0 (off) or a positive interval");
  static_assert(kStage >= 2, "pipeline needs at least 2 stages");
  static_assert(kTileK == 64 || kTileK == 128,
                "smem swizzle below is derived for 64- or 128-byte rows (e4m3)");

  // Swizzle<3,4,3> keeps the low 4 bits (16B chunk) and XORs bits [7,10) into bits [4,7), i.e.
  // 8 patterns over 16B chunks -> ldmatrix reads 8 distinct 16B groups.
  //   kTileK=128: a row is exactly 8 chunks, so bits [4,7) are the chunk and [7,10) the row.
  //   kTileK=64:  a row is 4 chunks, so the swizzle spans two rows (the low row bit joins the
  //               chunk field). Both are valid XOR swizzles; correctness is gated by the fp32
  //               reference in bench/bw_tiles.py, not by this reasoning.
  using SmemLayoutAtom = decltype(composition(
      Swizzle<3, 4, 3>{},
      make_layout(make_shape(Int<8>{}, Int<kTileK>{}), make_stride(Int<kTileK>{}, Int<1>{}))));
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
  // rule 2 for fp8: full-scratch promotion holds TWO fp32 fragments; this must stay <= ~128
  static constexpr int kAccRegsPerThread = kAccPerThread * (kPromoteSteps > 0 ? 2 : 1)
                                           + (kPromoteSteps == -1 ? 4 : 0);

  // gmem -> smem: 16 bytes = 16 e4m3 per thread along K
  static constexpr int kG2SVec = 16;
  static constexpr int kG2SThrK = kTileK / kG2SVec;
  static constexpr int kG2SThrM = kThreadNum / kG2SThrK;
  static_assert(kG2SThrM * kG2SThrK == kThreadNum, "G2S layout must cover kThreadNum exactly");
  // the G2S tiler is applied whole; a tile that is not a multiple of it silently reads out of
  // bounds (measured: illegal memory access for 192 rows / 128-row tiler at 16 warps)
  static_assert(kTileM % kG2SThrM == 0 && kTileN % kG2SThrM == 0,
                "kTileM and kTileN must be multiples of the G2S row tiler kThreadNum/(kTileK/16)");
  // A is predicated along M (arbitrary M): ZFILL so out-of-range rows land as zeros in smem.
  // B is not (N keeps its divisibility contract), so it stays on the cheaper non-ZFILL atom.
  using g2s_copy_atom_a =
      Copy_Atom<Copy_Traits<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>>, TIn>;
  using g2s_copy_atom_b =
      Copy_Atom<Copy_Traits<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>>, TIn>;
  using G2SThrLayout = decltype(make_layout(make_shape(Int<kG2SThrM>{}, Int<kG2SThrK>{}),
                                            make_stride(Int<kG2SThrK>{}, Int<1>{})));
  using G2SValLayout = decltype(make_layout(make_shape(Int<1>{}, Int<kG2SVec>{})));
  using G2SCopyA = decltype(make_tiled_copy(g2s_copy_atom_a{}, G2SThrLayout{}, G2SValLayout{}));
  using G2SCopyB = decltype(make_tiled_copy(g2s_copy_atom_b{}, G2SThrLayout{}, G2SValLayout{}));

  // smem -> registers: ldmatrix.x4, 16B per thread-row, 8-bit elements
  using s2r_copy_atom = Copy_Atom<Copy_Traits<SM75_U32x4_LDSM_N>, TIn>;
  using S2RCopyAtomA = s2r_copy_atom;
  using S2RCopyAtomB = s2r_copy_atom;

  // epilogue staging tile in TOut, reusing one pipeline stage of sA
  using SmemLayoutAtomC = decltype(composition(
      Swizzle<2, 3, 3>{}, make_layout(make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}),
                                      make_stride(Int<kMmaPN>{}, Int<1>{}))));
  using SmemLayoutC = decltype(tile_to_shape(
      SmemLayoutAtomC{}, make_shape(Int<kMmaPM>{}, Int<kMmaPN>{}, Int<kSmemLayoutCBatch>{})));
  static_assert(size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * sizeof(TIn) >=
                    size(SmemLayoutC{}) * sizeof(TOut),
                "epilogue C tile does not fit in one pipeline stage of sA");

  using R2SCopyAtomC = Copy_Atom<UniversalCopy<int>, TOut>;               // 2 x bf16
  // S2G thread layout: threads cover kMmaPM rows x (kThreadNum/kMmaPM) columns, each
  // kMmaPN/(kThreadNum/kMmaPM) contiguous elements. For bf16 that is 8 (16B); for fp8 it is
  // also 8 (8B) -- still a legal vector store, correct for every TOut width.
  static constexpr int kS2GThrN = kThreadNum / kMmaPM;
  static_assert(kS2GThrN * kMmaPM == kThreadNum,
                "epilogue thread layout must cover kMmaPM x kMmaPN exactly");
  static constexpr int kS2GVec = kMmaPN / kS2GThrN;
  // vectorised store atom sized to the per-thread run: 16B for bf16 (8 elems), 8B for fp8
  // (8 elems) -- keep it wide enough to vectorise but no wider than the thread's run.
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

// scale_a is read as Sa[m] with stride sa_stride (0 => per-tensor), scale_b as Sb[n] likewise.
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
  // m_fast swaps which grid axis walks N; see prefer_m_fast() for why and when.
  int ix = m_fast ? blockIdx.y : blockIdx.x;   // N tile
  int iy = m_fast ? blockIdx.x : blockIdx.y;   // M tile

  Tensor A = make_tensor(make_gmem_ptr((const TIn *)Aptr), make_shape(m, k), make_stride(k, Int<1>{}));
  Tensor B = make_tensor(make_gmem_ptr((const TIn *)Bptr), make_shape(n, k), make_stride(k, Int<1>{}));
  Tensor D = make_tensor(make_gmem_ptr((TOut *)Dptr), make_shape(m, n), make_stride(n, Int<1>{}));

  Tensor gA = local_tile(A, make_tile(Int<kTileM>{}, Int<kTileK>{}), make_coord(iy, _));
  Tensor gB = local_tile(B, make_tile(Int<kTileN>{}, Int<kTileK>{}), make_coord(ix, _));
  Tensor gD = local_tile(D, make_tile(Int<kTileM>{}, Int<kTileN>{}), make_coord(iy, ix));

  // global (m, n) coordinate of every output element -- pure index arithmetic, no registers.
  // Used for the per-row/per-column scale lookup and for the M-bound store predicate.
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

  // M-bound predicate for A. Block-local row coord vs the rows this CTA actually owns; the
  // ZFILL atom turns a false predicate into a zero-fill, so those smem rows are 0 and their
  // accumulators come out exactly 0. K needs no predicate (K % kTileK == 0 by contract).
  Tensor cA = make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileK>{}));
  Tensor tAcA = g2s_thr_copy_a.partition_S(cA);
  Tensor tApA = make_tensor<bool>(make_shape(size<1>(tAsA_copy), size<2>(tAsA_copy)),
                                  Stride<_1, _0>{});
  const int residue_m = m - iy * kTileM;
#pragma unroll
  for (int mi = 0; mi < size<0>(tApA); ++mi) {
    tApA(mi, 0) = get<0>(tAcA(0, mi, 0)) < residue_m;
  }

  int itile_to_read = 0;
  int ismem_read = 0;
  int ismem_write = 0;

  // prologue: kStage-1 tiles in flight
#pragma unroll
  for (int istage = 0; istage < kStage - 1; ++istage) {
    cute::copy_if(g2s_tiled_copy_a, tApA, tAgA_copy(_, _, _, istage), tAsA_copy(_, _, _, istage));
    cute::copy(g2s_tiled_copy_b, tBgB_copy(_, _, _, istage), tBsB_copy(_, _, _, istage));
    cp_async_fence();
    ++itile_to_read;
    ++ismem_write;
  }
  cp_async_wait<kStage - 2>();
  __syncthreads();

  int ik = 0;
  cute::copy(s2r_tiled_copy_a, tAsA(_, _, ik, ismem_read), tCrA_view(_, _, ik));
  cute::copy(s2r_tiled_copy_b, tBsB(_, _, ik, ismem_read), tCrB_view(_, _, ik));

  int ntile = k / kTileK;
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
        // per-atom promotion: D = A*B + 0 into a 4-register scratch, then FADD into tCrD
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
  if constexpr (kPromote > 0) {                              // residue (steps % kPromote != 0)
#pragma unroll
    for (int i = 0; i < size(tCrD); ++i) tCrD(i) += tCrAcc(i);
  }

  // epilogue 1: scales, in fp32, before any rounding.
  // Rows >= m hold exactly 0 (ZFILL), so their scale value is irrelevant -- the row index is
  // clamped purely so no out-of-range scale element is dereferenced.
  auto tCcD = thr_mma.partition_C(gcD);
  const int m_last = m - 1;
#pragma unroll
  for (int i = 0; i < size(tCrD); ++i) {
    auto c = tCcD(i);
    const int mr = get<0>(c) < m_last ? get<0>(c) : m_last;
    tCrD(i) = tCrD(i) * sa[mr * sa_stride] * sb[get<1>(c) * sb_stride];
  }

  // epilogue 2: fp32 regs -> bf16 -> smem (reusing the consumed sA stage) -> 16B stores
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

  // M-bound predicate for the stores. UniversalCopy has no with(bool), so copy_if *skips*
  // out-of-range stores -- which is exactly right here (never write past row m). One 16B store
  // covers 8 contiguous n in a single row, so a per-(CPY_MN) row predicate is the right grain.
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

// Blockwise-scaled variant (DeepSeek-V3 / vLLM W8A8 scheme):
//
//   D[m,n] = sum_kb  sa[m, kb] * sb[n/128, kb] * ( sum_{k in block kb} A[m,k] * B[n,k] )
//
//   sa: (M, K/128)      per-token, per-128-K-group activation scales
//   sb: (N/128, K/128)  128x128 weight-block scales
//
// The scale multiply rides on the fp32 promotion that rule 4 requires anyway: instead of
// promoting with FADD, promote with FMA against the enclosing 128-K block's combined scale.
// Distributivity makes the promotion interval independent of the scale block size --
// (p1 + p2) * s == p1 * s + p2 * s -- so the non-spilling 64-K interval works as long as
// each promotion window lies inside one scale block. Enforced: promotion happens exactly at
// each k-tile boundary (kPromoteSteps == kTileK/32) and kTileK divides 128.
//
// kTileN = 192 spans 1.5 weight blocks, so the n -> n/128 mapping is not affine within a CTA
// tile; per-element coordinates come from an identity tensor (register-free index math) and
// the two scale loads per element hit a handful of distinct L1 lines per warp.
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
  using G2SAtomA = typename Config::g2s_copy_atom_a;   // gather path issues cp.async directly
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
  // m_fast swaps which grid axis walks N; see prefer_m_fast() for why and when.
  int ix = m_fast ? blockIdx.y : blockIdx.x;   // N tile
  int iy = m_fast ? blockIdx.x : blockIdx.y;   // M tile
  const int kb_stride = k / kScaleBlk;   // columns of both scale tensors

  // Grouped (MoE) mode. The CTA's M block belongs to one expert, so B and its scales are just
  // an indexed base; the A rows are gathered through row_map, whose padding slots are negative.
  // A padded row is ZFILLed to zero, so its output row comes out exactly zero without a mask.
  // Grouped (MoE) mode: this CTA's M block belongs to one expert, so B and its scales are an
  // indexed base. row_map is read straight from gmem rather than staged in shared memory -- a
  // static __shared__ array here was the only structural difference between the two
  // instantiations apart from the copy itself, and the reads are L1-resident anyway.
  if constexpr (kGather) {
    if (!GATHER_SKIP_PROLOGUE) {
      const int e = expert_ids[iy];
      Bptr = static_cast<const void *>(static_cast<const TIn *>(Bptr) + size_t(e) * n * k);
      sb += size_t(e) * size_t((n + kScaleBlk - 1) / kScaleBlk) * size_t(kb_stride);
    }
  }

  // A has a_rows rows (the token count); m is the row count of D, which in grouped mode is the
  // padded slot count and is larger. Only D and the coordinate tensors may use m.
  Tensor A = make_tensor(make_gmem_ptr((const TIn *)Aptr), make_shape(a_rows ? a_rows : m, k),
                         make_stride(k, Int<1>{}));
  // kSwiglu: B is the fused w1 = [2F, K], so it spans 2n rows (gate + up); gB2 reaches row
  // block ix + n/kOutN >= n/kOutN, which would be out of bounds of a single-n tensor.
  Tensor B = make_tensor(make_gmem_ptr((const TIn *)Bptr),
                         make_shape(kSwiglu ? 2 * n : n, k), make_stride(k, Int<1>{}));
  Tensor D = make_tensor(make_gmem_ptr((TOut *)Dptr), make_shape(m, n), make_stride(n, Int<1>{}));

  Tensor gA = local_tile(A, make_tile(Int<kTileM>{}, Int<kTileK>{}), make_coord(iy, _));
  // kSwiglu: the fused w1 = [2F, K] is consumed as two kTileN-wide B tiles -- gate rows
  // [0, F) and up rows [F, 2F) -- sharing one A tile, so the epilogue can compute
  // silu(gate)*up in fp32 before quantising. Output width equals one tile width.
  constexpr int kOutN = Config::kTileN;
  Tensor gB = local_tile(B, make_tile(Int<kOutN>{}, Int<kTileK>{}), make_coord(ix, _));
  // up rows of w1 = [2F, K] start at output width n (= F) into the B rows.
  Tensor gB2 = local_tile(B, make_tile(Int<kOutN>{}, Int<kTileK>{}),
                          make_coord(ix + (kSwiglu ? n / kOutN : 0), _));
  Tensor gD = local_tile(D, make_tile(Int<kTileM>{}, Int<kOutN>{}), make_coord(iy, ix));

  // global (m, n) coordinate of every accumulator element, as index arithmetic (no registers)
  Tensor cD = make_identity_tensor(make_shape(m, n));
  Tensor gcD = local_tile(cD, make_tile(Int<kTileM>{}, Int<kOutN>{}), make_coord(iy, ix));

  auto sA = make_tensor(make_smem_ptr(Ashm), SmemLayoutA{});
  auto sB = make_tensor(make_smem_ptr(Bshm), SmemLayoutB{});
  // SwiGLU up B staged after the gate B block in the same dynamic-smem region.
  auto sB2 = make_tensor(make_smem_ptr(Bshm + cute::cosize(SmemLayoutB{})), SmemLayoutB{});

  TiledMMA tiled_mma;
  auto thr_mma = tiled_mma.get_slice(idx);
  auto tCrA = thr_mma.partition_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_fragment_B(gB(_, _, 0));
  auto tCrB2 = thr_mma.partition_fragment_B(gB2(_, _, 0));
  auto tCrD = thr_mma.partition_fragment_C(gD);            // final fp32 accumulator
  auto tCrD2 = thr_mma.partition_fragment_C(gD);           // SwiGLU up final accumulator
  auto tCrAcc = thr_mma.partition_fragment_C(gD);          // tensor-core scratch (rule 4)
  auto tCrAcc2 = thr_mma.partition_fragment_C(gD);         // SwiGLU up accumulator
  auto tCcD = thr_mma.partition_C(gcD);                    // (m, n) coordinate per element
  clear(tCrD);
  clear(tCrD2);
  clear(tCrAcc);
  clear(tCrAcc2);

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
  // SwiGLU: the up tile uses the second smem block (sB2) staged alongside.
  auto tBgB2_copy = g2s_thr_copy_b.partition_S(gB2);
  auto tBsB2_copy = g2s_thr_copy_b.partition_D(sB2);

  // M-bound predicate for A (see gemm_fp8_tn): ZFILL zeroes the rows this CTA does not own.
  Tensor cA = make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileK>{}));
  Tensor tAcA = g2s_thr_copy_a.partition_S(cA);
  Tensor tApA = make_tensor<bool>(make_shape(size<1>(tAsA_copy), size<2>(tAsA_copy)),
                                  Stride<_1, _0>{});
  const int residue_m = m - iy * kTileM;
#pragma unroll
  for (int mi = 0; mi < size<0>(tApA); ++mi) {
    tApA(mi, 0) = get<0>(tAcA(0, mi, 0)) < residue_m;
  }

  // The only part of the mainloop that differs between the dense and grouped kernels. Keeping
  // it behind if constexpr means the dense path's codegen is untouched and the ~150-line
  // pipeline below is not duplicated.
  auto copy_a_tile = [&](int src_tile, int dst_stage) {
    if constexpr (!kGather) {
      cute::copy_if(g2s_tiled_copy_a, tApA, tAgA_copy(_, _, _, src_tile),
                    tAsA_copy(_, _, _, dst_stage));
    } else if (GATHER_VIA_DENSE_COPY) {
      // Bisection hook: with an identity row_map and iy == 0 the dense partition reads exactly
      // the rows the gather would, so this branch is semantically equivalent there. If it fixes
      // the numbers the bug is inside the hand-rolled copy; if it does not, the bug is in one of
      // the other things kGather changes.
      cute::copy_if(g2s_tiled_copy_a, tApA, tAgA_copy(_, _, _, src_tile),
                    tAsA_copy(_, _, _, dst_stage));
    } else {
      // One 16B cp.async per thread per row pass, issued as PTX rather than through a
      // Copy_Atom: the atom's with(pred) form is defined over partitioned tensors, and feeding
      // it hand-built 1-D fragments silently produced wrong data (measured: an identity gather
      // disagreed with the dense path on 32743 of 32768 elements).
      //
      // cp.async zero-fills whatever the source size does not cover, so a src-size of 0 is
      // exactly the ZFILL the padding slots need.
      constexpr int kVec = 16 / sizeof(TIn);
      constexpr int kThrK = kTileK / kVec;
      constexpr int kThrM = Config::kThreadNum / kThrK;
      static_assert(kThrM * kThrK == Config::kThreadNum, "gather G2S must cover the CTA exactly");
      static_assert(Config::kTileM % kThrM == 0, "gather G2S must cover kTileM exactly");
      const int lane_k = idx % kThrK, lane_m = idx / kThrK;
#pragma unroll
      for (int pass = 0; pass < Config::kTileM / kThrM; ++pass) {
        const int r = pass * kThrM + lane_m;
        const int tok = row_map[iy * Config::kTileM + r];
        const TIn *src = static_cast<const TIn *>(Aptr) + size_t(tok < 0 ? 0 : tok) * size_t(k)
                         + size_t(src_tile) * kTileK + lane_k * kVec;
        // SmemLayoutA carries the swizzle, so ask it for the offset instead of assuming one.
        const int off = SmemLayoutA{}(make_coord(r, lane_k * kVec, dst_stage));
        const uint32_t dst = cute::cast_smem_ptr_to_uint(Ashm + off);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst),
                     "l"(src), "r"(tok >= 0 ? 16 : 0));
      }
    }
  };

  int itile_to_read = 0;
  int ismem_read = 0;
  int ismem_write = 0;

#pragma unroll
  for (int istage = 0; istage < kStage - 1; ++istage) {
    copy_a_tile(istage, istage);
    cute::copy(g2s_tiled_copy_b, tBgB_copy(_, _, _, istage), tBsB_copy(_, _, _, istage));
    if constexpr (kSwiglu) {
      cute::copy(g2s_tiled_copy_b, tBgB2_copy(_, _, _, istage), tBsB2_copy(_, _, _, istage));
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

  int ntile = k / kTileK;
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
    // promote this k-tile's partial sums with the enclosing 128-K block's scales (FMA)
    {
      const int kb = (itile * kTileK) / kScaleBlk;
      const float *sa_kb = sa + kb;   // sa[m, kb] at m * kb_stride + kb
      const float *sb_kb = sb + kb;   // sb[nb, kb] at nb * kb_stride + kb
      const int m_last = m - 1;
#pragma unroll
      for (int i = 0; i < size(tCrD); ++i) {
        auto c = tCcD(i);
        // rows >= m carry an exactly-zero accumulator; clamp only to keep the load in range
        int mr = get<0>(c) < m_last ? get<0>(c) : m_last;
        if constexpr (kGather) {
          if (!GATHER_SKIP_REMAP) {
            const int tok = row_map[mr];   // mr is already the clamped global row
            mr = tok < 0 ? 0 : tok;        // padded rows carry a zero accumulator; any row works
          }
        }
        const float s = __ldg(sa_kb + mr * kb_stride) *
                        __ldg(sb_kb + (get<1>(c) / kScaleBlk) * kb_stride);
        tCrD(i) = fmaf(tCrAcc(i), s, tCrD(i));
      }
      clear(tCrAcc);
      if constexpr (kSwiglu) {
        // up rows of w1 are the second F columns, so their weight-scale row block starts at
        // n/128 (n = F); get<1>(tCcD) is the GLOBAL output column in [ix*kOutN, (ix+1)*kOutN).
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

  // epilogue: fp32 -> bf16 -> smem -> 16B stores (identical to gemm_fp8_tn)
  if constexpr (kWriteAct) {
    // B2: write the next layer's fp8 activation directly from the fp32 accumulator.
    //   act_f8  (m, n) e4m3, per-128-n-group scales
    //   act_scale (m, n/128) f32  -- one 128-wide group per output row when kTileN == 128.
    //
    // Reduce per-row absmax with hardware atomicMax on the fp32 bit pattern (absmax >= 0, so
    // positive-fp32 bit order == integer order), then quantize in fp32 and vectorised-store.
    //
    // Layout note: cute's mma C-fragment assigns each thread a fixed m (lane decides it) with
    // n as the value-repeat dimension, so all of a thread's tCrD elements share one row. That
    // makes the per-row reduction one atomicMax per (row, owning-thread) -- no cross-CTA
    // communication and no tile width > 128 needed (a 128-wide N tile is exactly one group).
    // B2 output group is 128 columns; kTileN must be a multiple of 128. This is a dependency
    // form so it only fires when kWriteAct is actually instantiated with a non-128 tile
    // (the dispatcher only ever selects 128-wide tiles for B2, but the templates are compiled
    // for every tile in the table).
    static_assert(kWriteAct ? (Config::kTileN % kScaleBlk == 0) : true,
                  "B2 output group is 128 columns; kTileN must be a multiple of 128");

    // ---- 1+2. per-thread absmax per row, then atomicMax into the smem row array ----
    // A thread's C-fragment can span MULTIPLE m rows (kMmaEURepeatM repeats), so reduce by the
    // per-element row coordinate -- do not assume a fixed thread row.
    //
    // row_amax lives in STATIC shared memory, NOT the dynamic-smem block: the R2S staging in the
    // fp8 store path below writes bf16 into the dynamic-smem C region, which overlaps the tail
    // where a dynamic row_amax would sit (measured: the quantise step read a row_amax that R2S
    // had overwritten, landing values in the wrong fp8 bucket). Each template instantiation has
    // its own static shared, so kWriteAct instances never collide.
    __shared__ float row_amax_s[128];
    float *row_amax = row_amax_s;
    if (idx == 0) {
#pragma unroll
      for (int r = 0; r < Config::kTileM; ++r) row_amax[r] = 0.0f;
    }
    __syncthreads();
    // kSwiglu: overwrite tCrD with silu(gate)*up in fp32 (gate = tCrD, up = tCrD2, same
    // fragment layout). Everything downstream (reduction, R2S, quantise) then operates on the
    // fused activation without loss to a pre-nonlinearity fp8 cast.
    if constexpr (kSwiglu) {
#pragma unroll
      for (int i = 0; i < size(tCrD); ++i) {
        const float g = tCrD(i), u = tCrD2(i);
        tCrD(i) = (g / (1.0f + __expf(-g))) * u;
      }
    }
    // per-row local max across this thread's elements, keyed by the local row index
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
    // Reuse the bf16 path's R2S/S2G chain: R2S maps the fp32 fragment to bf16 smem through the
    // mma thread layout (the ONLY correct fragment->tile mapping; partition_C of the identity
    // is indexed differently from the fragment and misplaced whole columns), then S2G walks the
    // full-tile identity partition, quantises bf16 -> fp8 per row and stores the activation.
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
      Tensor actD = make_tensor(make_gmem_ptr(static_cast<__nv_fp8_e4m3 *>(act_f8)),
                                make_shape(m, n), make_stride(n, Int<1>{}));
      Tensor gactD = local_tile(actD, make_tile(Int<Config::kTileM>{}, Int<Config::kTileN>{}),
                                make_coord(iy, ix));
      auto tCactD = s2g_thr_copy_c.partition_D(gactD);
      auto tCactDx = group_modes<1, 3>(tCactD);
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
          // S2G source (bf16 smem) and the D identity share the same thread-slice layout, so
          // index e addresses the same output element; write the fp8 byte by the (m, n) the
          // identity gives (assigning the fp8 gmem partition directly by linear index does NOT
          // correspond elementwise -- measured misplacements).
          auto s_sub = tCsC_s2g(_, 0, 0, j);
          auto c_sub = tCcC_s2gx(_, i + j);
          auto *out_f8 = static_cast<__nv_fp8_e4m3 *>(act_f8);
          for (int e = 0; e < size(c_sub); ++e) {
            auto coord = c_sub(e);
            const int mr = get<0>(coord);
            if (mr < m) {
              const int lr = mr - row_base;
              const float s = fmaxf(row_amax[lr], 1e-12f) / 448.0f;
              const float v = static_cast<float>(s_sub(e));
              out_f8[size_t(mr) * n + get<1>(coord)] = __nv_fp8_e4m3(v / s);
            }
          }
        }
        __syncthreads();
      }
    }
    // scale: one float per row per 128-group. row_amax is the post-reduction global value, so
    // every thread reads the same scale for a given row -- duplicate writes are harmless. Write
    // once per distinct row this thread holds (fragment rows come in consecutive groups).
    // kTileN == 128 (enforced by dispatch), so this CTA's columns are exactly one group.
    {
      int prev_row = -1;
#pragma unroll
      for (int i = 0; i < size(tCrD); ++i) {
        const int gr = get<0>(tCcD(i));
        if (gr != prev_row && gr < m) {
          prev_row = gr;
          const int lr = gr - row_base;
          const float s = fmaxf(row_amax[lr], 1e-12f) / 448.0f;
          act_scale[size_t(gr) * act_groups + (get<1>(tCcD(i)) / 128)] = s;
        }
      }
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

  // M-bound predicate for the stores. UniversalCopy has no with(bool), so copy_if *skips*
  // out-of-range stores -- which is exactly right here (never write past row m). One 16B store
  // covers 8 contiguous n in a single row, so a per-(CPY_MN) row predicate is the right grain.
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

// Raising the dynamic-smem cap is a per-kernel property, but cudaFuncSetAttribute is a real
// driver call -- doing it per launch costs more than the kernel itself at small M (measured:
// ops.matmul_fp8 was 6-96% slower than a direct binding call). Do it once per instantiation.
// Raise the dynamic shared memory cap once per kernel.
//
// The kernel is a NON-TYPE template parameter on purpose. Taking it as a value argument made the
// static shared by every kernel with the same signature -- and gemm_fp8_blockwise_tn<C,false>
// and <C,true> have exactly the same signature. Whichever ran first got its cap raised and the
// other was then launched with more dynamic shared memory than it was allowed, so its launch
// failed and its output stayed at whatever torch.empty had returned. That is what produced
// "whichever kernel runs first is correct and the next one is wrong", and the run of sticky
// cudaErrorInvalidValue failures that got blamed on the pod twice.
//
// Calling cudaFuncSetAttribute on every launch is not the fix: it is a real driver call and at
// decode sizes it measured +96% end to end (docs/APPENDIX_PITFALLS.md).
//
// kShmBytes lets kSwiglu instantiations raise the cap for A + 2x B (their second smem block
// sB2 sits past the single-B budget the ordinary instantiations size with); the default is
// Config::kShmSize, the single-B figure.
template <typename Config, auto Kern, int kShmBytes = Config::kShmSize>
inline void ensure_smem_cap() {
  static const bool once = [] {
    cudaFuncSetAttribute(Kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kShmBytes);
    return true;
  }();
  (void)once;
}

// B is re-read once per row of the CTA grid. With N as the fast axis (the default) a row
// sweeps every N tile, so by the time the next M row starts L2 has cycled through all of B and
// every byte is fetched again. That is invisible while B fits in L2 -- which is exactly the
// premise of the "L2 rasterisation does not pay on this card" note in docs/APPENDIX_PITFALLS.md
// -- but an lm_head-sized N breaks the premise: at N=151936, K=2048 the fp8 B is 311 MB against
// a 96 MB L2, and M=512 measured 3.9x the M=128 time, i.e. precisely its four M rows of
// re-reads (bench/data/qwen3_moe_shapes.log).
//
// Making M the fast axis puts every M tile of one N tile in flight together, so that slice of B
// is read once. It is only worth it when B actually misses L2, so the test is runtime.
inline bool prefer_m_fast(int m, int n, int k, int tile_m, int tile_n) {
  static const size_t l2_bytes = [] {
    int dev = 0, bytes = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, dev);
    return bytes > 0 ? size_t(bytes) : (size_t(96) << 20);
  }();
  const int m_blocks = (m + tile_m - 1) / tile_m;
  const int n_blocks = n / tile_n;
  // n_blocks becomes gridDim.y when swapped, which is capped at 65535.
  return m_blocks > 1 && n_blocks <= 65535 && size_t(n) * size_t(k) > l2_bytes;
}

// Host-side launch helper shared by the shipped entry point and bench/variants_fp8.cu.
template <typename Config>
inline void launch_gemm_fp8(torch::Tensor &d, const torch::Tensor &a, const torch::Tensor &b,
                            const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                            int force_m_fast = -1) {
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
}

template <typename Config>
inline void launch_gemm_fp8_blockwise(torch::Tensor &d, const torch::Tensor &a,
                                      const torch::Tensor &b, const torch::Tensor &scale_a,
                                      const torch::Tensor &scale_b, int force_m_fast = -1) {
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
      // the dense path never gathers; __global__ functions cannot take default args
      nullptr, nullptr, m, /*act_f8=*/nullptr, /*act_scale=*/nullptr, /*act_groups=*/0);
}

// Grouped (MoE) launch. Contract follows vLLM's fused_moe so the alignment machinery upstream
// can be reused verbatim:
//   a  (T, K) e4m3          sa (T, K/128) f32
//   b  (E, N, K) e4m3       sb (E, ceil(N/128), K/128) f32
//   sorted_token_ids (P,) int32  -- row of A for each slot; negative marks padding
//   expert_ids (P / kTileM,) int32 -- the expert each M block belongs to
//   d  (P, N) bf16          -- in sorted order; padded rows come out zero
// P must be a multiple of Config::kTileM, i.e. the caller aligned to this tile's block size.
template <typename Config>
inline void launch_gemm_fp8_moe(torch::Tensor &d, const torch::Tensor &a, const torch::Tensor &b,
                                const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                                const torch::Tensor &sorted_token_ids,
                                const torch::Tensor &expert_ids, int force_m_fast = -1) {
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
}

// ---- B2: write the next layer's fp8 activation directly (dense) ----
// Same blockwise GEMM, but the epilogue emits e4m3 activations + per-128-group scales instead
// of bf16. A/B remain fp8; the input scales are still applied during promotion; the OUTPUT is
// re-quantised per 128-column group from the fp32 accumulator.
template <typename Config>
inline void launch_gemm_fp8_act(torch::Tensor &act, torch::Tensor &act_scale,
                                const torch::Tensor &a, const torch::Tensor &b,
                                const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                                int force_m_fast = -1) {
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "gemm_fp8_act expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && b.is_cuda() && b.is_contiguous(),
              "gemm_fp8_act expects contiguous CUDA tensors; A is (M,K), B is (N,K)");
  TORCH_CHECK(b.size(1) == k, "K mismatch: A is (", m, ",", k, "), B is (", n, ",", b.size(1), ")");
  TORCH_CHECK(k % 128 == 0, "blockwise scales use 128-wide K groups; K=", k, " is not a multiple");
  // B2 emits one 128-wide output group; N%128 (tile widths are 128 only).
  TORCH_CHECK(n % Config::kTileN == 0 && Config::kTileN == 128 && k % Config::kTileK == 0,
              "gemm_fp8_act requires N%128==0 and K%", Config::kTileK, "==0; got N=", n, " K=", k);
  const int kb = k / 128, ng = n / 128;
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.dim() == 2 &&
              scale_a.size(0) == m && scale_a.size(1) == kb && scale_a.is_contiguous(),
              "scale_a must be a contiguous float32 (M, K/128) tensor, got ", scale_a.sizes());
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat && scale_b.dim() == 2 &&
              scale_b.size(0) == ng && scale_b.size(1) == kb && scale_b.is_contiguous(),
              "scale_b must be a contiguous float32 (N/128, K/128) tensor, got ", scale_b.sizes());
  TORCH_CHECK(act.scalar_type() == at::kFloat8_e4m3fn && act.size(0) == m && act.size(1) == n &&
              act.is_contiguous(), "act must be a contiguous float8_e4m3fn (M,N) tensor");
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.dim() == 2 &&
              act_scale.size(0) == m && act_scale.size(1) == ng && act_scale.is_contiguous(),
              "act_scale must be a contiguous float32 (M, N/128) tensor");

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
}

// ---- B2 + SwiGLU: fused w1 = [2F, K], epilogue computes silu(gate)*up then quantises fp8 ----
// B (the fused gate_up projection) is [2F, K]; the output is (M, F) -- half the B width.
// Each CTA computes gate + up for one output tile (dual B smem + dual accumulator), so the
// epilogue has both pre-activations in fp32 and never casts before the nonlinearity.
template <typename Config>
inline void launch_gemm_fp8_swiglu_act(torch::Tensor &act, torch::Tensor &act_scale,
                                       const torch::Tensor &a, const torch::Tensor &b,
                                       const torch::Tensor &scale_a, const torch::Tensor &scale_b) {
  const int m = a.size(0), k = a.size(1), n = b.size(0) / 2;   // output F = B rows / 2
  const int n_full = b.size(0);                                 // B = [2F, K]
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn,
              "gemm_fp8_swiglu_act expects float8_e4m3fn inputs");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && b.is_cuda() && b.is_contiguous(),
              "gemm_fp8_swiglu_act expects contiguous CUDA tensors; A (M,K), B (2F,K)");
  TORCH_CHECK(b.size(1) == k && k % 128 == 0, "K=", k, " must be a multiple of 128");
  TORCH_CHECK(n_full % Config::kTileN == 0, "2F must be a multiple of the tile width");
  const int kb = k / 128, ng = n / 128;
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.dim() == 2 &&
              scale_a.size(0) == m && scale_a.size(1) == kb && scale_a.is_contiguous(),
              "scale_a must be a contiguous float32 (M, K/128) tensor");
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat && scale_b.dim() == 2 &&
              scale_b.size(0) == n_full / 128 && scale_b.size(1) == kb && scale_b.is_contiguous(),
              "scale_b must be a contiguous float32 (2F/128, K/128) tensor");
  TORCH_CHECK(act.scalar_type() == at::kFloat8_e4m3fn && act.size(0) == m && act.size(1) == n &&
              act.is_contiguous(), "act must be a contiguous float8_e4m3fn (M,F) tensor");
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.dim() == 2 &&
              act_scale.size(0) == m && act_scale.size(1) == ng && act_scale.is_contiguous(),
              "act_scale must be a contiguous float32 (M, F/128) tensor");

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
}

// ---- B2 grouped (MoE): same, but the output rows are the sorted token slots ----
template <typename Config>
inline void launch_gemm_fp8_moe_act(torch::Tensor &act, torch::Tensor &act_scale,
                                    const torch::Tensor &a, const torch::Tensor &b,
                                    const torch::Tensor &scale_a, const torch::Tensor &scale_b,
                                    const torch::Tensor &sorted_token_ids,
                                    const torch::Tensor &expert_ids) {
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
  TORCH_CHECK(act.scalar_type() == at::kFloat8_e4m3fn && act.dim() == 2 && act.size(0) == p &&
              act.size(1) == n && act.is_contiguous(),
              "act must be a contiguous float8_e4m3fn (P, N) tensor");
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.dim() == 2 &&
              act_scale.size(0) == p && act_scale.size(1) == ng && act_scale.is_contiguous(),
              "act_scale must be a contiguous float32 (P, N/128) tensor");

  auto kern = gemm_fp8_blockwise_tn<Config, true, true>;
  ensure_smem_cap<Config, gemm_fp8_blockwise_tn<Config, true, true>>();
  const int n_blocks = n / Config::kTileN, m_blocks = p / Config::kTileM;
  const int m_fast = prefer_m_fast(p, n, k, Config::kTileM, Config::kTileN);
  dim3 grid(m_fast ? m_blocks : n_blocks, m_fast ? n_blocks : m_blocks);
  kern<<<grid, dim3(Config::kThreadNum), Config::kShmSize, c10::cuda::getCurrentCUDAStream()>>>(
      /*Dptr=*/nullptr, a.data_ptr(), b.data_ptr(), scale_a.data_ptr<float>(),
      scale_b.data_ptr<float>(), p, n, k, m_fast, sorted_token_ids.data_ptr<int>(),
      expert_ids.data_ptr<int>(), t, act.data_ptr(), act_scale.data_ptr<float>(), ng);
}

