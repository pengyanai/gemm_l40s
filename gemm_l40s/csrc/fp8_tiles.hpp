// The shipped fp8 tile menus, shared by the dispatcher and by bench/ so a sweep measures the
// tiles that actually ship rather than a hand-copied echo of them.
#pragma once

#include "gemm_fp8_tn.cuh"

// Tile menu. All six pass the config's static asserts (MMA footprint, G2S row tiler, epilogue
// thread layout, C-staging fits one A stage); kAccRegsPerThread stays <= 192, the largest value
// measured not to spill (docs/DESIGN_RULES.md rule 2 -- fp8 promotion holds two fp32 fragments).
//
//   tile      warps  stages  threads  acc regs  smem AB   role
//   128x192   (2,4)    3       256      192      60 KB    large-M fast path (49.2us @1024x3072x3072)
//   128x128   (2,4)    3       256      128      48 KB    large-M, N%128 family (4096/8192/...)
//    64x192   (2,4)    5       256       96      80 KB    small-M: half the M tile, deeper pipe
//    64x128   (2,4)    6       256       64      72 KB    small-M, N%128
//    64x64    (2,2)    8       128       64      64 KB    tiny-M: 3x the CTAs of a 192-wide tile
//    32x64    (2,2)    8       128       32      48 KB    tiny-M, fits 2 CTAs/SM
//
// Small tiles exist for occupancy, not for arithmetic: at M=128, N=3072 the 128x192 tile only
// launches 16 CTAs onto 142 SMs (rule 1: 0.11 waves), so most of the machine idles and the
// kernel reaches nowhere near the ~12us bandwidth floor. Shrinking the tile multiplies the CTA
// count; the extra A/B re-reads it costs are served by the 96 MB L2 (both operands fit), so the
// HBM traffic that sets the floor is unchanged.
using Fp8Tile128x192 = fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>;
using Fp8Tile128x128 = fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>;
using Fp8Tile64x192 = fp8cfg::GemmConfig<64, 192, 64, 5, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x128 = fp8cfg::GemmConfig<64, 128, 64, 6, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x64 = fp8cfg::GemmConfig<64, 64, 64, 8, 2, 2, 2>;
using Fp8Tile32x64 = fp8cfg::GemmConfig<32, 64, 64, 8, 2, 2, 2, cute::bfloat16_t, 1>;

// Blockwise wants the same geometry but a different kTileK.
//
// Scales are per-128-K group and blockwise already requires K%128==0, so at kTileK=64 the
// mainloop promotes TWICE per scale block with the SAME scale -- and acc1*s + acc2*s equals
// (acc1+acc2)*s, so the second promotion is arithmetically redundant. Each promotion costs two
// __ldg plus an fmaf per accumulator element, which is ~384 scalar instructions against the 48
// MMA instructions of a k-tile; measured, that is 28% of runtime at kTileK=64.
//
// kTileK=128 (with kPromoteSteps = kTileK/32 = 4, what the blockwise static_assert demands)
// makes one k-tile exactly one scale block and halves the promotion count: the overhead drops
// 28% -> 8% and the path gains 1.11-1.42x end-to-end (bench/data/blockwise_*_ktilek128.log).
// Accumulation depth doubles, but the measured relative error moves 1.41e-3 -> 1.42e-3: fp8
// quantisation dominates, not accumulation.
//
// Two entries deliberately stay at kTileK=64:
//   128x192 -- at kTileK=128 it cannot fit 3 stages (120KB > the 99KB cap) and spills 56B; the
//              k64 tile's 0.90-wave fit at N=3072 beats the promotion saving (64.4 vs 70.1us).
// The per-tensor path keeps the whole k64 table: its promotion carries no scale loads, so
// turning promotion off entirely is worth ~0 there (369.5 vs 368.3us, bench/data/
// pertensor_ktilek128.log) and kTileK=128 is a wash or a loss below M=4096.
//
// Stage counts are re-derived rather than carried over, because kTileK=128 doubles smem per
// stage. Occupancy for the 256-thread tiles is register-bound at 1 CTA/SM regardless; the
// 128-thread 64x64 and 32x64 keep 2 CTAs/SM only at 48KB, hence s3 and s4.
using Fp8BwTile128x192 = Fp8Tile128x192;                                                  // k64
using Fp8BwTile128x128 = fp8cfg::GemmConfig<128, 128, 128, 2, 2, 4, 4>;                   // 64 KB
using Fp8BwTile64x192 = fp8cfg::GemmConfig<64, 192, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;   // 96 KB
using Fp8BwTile64x128 = fp8cfg::GemmConfig<64, 128, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;   // 72 KB
using Fp8BwTile64x64 = fp8cfg::GemmConfig<64, 64, 128, 3, 2, 2, 4>;                       // 48 KB
using Fp8BwTile32x64 = fp8cfg::GemmConfig<32, 64, 128, 4, 2, 2, 4, cute::bfloat16_t, 1>;  // 48 KB

// id, alias, kTileM, kTileN -- ordered widest-first; the picker only leaves a wider tile for a
// materially better one, so this order encodes "prefer the least redundant work".
#define FP8_TILES(X)                     \
  X(0, Fp8Tile128x192, 128, 192)         \
  X(1, Fp8Tile128x128, 128, 128)         \
  X(2, Fp8Tile64x192, 64, 192)           \
  X(3, Fp8Tile64x128, 64, 128)           \
  X(4, Fp8Tile64x64, 64, 64)             \
  X(5, Fp8Tile32x64, 32, 64)

#define FP8_BW_TILES(X)                    \
  X(0, Fp8BwTile128x192, 128, 192)         \
  X(1, Fp8BwTile128x128, 128, 128)         \
  X(2, Fp8BwTile64x192, 64, 192)           \
  X(3, Fp8BwTile64x128, 64, 128)           \
  X(4, Fp8BwTile64x64, 64, 64)             \
  X(5, Fp8BwTile32x64, 32, 64)

// B2 (fp8-activation output) dispatch: only 128-wide N tiles carry a complete per-128 group
// inside one CTA. Uses the bf16-TOut blockwise tiles; B2's epilogue quantises to fp8 itself.
#define FP8_ACT_TILES(X)                   \
  X(1, Fp8BwTile128x128, 128, 128)         \
  X(3, Fp8BwTile64x128, 64, 128)

// SwiGLU fused into the GEMM epilogue: gate and up are two kTileN-wide B tiles of the fused
// w1 = [2F, K] projection (gate rows [0,F), up rows [F,2F)) sharing one A tile. The epilogue
// computes silu(gate)*up from the dual fp32 accumulators before quantising to fp8 (no precision
// loss from casting before the nonlinearity). kTileN = 128 per tile (B2 needs a complete
// per-128 scale group inside one CTA, so the width is not free).
//
// kTileM=32, not 64: SwiGLU holds FOUR fp32 accumulators (gate/up final + gate/up scratch) where
// the ordinary blockwise path holds two. At 64x128 that is 64*128/256 * 4 = 128 fp32 per thread,
// which together with the A/B fragments and the cp.async addresses exceeds the 255-register
// ceiling under __launch_bounds__(256) and the launch fails outright. 32x128 halves it to 64.
//
// kStage=2, not 3: the up tile stages a SECOND B block in dynamic smem, so the pipeline needs
// A + 2x B. At 32x128 that is 8 + 32 + 32 = 72 KB, inside sm_89's 99 KB cap, and kTileK=128
// still promotes exactly once per 128-K scale block.
using Fp8SwigluTile32x128 = fp8cfg::GemmConfig<32, 128, 128, 2, 2, 4, 4, cute::bfloat16_t, 1>;

#define FP8_SWIGLU_TILES(X)                \
  X(0, Fp8SwigluTile32x128, 32, 128)
