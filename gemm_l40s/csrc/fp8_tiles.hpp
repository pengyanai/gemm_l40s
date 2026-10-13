#pragma once

#include "gemm_fp8_tn.cuh"

using Fp8Tile128x192 = fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>;
using Fp8Tile128x128 = fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>;
using Fp8Tile64x192 = fp8cfg::GemmConfig<64, 192, 64, 5, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x128 = fp8cfg::GemmConfig<64, 128, 64, 6, 2, 4, 2, cute::bfloat16_t, 1>;
using Fp8Tile64x64 = fp8cfg::GemmConfig<64, 64, 64, 8, 2, 2, 2>;
using Fp8Tile32x64 = fp8cfg::GemmConfig<32, 64, 64, 8, 2, 2, 2, cute::bfloat16_t, 1>;

using Fp8BwTile128x192 = Fp8Tile128x192;
using Fp8BwTile128x128 = fp8cfg::GemmConfig<128, 128, 128, 2, 2, 4, 4>;
using Fp8BwTile64x192 = fp8cfg::GemmConfig<64, 192, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;
using Fp8BwTile64x128 = fp8cfg::GemmConfig<64, 128, 128, 3, 2, 4, 4, cute::bfloat16_t, 1>;
using Fp8BwTile64x64 = fp8cfg::GemmConfig<64, 64, 128, 3, 2, 2, 4>;
using Fp8BwTile32x64 = fp8cfg::GemmConfig<32, 64, 128, 4, 2, 2, 4, cute::bfloat16_t, 1>;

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

#define FP8_ACT_TILES(X)                   \
  X(1, Fp8BwTile128x128, 128, 128)         \
  X(3, Fp8BwTile64x128, 64, 128)

using Fp8SwigluTile32x128 = fp8cfg::GemmConfig<32, 128, 128, 2, 2, 4, 4, cute::bfloat16_t, 1>;

#define FP8_SWIGLU_TILES(X)                \
  X(0, Fp8SwigluTile32x128, 32, 128)
