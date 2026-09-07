// Shared plumbing for variant sweeps.
//
// Every sweep in bench/ is the same shape: a table of (id, name, ..., Config) rows expanded
// into a dispatch switch, a names list, and a static-attributes query. Hand-writing that has
// produced the identical compile error four times in this repo:
//
//     #define X(id, name, C)  ... C ...
//     -> error: macro "X" passed 10 arguments, but takes just 3
//
// because a template argument list contains commas and the preprocessor splits on them before
// the compiler ever sees a template. Two ways out, and this header supports both:
//
//   (a) put the Config LAST and receive it as __VA_ARGS__ -- what TILE_* below assume;
//   (b) give the Config a type alias first, so the table row contains no commas at all.
//       gemm_l40s/csrc/gemm_fp8_tn.cu does this, which is why the shipped path never hit it.
//
// Prefer (b) for a table that several functions expand; (a) is fine for a one-off probe.
//
// Row convention for (a): X(id, name, <any fixed extras>, Config...) -- the Config is always
// the tail, and every consumer macro ends with `...` / `__VA_ARGS__`.
//
//     #define MY_TABLE(X)                                                     \
//       X(0, "128x192 s3", fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>)      \
//       X(1, "128x128 s3", fp8cfg::GemmConfig<128, 128, 64, 3, 2, 4, 2>)
//
//     TILE_TABLE_NAMES(MY_TABLE, my_names)
//
//     #define _TT_KERNEL gemm_fp8_blockwise_tn      // the template to query
//     TILE_TABLE_ATTRS(MY_TABLE, my_attrs)
//     #undef _TT_KERNEL
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <torch/types.h>

namespace tiletable {

// The columns every sweep in this repo reports, in this order. Kept as one function so the
// four bench modules cannot drift apart on what "attrs" means.
//
//   0 kTileM  1 kTileN  2 kTileK  3 kStage  4 threads
//   5 smem    6 regs    7 lmem    8 ctas/SM
//
// Callers append their own trailing columns (acc/thread, promotion interval, ...).
template <typename Config, typename Kern>
inline std::vector<int64_t> base_attrs(Kern kern) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kShmSize);
  cudaFuncAttributes fa{};
  cudaFuncGetAttributes(&fa, kern);
  int blocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kern, Config::kThreadNum,
                                                Config::kShmSize);
  return {Config::kTileM,   Config::kTileN, Config::kTileK,
          Config::kStage,   Config::kThreadNum, Config::kShmSize,
          fa.numRegs,       (int64_t)fa.localSizeBytes, blocks};
}

}  // namespace tiletable

// names(): the row's name column, in table order.
#define TILE_TABLE_NAMES(TABLE, FN)                                            \
  std::vector<std::string> FN() {                                              \
    std::vector<std::string> r;                                                \
    TABLE(_TT_NAME_ROW)                                                        \
    return r;                                                                  \
  }
#define _TT_NAME_ROW(id, name, ...) r.push_back(name);

// attrs(id): base_attrs for the row's Config against _TT_KERNEL<Config>.
//
// The kernel is a template *name*, which a macro parameter cannot carry through a nested
// expansion, so the caller sets _TT_KERNEL immediately before this macro and #undefs it after.
#define TILE_TABLE_ATTRS(TABLE, FN)                                            \
  std::vector<int64_t> FN(int64_t v) {                                         \
    switch (v) {                                                               \
      TABLE(_TT_ATTR_ROW)                                                      \
      default: break;                                                          \
    }                                                                          \
    TORCH_CHECK(false, #FN ": no such variant ", v);                           \
  }
#define _TT_ATTR_ROW(id, name, ...)                                            \
  case id: {                                                                   \
    using C = __VA_ARGS__;                                                     \
    return tiletable::base_attrs<C>(_TT_KERNEL<C>);                            \
  }
