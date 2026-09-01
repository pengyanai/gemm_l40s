#!/usr/bin/env bash
# Derive the benchmark kernel headers from the canonical kernel source.
#
# bench/ must measure THE SHIPPED KERNEL, not a copy that silently drifts from it.
# So both headers are generated from gemm_l40s/csrc/gemm_tn.cu by a recorded transform:
#
#   gemm_kernel.cuh      = gemm_tn.cu lines 1..210 (includes + kernel body), plus
#                          (a) #pragma once
#                          (b) #include <torch/extension.h>
#                          (c) type-erased dynamic shared memory (see below)
#   gemm_kernel_swz.cuh  = gemm_kernel.cuh with ONLY the blockIdx -> tile mapping replaced
#                          (2D grid -> 1D grid + group-M rasterization)
#
# (c) is required, not cosmetic: `extern __shared__ T shm_data[]` with a template T cannot be
# instantiated twice with different T in one translation unit
#   nvcc: "declaration is incompatible with previous shm_data"
# which is exactly what a fp16-vs-bf16 comparison needs.
#
# Re-run after touching gemm_tn.cu; `git diff` then shows whether the benchmark drifted.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/../gemm_l40s/csrc/gemm_tn.cu"
OUT_PLAIN="$HERE/gemm_kernel.cuh"
OUT_SWZ="$HERE/gemm_kernel_swz.cuh"

[ -f "$SRC" ] || { echo "missing $SRC" >&2; exit 1; }
# line 210 is the closing brace of gemm_tn(); line 211+ is the config namespace we replace.
KERNEL_END=210
grep -q '^}$' <(sed -n "${KERNEL_END}p" "$SRC") || {
  echo "gemm_tn.cu line $KERNEL_END is no longer the kernel's closing brace -- update KERNEL_END" >&2
  exit 1
}

{ echo '#pragma once'; sed -n "1,${KERNEL_END}p" "$SRC"; } \
  | sed -e 's|^#include <torch/types.h>$|#include <torch/types.h>\
#include <torch/extension.h>|' \
  | perl -0pe 's|  extern __shared__ T shm_data\[\];|  // NOTE: the original writes `extern __shared__ T shm_data[]`, which cannot be instantiated\n  // twice with different T in one TU (nvcc: declaration is incompatible). Type-erased form:\n  extern __shared__ __align__(16) char smem_raw[];\n  T *shm_data = reinterpret_cast<T *>(smem_raw);|' \
  > "$OUT_PLAIN"

# swizzled copy: identical body, only the CTA -> tile mapping differs
sed -e 's|^#pragma once$|#pragma once\
// AUTO-DERIVED from gemm_kernel.cuh: identical body, only the blockIdx->tile mapping differs.|' \
    -e 's|gemm_tn(void \*Dptr|gemm_tn_swz(void *Dptr|' \
    -e 's|^  int ix = blockIdx.x;|  // group-M rasterization: consecutive CTAs walk down a column strip of width kGroupM,\
  // so the same B tiles stay resident in L2 across the strip.\
  constexpr int kGroupM = Config::kGroupM;\
  int ntm = (m + kTileM - 1) / kTileM;\
  int ntn = (n + kTileN - 1) / kTileN;\
  int bid = blockIdx.x;\
  int tiles_per_group = kGroupM * ntn;\
  int gid = bid / tiles_per_group;\
  int off = bid - gid * tiles_per_group;\
  int gm = (ntm - gid * kGroupM) < kGroupM ? (ntm - gid * kGroupM) : kGroupM;\
  int iy = gid * kGroupM + (off % gm);\
  int ix = off / gm;\
  (void)ntn;|' \
    -e '/^  int iy = blockIdx.y;$/d' \
    "$OUT_PLAIN" > "$OUT_SWZ"

echo "generated:"
for f in "$OUT_PLAIN" "$OUT_SWZ"; do printf '  %s  %s\n' "$(md5 -q "$f" 2>/dev/null || md5sum "$f" | cut -d' ' -f1)" "${f##*/}"; done
