#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export GEMM_ARCH=8.9 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
touch gemm_l40s/csrc/gemm_fp8_tn.cuh gemm_l40s/csrc/gemm_fp8_tn.cu gemm_l40s/csrc/gemm_tn.cu gemm_l40s/csrc/gemm_bias_tn.cu
python -c 'import gemm_l40s.ops'
sha256sum gemm_l40s/csrc/gemm_fp8_tn.cuh gemm_l40s/csrc/gemm_fp8_tn.cu build/gemm_l40s.so
python -m pytest tests -q
nvcc -arch=sm_89 -O2 -std=c++17 -I gemm_l40s/csrc/cutlass-3.5.0/include bench/cutlass_conversion_probe.cu -o build/conversion_probe
build/conversion_probe
compute-sanitizer --tool memcheck --error-exitcode 93 python bench/sanitizer_probe.py
compute-sanitizer --tool racecheck --error-exitcode 94 python bench/sanitizer_probe.py
