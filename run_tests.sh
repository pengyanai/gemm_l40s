#!/usr/bin/env bash
# Correctness gates. See tests/README.md.
#
#   ./run_tests.sh              everything
#   ./run_tests.sh --main       only the primary paths (bf16 + fp8)
#   ./run_tests.sh --no-gpu     only gates needing neither CUDA nor a compiler
#
# The bf16 gates build bench/variants3.cu once (~4 min of nvcc) into bench/build_tests/;
# ninja no-ops on every later run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

case "${1:-}" in
  --no-gpu) exec python3 -m pytest tests/test_no_gpu.py -v "${@:2}" ;;
  --main)   shift; SEL=(tests/test_bf16.py tests/test_fp8.py) ;;
  *)        SEL=(tests/) ;;
esac

if [ ! -d gemm_l40s/csrc/cutlass-3.5.0/include/cute ]; then
  echo "CUTLASS headers missing -- run: git submodule update --init --depth 1" >&2
  exit 1
fi

exec python3 -m pytest "${SEL[@]}" -v "$@"
