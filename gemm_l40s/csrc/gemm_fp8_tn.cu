#include "gemm_fp8_tn.cuh"

// Shipped configurations -- chosen from bench/bench_fp8.py (docs/BENCHMARK.md, FP8 section).
// Both promote every 2 k-steps (one 64-wide k-tile): full accumulation precision, no spill.
//   128x192: 250 regs, the fastest tile where N divides 192 (49.2us @ 1024x3072x3072)
//   128x128: 206 regs, acc/thread 64x2 -- covers the N%128 family (4096/8192/...) that 192
//            cannot; measured ~65us @ 1024x3072x3072, so 192 is preferred when both divide.
using Fp8Config192 = fp8cfg::GemmConfig<128, 192, 64, 3, /*kWarpM=*/2, /*kWarpN=*/4,
                                        /*kPromoteSteps=*/2>;
using Fp8Config128 = fp8cfg::GemmConfig<128, 128, 64, 3, /*kWarpM=*/2, /*kWarpN=*/4,
                                        /*kPromoteSteps=*/2>;

namespace {
// N-divisibility dispatch. 192 first: measured faster wherever it applies.
template <typename LaunchFn192, typename LaunchFn128>
torch::Tensor dispatch_on_n(const torch::Tensor &a, const torch::Tensor &b,
                            LaunchFn192 &&run192, LaunchFn128 &&run128) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  const int64_t n = b.size(0);
  if (n % 192 == 0) {
    run192(d);
  } else if (n % 128 == 0) {
    run128(d);
  } else {
    TORCH_CHECK(false, "gemm_fp8: N=", n, " must be a multiple of 192 (fast path) or 128; "
                "pad N or pick a supported hidden size (no predication yet)");
  }
  return d;
}
}  // namespace

torch::Tensor forward_fp8(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                          torch::Tensor scale_b) {
  return dispatch_on_n(
      a, b,
      [&](torch::Tensor &d) { launch_gemm_fp8<Fp8Config192>(d, a, b, scale_a, scale_b); },
      [&](torch::Tensor &d) { launch_gemm_fp8<Fp8Config128>(d, a, b, scale_a, scale_b); });
}

torch::Tensor forward_fp8_blockwise(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                                    torch::Tensor scale_b) {
  return dispatch_on_n(
      a, b,
      [&](torch::Tensor &d) { launch_gemm_fp8_blockwise<Fp8Config192>(d, a, b, scale_a, scale_b); },
      [&](torch::Tensor &d) { launch_gemm_fp8_blockwise<Fp8Config128>(d, a, b, scale_a, scale_b); });
}
