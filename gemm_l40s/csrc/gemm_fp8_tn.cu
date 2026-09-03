#include "gemm_fp8_tn.cuh"

// Shipped configuration -- chosen from bench/bench_fp8.py (docs/BENCHMARK.md, FP8 section).
// fp32 promotion every 2 k-steps (one 64-wide k-tile): full accumulation precision for +3.5%,
// and the only promoted variant of this tile that does not spill (250 regs).
using ShippedFp8Config = fp8cfg::GemmConfig<128, 192, 64, 3, /*kWarpM=*/2, /*kWarpN=*/4,
                                            /*kPromoteSteps=*/2>;

torch::Tensor forward_fp8(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                          torch::Tensor scale_b) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  launch_gemm_fp8<ShippedFp8Config>(d, a, b, scale_a, scale_b);
  return d;
}

torch::Tensor forward_fp8_blockwise(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                                    torch::Tensor scale_b) {
  auto d = torch::empty({a.size(0), b.size(0)}, a.options().dtype(torch::kBFloat16));
  launch_gemm_fp8_blockwise<ShippedFp8Config>(d, a, b, scale_a, scale_b);
  return d;
}
