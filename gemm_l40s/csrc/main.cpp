#include <torch/extension.h>

#include <optional>
#include <vector>

torch::Tensor forward(torch::Tensor a, torch::Tensor b);
torch::Tensor forward_bias(torch::Tensor a, torch::Tensor b, torch::Tensor bias);
torch::Tensor forward_fp8(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                          torch::Tensor scale_b, std::optional<torch::Tensor> out);
torch::Tensor forward_fp8_blockwise(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                                    torch::Tensor scale_b, std::optional<torch::Tensor> out);
std::vector<int64_t> fp8_tile_choice(int64_t m, int64_t n, bool blockwise);
torch::Tensor forward_fp8_moe(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                              torch::Tensor scale_b, torch::Tensor sorted_token_ids,
                              torch::Tensor expert_ids, int64_t block_m,
                              std::optional<torch::Tensor> out);
std::vector<torch::Tensor> forward_fp8_act(torch::Tensor a, torch::Tensor b,
                                           torch::Tensor scale_a, torch::Tensor scale_b,
                                           std::optional<torch::Tensor> act_out,
                                           std::optional<torch::Tensor> scale_out);
std::vector<torch::Tensor> forward_fp8_moe_act(torch::Tensor a, torch::Tensor b,
                                               torch::Tensor scale_a, torch::Tensor scale_b,
                                               torch::Tensor sorted_token_ids,
                                               torch::Tensor expert_ids, int64_t block_m,
                                               std::optional<torch::Tensor> act_out,
                                               std::optional<torch::Tensor> scale_out);
std::vector<torch::Tensor> forward_fp8_swiglu_act(torch::Tensor a, torch::Tensor b,
                                                  torch::Tensor scale_a, torch::Tensor scale_b,
                                                  std::optional<torch::Tensor> act_out,
                                                  std::optional<torch::Tensor> scale_out);
std::vector<int64_t> fp8_moe_block_sizes();
std::vector<torch::Tensor> quant_act_bf16(torch::Tensor x);
std::vector<torch::Tensor> silu_mul_quant_bf16(torch::Tensor gu);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", torch::wrap_pybind_function(forward), "fp16 GEMM, fp16 accumulate");
  m.def("forward_bias", torch::wrap_pybind_function(forward_bias), "fp16 GEMM + bias");
  m.def("forward_fp8", torch::wrap_pybind_function(forward_fp8),
        "e4m3 GEMM, fp32 accumulate, scaled, bf16 out", py::arg("a"), py::arg("b"),
        py::arg("scale_a"), py::arg("scale_b"), py::arg("out") = std::nullopt);
  m.def("forward_fp8_blockwise", torch::wrap_pybind_function(forward_fp8_blockwise),
        "e4m3 GEMM, 1x128 activation + 128x128 weight block scales, bf16 out", py::arg("a"),
        py::arg("b"), py::arg("scale_a"), py::arg("scale_b"), py::arg("out") = std::nullopt);
  m.def("fp8_tile_choice", torch::wrap_pybind_function(fp8_tile_choice),
        "dispatch introspection: {id, kTileM, kTileN, kTileK, kStage} for (M, N, blockwise)");
  m.def("forward_fp8_moe", torch::wrap_pybind_function(forward_fp8_moe),
        "grouped e4m3 GEMM over experts, blockwise scales, bf16 out", py::arg("a"), py::arg("b"),
        py::arg("scale_a"), py::arg("scale_b"), py::arg("sorted_token_ids"),
        py::arg("expert_ids"), py::arg("block_m"), py::arg("out") = std::nullopt);
  m.def("forward_fp8_act", torch::wrap_pybind_function(forward_fp8_act),
        "e4m3 GEMM writing the next layer's fp8 activation + per-128-group scales (B2)",
        py::arg("a"), py::arg("b"), py::arg("scale_a"), py::arg("scale_b"),
        py::arg("act_out") = std::nullopt, py::arg("scale_out") = std::nullopt);
  m.def("forward_fp8_moe_act", torch::wrap_pybind_function(forward_fp8_moe_act),
        "grouped e4m3 GEMM writing fp8 activations + per-128-group scales (B2)",
        py::arg("a"), py::arg("b"), py::arg("scale_a"), py::arg("scale_b"),
        py::arg("sorted_token_ids"), py::arg("expert_ids"), py::arg("block_m"),
        py::arg("act_out") = std::nullopt, py::arg("scale_out") = std::nullopt);
  m.def("forward_fp8_swiglu_act", torch::wrap_pybind_function(forward_fp8_swiglu_act),
        "e4m3 GEMM with fused SwiGLU (w1=[2F,K]) writing fp8 activation + per-128-group scales",
        py::arg("a"), py::arg("b"), py::arg("scale_a"), py::arg("scale_b"),
        py::arg("act_out") = std::nullopt, py::arg("scale_out") = std::nullopt);
  m.def("fp8_moe_block_sizes", torch::wrap_pybind_function(fp8_moe_block_sizes),
        "flat (block_m, kTileN) pairs the grouped path supports");
  m.def("quant_act_bf16", torch::wrap_pybind_function(quant_act_bf16),
        "single-pass 1x128 blockwise activation quantisation, bf16 -> e4m3 + f32 scales");
  m.def("silu_mul_quant_bf16", torch::wrap_pybind_function(silu_mul_quant_bf16),
        "SwiGLU fused with blockwise quantisation: (M,2I) bf16 -> (M,I) e4m3 + f32 scales");
}
