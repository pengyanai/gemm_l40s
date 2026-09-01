#include <torch/extension.h>

torch::Tensor forward(torch::Tensor a, torch::Tensor b);
torch::Tensor forward_bias(torch::Tensor a, torch::Tensor b, torch::Tensor bias);
torch::Tensor forward_fp8(torch::Tensor a, torch::Tensor b, torch::Tensor scale_a,
                          torch::Tensor scale_b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", torch::wrap_pybind_function(forward), "fp16 GEMM, fp16 accumulate");
  m.def("forward_bias", torch::wrap_pybind_function(forward_bias), "fp16 GEMM + bias");
  m.def("forward_fp8", torch::wrap_pybind_function(forward_fp8),
        "e4m3 GEMM, fp32 accumulate, scaled, bf16 out");
}
