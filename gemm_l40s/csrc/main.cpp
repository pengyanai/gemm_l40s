#include <torch/extension.h>

torch::Tensor forward(torch::Tensor a, torch::Tensor b);
torch::Tensor forward_bias(torch::Tensor a, torch::Tensor b,
                           torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", torch::wrap_pybind_function(forward), "forward");
  m.def("forward_bias", torch::wrap_pybind_function(forward_bias),
        "forward_bias");
}