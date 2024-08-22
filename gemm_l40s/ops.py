import os
import torch

from torch.utils.cpp_extension import load

__all__ = ["matmul"]

REMOVE_NVCC_FLAGS = [
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
    ]
for flag in REMOVE_NVCC_FLAGS:
    try:
        torch.utils.cpp_extension.COMMON_NVCC_FLAGS.remove(flag)
    except ValueError:
        pass

if not os.path.exists("build"):
    os.makedirs("build")
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0'
# , '-keep'
gemm_l40s = load(name='gemm_l40s', 
              sources=[
                  './gemm_l40s/csrc/main.cpp', 
                  './gemm_l40s/csrc/gemm_bias_tn.cu', 
                  './gemm_l40s/csrc/gemm_tn.cu', 
              ], 
              extra_cuda_cflags=[
                  '-O2', 
                  '-std=c++17', 
                  '-lcublas', 
                  '-lcublasLt'
              ],
              extra_include_paths=[
                  './gemm_l40s/csrc/cutlass-3.5.0/include',
                  './gemm_l40s/csrc/cutlass-3.5.0/tools/util/include',
              ],
              build_directory="./build")

def matmul(a, b, bias=None):
    if bias is None:
        return gemm_l40s.forward(a, b)
    else:
        return gemm_l40s.forward_bias(a, b, bias)
