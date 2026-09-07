import os, sys, torch, torch.utils.cpp_extension as cpp_ext
sys.path.insert(0, "/tmp/gemm")
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
for f in ("-D__CUDA_NO_HALF_OPERATORS__","-D__CUDA_NO_HALF_CONVERSIONS__",
          "-D__CUDA_NO_BFLOAT16_CONVERSIONS__","-D__CUDA_NO_HALF2_OPERATORS__"):
    try: cpp_ext.COMMON_NVCC_FLAGS.remove(f)
    except ValueError: pass
C = "/tmp/gemm/gemm_l40s/csrc/cutlass-3.5.0"
ext = cpp_ext.load(name="probe_layout", sources=["/tmp/gemm/bench/probe_layout.cu"],
                   extra_cuda_cflags=["-O2","-std=c++17"],
                   extra_include_paths=[C+"/include", C+"/tools/util/include"],
                   build_directory="/tmp/gemm/bench/build_probe", verbose=False)
ext.run_probe(); torch.cuda.synchronize()
