// Print the actual (m,n) coordinate each accumulator element maps to, per thread, so the
// hoist can be built on the measured layout instead of an assumed one.
#include <cstdio>
#include <torch/types.h>
#include <torch/extension.h>
#include <cute/tensor.hpp>
#include "../gemm_l40s/csrc/gemm_fp8_tn.cuh"

template <typename Config>
__global__ void probe(int m, int n) {
  using namespace cute;
  if (blockIdx.x || blockIdx.y) return;
  Tensor cD = make_identity_tensor(make_shape(m, n));
  Tensor gcD = local_tile(cD, make_tile(Int<Config::kTileM>{}, Int<Config::kTileN>{}),
                          make_coord(0, 0));
  typename Config::MMA tiled_mma;
  auto thr = tiled_mma.get_slice(threadIdx.x);
  auto tCcD = thr.partition_C(gcD);
  if (threadIdx.x != 0 && threadIdx.x != 1 && threadIdx.x != 4) return;
  printf("thr %d: rank=%d  shape=(%d,%d),%d,%d\n", (int)threadIdx.x,
         (int)rank(tCcD), (int)size<0,0>(tCcD), (int)size<0,1>(tCcD),
         (int)size<1>(tCcD), (int)size<2>(tCcD));
  for (int vm = 0; vm < size<0,0>(tCcD); ++vm)
    for (int vn = 0; vn < size<0,1>(tCcD); ++vn)
      for (int im = 0; im < size<1>(tCcD); ++im)
        for (int in = 0; in < size<2>(tCcD); ++in) {
          auto c = tCcD(make_coord(vm, vn), im, in);
          printf("  thr%d v(%d,%d) i(%d,%d) -> m=%d n=%d\n", (int)threadIdx.x,
                 vm, vn, im, in, (int)get<0>(c), (int)get<1>(c));
        }
}

void run_probe() {
  using C = fp8cfg::GemmConfig<128, 192, 64, 3, 2, 4, 2>;
  probe<C><<<1, C::kThreadNum>>>(1024, 3072);
  cudaDeviceSynchronize();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) { mod.def("run_probe", &run_probe); }
