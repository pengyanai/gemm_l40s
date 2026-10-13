#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kVec = 8;                 // bf16 per 16-byte load
constexpr int kGroup = 128;             // scale group along K, fixed by the blockwise contract
constexpr int kThrPerGroup = kGroup / kVec;      // 16 threads cover one group
constexpr int kGroupsPerBlock = 8;
constexpr int kThreads = kThrPerGroup * kGroupsPerBlock;
constexpr float kE4M3Max = 448.0f;

struct __align__(16) BF16x8 { __nv_bfloat16 v[kVec]; };
struct __align__(8) FP8x8 { __nv_fp8_e4m3 v[kVec]; };
__device__ __forceinline__ float group_amax(float a) {
  const unsigned mask = ((1u << kThrPerGroup) - 1u)
                        << (kThrPerGroup * ((threadIdx.x % warpSize) / kThrPerGroup));
#pragma unroll
  for (int s = kThrPerGroup / 2; s; s >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(mask, a, s));
  }
  return a;
}

__device__ __forceinline__ void emit(float *val, float amax, FP8x8 &out, float &scale) {
  scale = fmaxf(amax, 1e-12f) / kE4M3Max;
#pragma unroll
  for (int i = 0; i < kVec; ++i) out.v[i] = __nv_fp8_e4m3(val[i] / scale);
}
__global__ void quant_act_kernel(const __nv_bfloat16 *__restrict__ x, __nv_fp8_e4m3 *__restrict__ q,
                                 float *__restrict__ scale, int64_t total_groups, int groups) {
  const int64_t gid = int64_t(blockIdx.x) * kGroupsPerBlock + threadIdx.x / kThrPerGroup;
  if (gid >= total_groups) return;
  const int lane = threadIdx.x % kThrPerGroup;
  const int64_t off = gid * kGroup + lane * kVec;

  BF16x8 in = *reinterpret_cast<const BF16x8 *>(x + off);
  float val[kVec];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    val[i] = __bfloat162float(in.v[i]);
    amax = fmaxf(amax, fabsf(val[i]));
  }
  amax = group_amax(amax);
  FP8x8 out;
  float s;
  emit(val, amax, out, s);
  *reinterpret_cast<FP8x8 *>(q + off) = out;
  if (lane == 0) scale[gid] = s;
  (void)groups;
}
__global__ void silu_mul_quant_kernel(const __nv_bfloat16 *__restrict__ gu,
                                      __nv_fp8_e4m3 *__restrict__ q, float *__restrict__ scale,
                                      int64_t total_groups, int groups, int inter) {
  const int64_t gid = int64_t(blockIdx.x) * kGroupsPerBlock + threadIdx.x / kThrPerGroup;
  if (gid >= total_groups) return;
  const int lane = threadIdx.x % kThrPerGroup;
  const int64_t row = gid / groups, grp = gid % groups;
  const int64_t col = grp * kGroup + lane * kVec;
  const __nv_bfloat16 *g = gu + row * 2 * int64_t(inter) + col;

  BF16x8 gv = *reinterpret_cast<const BF16x8 *>(g);
  BF16x8 uv = *reinterpret_cast<const BF16x8 *>(g + inter);
  float val[kVec];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const float a = __bfloat162float(gv.v[i]);
    val[i] = (a / (1.0f + __expf(-a))) * __bfloat162float(uv.v[i]);
    amax = fmaxf(amax, fabsf(val[i]));
  }
  amax = group_amax(amax);
  FP8x8 out;
  float s;
  emit(val, amax, out, s);
  *reinterpret_cast<FP8x8 *>(q + row * int64_t(inter) + col) = out;
  if (lane == 0) scale[gid] = s;
}

void check_bf16_2d(const torch::Tensor &t, const char *what) {
  TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.is_cuda() && t.is_contiguous() && t.dim() == 2,
              what, " must be a contiguous 2-D bf16 CUDA tensor, got ", t.sizes(), " ",
              t.scalar_type());
}

}  // namespace

std::vector<torch::Tensor> quant_act_bf16(torch::Tensor x) {
  check_bf16_2d(x, "x");
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(k % kGroup == 0, "K=", k, " must be a multiple of ", kGroup);
  const int groups = static_cast<int>(k / kGroup);
  const int64_t total = m * groups;
  auto q = torch::empty({m, k}, x.options().dtype(at::kFloat8_e4m3fn));
  auto scale = torch::empty({m, groups}, x.options().dtype(at::kFloat));
  if (total > 0) {
    const int blocks = static_cast<int>((total + kGroupsPerBlock - 1) / kGroupsPerBlock);
    quant_act_kernel<<<blocks, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3 *>(q.data_ptr()), scale.data_ptr<float>(), total, groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q, scale};
}

std::vector<torch::Tensor> silu_mul_quant_bf16(torch::Tensor gu) {
  check_bf16_2d(gu, "gate_up");
  const c10::cuda::CUDAGuard device_guard(gu.device());
  const int64_t m = gu.size(0), two_i = gu.size(1);
  TORCH_CHECK(two_i % 2 == 0, "gate_up width ", two_i, " must be even");
  const int64_t inter = two_i / 2;
  TORCH_CHECK(inter % kGroup == 0, "intermediate size ", inter, " must be a multiple of ", kGroup);
  const int groups = static_cast<int>(inter / kGroup);
  const int64_t total = m * groups;
  auto q = torch::empty({m, inter}, gu.options().dtype(at::kFloat8_e4m3fn));
  auto scale = torch::empty({m, groups}, gu.options().dtype(at::kFloat));
  if (total > 0) {
    const int blocks = static_cast<int>((total + kGroupsPerBlock - 1) / kGroupsPerBlock);
    silu_mul_quant_kernel<<<blocks, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16 *>(gu.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3 *>(q.data_ptr()), scale.data_ptr<float>(), total, groups,
        static_cast<int>(inter));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q, scale};
}
