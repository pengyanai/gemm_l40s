// Blockwise activation quantisation, and SwiGLU fused into it.
//
// The python helper this replaces was composed out of torch ops: x.float() materialises an fp32
// copy, the divide materialises another, and the whole thing runs as several launches. On a
// 95 MB problem it reached 69 GB/s, 8% of this card's peak -- it moved roughly four times the
// bytes it needed to. These kernels are single-pass and bandwidth-bound by construction.
//
// silu_mul_quant additionally folds SwiGLU in. That matters for MoE: the chain is
// gate_up GEMM -> silu(gate)*up -> quantise -> down GEMM, and doing the middle two together
// removes a full round trip of the (P, I) intermediate.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int kVec = 8;                 // bf16 per 16-byte load
constexpr int kGroup = 128;             // scale group along K, fixed by the blockwise contract
constexpr int kThrPerGroup = kGroup / kVec;      // 16 threads cover one group
constexpr int kGroupsPerBlock = 8;
constexpr int kThreads = kThrPerGroup * kGroupsPerBlock;
constexpr float kE4M3Max = 448.0f;

struct __align__(16) BF16x8 { __nv_bfloat16 v[kVec]; };
struct __align__(8) FP8x8 { __nv_fp8_e4m3 v[kVec]; };

// amax across the 16 lanes that share a group. The xor distances stay below 16, so each group
// reduces within its own half-warp without a mask.
__device__ __forceinline__ float group_amax(float a) {
#pragma unroll
  for (int s = kThrPerGroup / 2; s; s >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, s));
  }
  return a;
}

__device__ __forceinline__ void emit(float *val, float amax, FP8x8 &out, float &scale) {
  scale = fmaxf(amax, 1e-12f) / kE4M3Max;
  // A true divide, not a reciprocal multiply. e4m3 has three mantissa bits, so a last-ulp
  // difference in the quotient flips whole buckets: the reciprocal form disagreed with the
  // torch path on 0.16% of elements, which would have been a silent source of drift between
  // the two implementations of the same function.
#pragma unroll
  for (int i = 0; i < kVec; ++i) out.v[i] = __nv_fp8_e4m3(val[i] / scale);
}

// x: (M, K) bf16 -> q: (M, K) e4m3, scale: (M, K/128) f32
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

// gu: (M, 2I) bf16, gate in [0, I) and up in [I, 2I) -> q: (M, I) e4m3, scale: (M, I/128) f32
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
    // SiLU in fp32: the fp8 output has 3 mantissa bits, so the activation is not the limit here.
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
  }
  return {q, scale};
}

std::vector<torch::Tensor> silu_mul_quant_bf16(torch::Tensor gu) {
  check_bf16_2d(gu, "gate_up");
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
  }
  return {q, scale};
}
