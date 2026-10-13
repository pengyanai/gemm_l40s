#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cutlass/numeric_conversion.h>
#include <cstdio>
#include <cmath>

__global__ void probe(unsigned *mismatches) {
  const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (base >= 66304) return;
  cutlass::Array<float, 8> values;
  for (int i = 0; i < 8; ++i) {
    const int index = base + i;
    if (index < 65536) {
      __nv_bfloat16_raw raw;
      raw.x = static_cast<unsigned short>(index);
      const float value = __bfloat162float(__nv_bfloat16(raw));
      values[i] = isfinite(value) ? value : 0.0f;
    } else {
      const int boundary = (index - 65536) / 6;
      const int variant = (index - 65536) % 6;
      __nv_fp8_e4m3 lo, hi;
      lo.__x = static_cast<unsigned char>(boundary);
      hi.__x = static_cast<unsigned char>(boundary + 1);
      const float midpoint = (float(lo) + float(hi)) * 0.5f;
      const float value = variant % 3 == 0 ? nextafterf(midpoint, -INFINITY)
                         : variant % 3 == 1 ? midpoint : nextafterf(midpoint, INFINITY);
      values[i] = boundary < 126 ? (variant < 3 ? value : -value)
                               : (variant < 3 ? 1e20f : -1e20f);
    }
  }
  auto packed = cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 8>{}(values);
  for (int i = 0; i < 8; ++i) {
    const __nv_fp8_e4m3 scalar(values[i]);
    if (reinterpret_cast<const unsigned char *>(packed.data())[i] != scalar.__x)
      atomicAdd(mismatches, 1u);
  }
}

int main() {
  unsigned *device = nullptr, count = 0;
  cudaError_t error = cudaMalloc(&device, sizeof(unsigned));
  if (error != cudaSuccess) return 2;
  cudaMemset(device, 0, sizeof(unsigned));
  probe<<<33, 256>>>(device);
  error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    std::printf("CONVERSION_ERROR=%s\n", cudaGetErrorString(error));
    return 3;
  }
  cudaMemcpy(&count, device, sizeof(unsigned), cudaMemcpyDeviceToHost);
  cudaFree(device);
  std::printf("CONVERSION_BYTE_DIFFS=%u\n", count);
  return count == 0 ? 0 : 1;
}
