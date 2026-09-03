# 原始日志

L40S / CUDA 12.9 / torch 2.11.0+cu129 上的实测输出，
[docs/BENCHMARK.md](../../docs/BENCHMARK.md) 里的每个数字都可以在这里查到出处。

| 文件 | 内容 |
|---|---|
| `round1_full.log` | 12 shape × 12 变体主 sweep（fp16），含冷 L2 计时与 cuBLAS 实际选中的 kernel 名 |
| `round2_bf16_swizzle.log` | bf16 vs fp16、group-M swizzle 对照（CUTLASS 3.5.0） |
| `round3_cutlass42_sm80_fp8.log` | CUTLASS 4.2.0.0 对照 / sm_80 vs sm_89 codegen / FP8 上限 |
| `round4_bf16_tuning_c471.log` | bf16 warp 数 / tile / stage / kTileK 调优（CUTLASS 4.7.1） |
| `triton_autotuned.log` | Triton 3.6 autotune 对照组（8 config） |
| `fp8_blockwise_bench.log` | blockwise 路径开销（+26-29% vs per-tensor）与 ops 包装修复后的干净计时 |
| `fp8_sweep.log` | FP8 CuTe kernel：14 个配置 × 4 shape，含 raw / P2 / P4 / per-atom promotion 对照与 `_scaled_mm` 逐元素差 |
| `shape_guard_probe.log` | 非整除 shape 的越界 / 静默错误 / 崩溃实证 |
