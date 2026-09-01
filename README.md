# gemm_l40s

L40S (sm_89) 上的 CuTe FP16 GEMM kernel，`D[M,N] = A[M,K] @ B[N,K]^T`（TN 布局）。
基于 CUTLASS 的 CuTe 层手写，把 `CollectiveMma` 藏起来的那一层完整摊开：
多级 `cp.async` 流水、smem swizzle、`ldmatrix`、经 smem 中转的 epilogue。

```
gemm_l40s/csrc/gemm_tn.cu        kernel + config（约 210 + 110 行）
gemm_l40s/csrc/gemm_bias_tn.cu   带 bias 的变体（演示自定义 epilogue）
gemm_l40s/csrc/cutlass-3.5.0/    CUTLASS submodule（目录名是历史遗留，内容为 v4.7.1）
docs/                            原理拆解、设计定律、改造路线
bench/                           变体 benchmark 与原始数据
```

## 用法

```bash
git submodule update --init --depth 1
python test.py
```

```python
from gemm_l40s.ops import matmul
c = matmul(a, b)                 # a:(M,K) b:(N,K) fp16, contiguous
c = matmul(a, b, bias=bias)      # bias:(N,)
```

> **当前形状契约**：M / N / K 必须分别被 **128 / 192 / 32** 整除。
> kernel 没有 predication，不满足时会静默算错或崩溃（见
> [docs/BENCHMARK.md 数据 7](docs/BENCHMARK.md)）。补法见
> [docs/ROADMAP.md P0-1](docs/ROADMAP.md)。

## L40S 实测（fp16，中位延迟）

完整数据 12 shape × 12 变体见 [docs/BENCHMARK.md](docs/BENCHMARK.md)。

| M×N×K | cuBLAS | 本 kernel | 比值 |
|---|---|---|---|
| 1024×3072×3072 | 127.8us | **89.8us** | **1.42×** |
| 2048×3072×3072 | 218.6us | 176.1us | 1.24× |
| 8192×12288×3072 | 3433.5us | 3035.6us | 1.13× |
| 4096×3072×3072 | 335.3us | 365.1us | 0.92× |
| 256×3072×3072 | 42.7us | 72.0us | 0.59× |

**优势来源是 tile 尺寸，不是实现技巧**：`1.42× ≈ tile 1.28× × 累加位宽 1.07× × 其余 1.04×`。
`kTileN=192` 在 3072×1024 上给出 128 个 CTA，L40S 有 142 个 SM → **0.90 wave，一波干完零尾波**。
换 shape 就需要换 tile，而当前只有一个，所以 12 个 shape 里有 4 个跑输 cuBLAS。

精度注意：本 kernel 用 **fp16 累加**（`SM80_16x8x16_F16F16F16F16_TN`），
cuBLAS 默认 fp32 累加。同 shape 下最大绝对误差约 2e-2 vs 9.9e-4。

## 三条可手算的设计定律

调 tile 之前先算这三个数，能省掉大部分试错。完整推导与实测验证见
[docs/DESIGN_RULES.md](docs/DESIGN_RULES.md)。

```
1) waves      = ⌈M/kTileM⌉ × ⌈N/kTileN⌉ / (SM_COUNT × ctas_per_sm)
   目标：落在整数正下方（0.90、1.90…）。waves=1.05 最差，尾波浪费 95%。

2) acc/thread = kTileM × kTileN / kThreadNum
   f32 累加下 > 128 必溢出到 local memory（255 寄存器上限）。
   kThreadNum 是设计变量（warp 网格），不是常数。

3) 两处 copy 的线程布局必须按参数推，不能写死：
   G2SCopyA ≡ (kThreadNum/(kTileK/8), kTileK/8)
   S2GCopyC ≡ (kMmaPM,               kMmaPN/8)
   两者只在 kThreadNum=128 / kTileK=32 / kMmaPM=kMmaPN=32 时恰好都等于 (32,4)。
```

## 文档

| 文档 | 内容 |
|---|---|
| [docs/KERNEL_ANATOMY.md](docs/KERNEL_ANATOMY.md) | 原理逐层拆解：多级流水的计数语义、swizzle、epilogue、TiledMMA |
| [docs/DESIGN_RULES.md](docs/DESIGN_RULES.md) | 三条设计定律 + 实测验证 + 可直接用的 tile 选择函数 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | 改造路线，每项含代码与预期收益 |
| [docs/BF16_TUNING.md](docs/BF16_TUNING.md) | bf16 方案：warp 数杠杆 + FP8 blockwise |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | 完整实测数据与复现方法 |
| [bench/README.md](bench/README.md) | 变体 benchmark 工具 |

## 已知改进方向

按收益排序，详见 [docs/ROADMAP.md](docs/ROADMAP.md)：

| | 事项 | 收益 |
|---|---|---|
| P0 | 形状断言 → 真 predication（`CP_ASYNC_*_ZFILL`） | 把静默错误变成明确失败 |
| P0 | 三处硬编码参数化（warp 网格 + 两处 copy 布局 + 类型擦除 smem） | 解锁后面全部优化 |
| P1 | tile 分发表（按定律 1 选） | 小 shape **+74%**，大 shape +8~14% |
| P1 | bf16 走 8 warp（按定律 2） | 0.40-0.58× → **0.94-1.37×** cuBLAS |
| P2 | FP8 blockwise（CUTLASS 4.7.1 已有 SM89 + bf16 输出配置） | **365 TFLOPS**，fp16 的 1.5-1.75× |
| P2 | Split-K / Stream-K | M=256 时 SM 空转 78%，可拿 1.5×+ |

已实测确认**无效**的方向：L2 group-M rasterization（L40S 有 96MB L2，装得下整个 B）、
`TORCH_CUDA_ARCH_LIST` 改 8.9（与 8.0 性能无差异）、提高占用率（不是瓶颈）。

## 环境

L40S / CUDA 12.9 / PyTorch 2.11.0+cu129 / CUTLASS 4.7.1（3.5.0 与 4.2.0.0 亦验证过，
零改动编译通过且性能一致）。

`ops.py` 目前硬编码 `TORCH_CUDA_ARCH_LIST='8.0'`——在 L40S 上靠同主版本 cubin 兼容运行，
实测与 sm_89 编译性能无差异，但换到 Hopper 会失效。
