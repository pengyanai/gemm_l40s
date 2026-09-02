# gemm_l40s

L40S (sm_89) 上的 CuTe FP16 GEMM kernel，`D[M,N] = A[M,K] @ B[N,K]^T`（TN 布局）。
基于 CUTLASS 的 CuTe 层手写，把 `CollectiveMma` 藏起来的那一层完整摊开：
多级 `cp.async` 流水、smem swizzle、`ldmatrix`、经 smem 中转的 epilogue。

```
gemm_l40s/csrc/gemm_tn.cu        fp16 kernel + config（约 210 + 110 行）
gemm_l40s/csrc/gemm_bias_tn.cu   带 bias 的变体（演示自定义 epilogue）
gemm_l40s/csrc/gemm_fp8_tn.cuh   FP8 (e4m3) kernel：fp32 promotion、scale epilogue、bf16 输出
gemm_l40s/csrc/cutlass-3.5.0/    CUTLASS submodule（目录名是历史遗留，内容为 v4.7.1）
docs/                            原理拆解、设计定律、改造路线
bench/                           变体 benchmark 与原始数据
tests/                           正确性 gates（结构等价、精度预算、形状契约）
```

## 用法

```bash
git submodule update --init --depth 1
./run_tests.sh --main         # bf16 + fp8 的正确性 gates
./run_tests.sh                # 全部 gates，见 tests/README.md
```

```python
from gemm_l40s.ops import matmul, matmul_fp8
c = matmul(a, b)                          # fp16: a:(M,K) b:(N,K) contiguous -> fp16
c = matmul(a, b, bias=bias)               # bias:(N,)
y = matmul_fp8(a8, b8, scale_a, scale_b)  # e4m3 -> bf16; scale: float / (M,) / (N,)

from gemm_l40s.ops import matmul_fp8_blockwise, quant_fp8_activation, quant_fp8_weight
a8, sa = quant_fp8_activation(x)          # (M,K) -> e4m3 + (M, K/128) 组 scale
b8, sb = quant_fp8_weight(w)              # (N,K) -> e4m3 + (N/128, K/128) 块 scale
y = matmul_fp8_blockwise(a8, b8, sa, sb)  # DeepSeek-V3 / W8A8 blockwise -> bf16
```

blockwise 的 scale 骑在 rule-4 的 fp32 promotion 上（FADD→FMA，寄存器不变），
开销 +26-29%，uniform scale 时与 per-tensor 路径逐位相同。

> **当前形状契约**：fp16 路径 M / N / K 必须分别被 **128 / 192 / 32** 整除，FP8 路径是
> **128 / 192 / 64**。fp16 kernel 没有 predication，不满足时会静默算错或崩溃；FP8 路径有
> `TORCH_CHECK`（见
> [docs/BENCHMARK.md 数据 7](docs/BENCHMARK.md)）。补法见
> [docs/ROADMAP.md P0-1](docs/ROADMAP.md)。

## L40S 实测

完整数据见 [docs/BENCHMARK.md](docs/BENCHMARK.md)。三条精度路径的现状：

### bf16 —— 训练精度，当前的主要目标

sm_89 上 bf16 只有一个 MMA 原子（`SM80_16x8x16_F32BF16BF16F32_TN`，强制 f32 累加）。
把 fp16 的配置直接搬过来会**寄存器溢出**，只有 cuBLAS 的 0.40-0.58×；
把 warp 网格从 4 改成 8（`acc/thread` 192→96）后溢出消失：

| M×N×K | cuBLAS bf16 | 原配置直接搬 | **8-warp** |
|---|---|---|---|
| 1024×3072×3072 | 118.2us | 204.0us (0.58×) | **86.3us (1.37×)** |
| 4096×3072×3072 | 317.1us | 785.1us (0.40×) | 316.7us (1.00×) |
| 4096×6144×6144 | 1471.5us | 2959.8us (0.50×) | 1430.5us (1.03×) |
| 8192×12288×3072 | 3054.2us | 5925.5us (0.52×) | 2905.8us (1.05×) |

方案与完整探索见 [docs/BF16_TUNING.md](docs/BF16_TUNING.md)。
配置目前在 [`bench/variants3.cu`](bench/variants3.cu)（warp 网格已参数化），
由 [`tests/test_bf16.py`](tests/test_bf16.py) 把关。

### FP8 —— L40S 上唯一显著快过 cuBLAS 的路径（已实现）

`ops.matmul_fp8`：e4m3 输入、fp32 累加（带 promotion）、per-tensor / per-row / per-col scale、bf16 输出。

| M×N×K | cuBLAS bf16 | `torch._scaled_mm` | **本 kernel** | vs `_scaled_mm` | vs cuBLAS bf16 |
|---|---|---|---|---|---|
| 1024×3072×3072 | 118.1us | 79.6us / 243 TF | **49.2us / 392 TF** | **1.62×** | **2.40×** |
| 4096×3072×3072 | 318.4us | 213.4us / 362 TF | **204.2us / 379 TF** | 1.04× | 1.56× |
| 4096×6144×6144 | 1438.2us | 891.6us / 347 TF | **848.3us / 365 TF** | 1.05× | 1.70× |
| 8192×12288×3072 | 3021.6us | 1880.3us / 329 TF | **1840.4us / 336 TF** | 1.02× | 1.64× |

精度与 `_scaled_mm` 同级。两个要点，详见 [docs/KERNEL_ANATOMY.md §6](docs/KERNEL_ANATOMY.md)：

- 从 fp16 kernel 到 e4m3 只改五处（原子、`kTileK`、字节级等价的 swizzle、按参数推的线程布局、累加）。
- **sm_89 fp8 tensor core 的累加不是全精度 fp32**（每步 ~2⁻¹³）。必须定期把部分和 FADD 进
  fp32 寄存器；每 64 K 一次只慢 3.5%。第一版没做这一步，误差正好是 CUTLASS 的 2 倍——
  [定律 4](docs/DESIGN_RULES.md)。

### fp16 —— 出货路径

`matmul()` 目前只支持 fp16，用 fp16 累加。

| M×N×K | cuBLAS | 本 kernel | 比值 |
|---|---|---|---|
| 1024×3072×3072 | 127.8us | **89.8us** | **1.42×** |
| 2048×3072×3072 | 218.6us | 176.1us | 1.24× |
| 8192×12288×3072 | 3433.5us | 3035.6us | 1.13× |
| 4096×3072×3072 | 335.3us | 365.1us | 0.92× |
| 256×3072×3072 | 42.7us | 72.0us | 0.59× |

**优势来源是 tile 尺寸，不是实现技巧**：`1.42× ≈ tile 1.28× × 累加位宽 1.07× × 其余 1.04×`。
`kTileN=192` 在 3072×1024 上给出 128 个 CTA，L40S 有 142 个 SM → **0.90 wave 零尾波**。
换 shape 就需要换 tile，而当前只有一个，所以 12 个 shape 里有 4 个跑输 cuBLAS。

精度注意：fp16 累加的最大绝对误差约 2e-2，cuBLAS 的 fp32 累加是 9.9e-4。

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
| [tests/README.md](tests/README.md) | 正确性 gates 与推导出来的精度预算 |

## 已知改进方向

按收益排序，详见 [docs/ROADMAP.md](docs/ROADMAP.md)：

| | 事项 | 收益 |
|---|---|---|
| P0 | 形状断言 → 真 predication（`CP_ASYNC_*_ZFILL`） | 把静默错误变成明确失败 |
| P0 | 三处硬编码参数化（warp 网格 + 两处 copy 布局 + 类型擦除 smem） | 解锁后面全部优化 |
| P1 | tile 分发表（按定律 1 选） | 小 shape **+74%**，大 shape +8~14% |
| P1 | bf16 走 8 warp（按定律 2） | 0.40-0.58× → **0.94-1.37×** cuBLAS |
| P2 | ~~FP8 CuTe kernel + 128×128 blockwise scale~~ **均已落地** | 392 TFLOPS，cuBLAS bf16 的 2.4× |
| P2 | Split-K / Stream-K | M=256 时 SM 空转 78%，可拿 1.5×+ |

已实测确认**无效**的方向：L2 group-M rasterization（L40S 有 96MB L2，装得下整个 B）、
`TORCH_CUDA_ARCH_LIST` 改 8.9（与 8.0 性能无差异）、提高占用率（不是瓶颈）。

## 环境

L40S / CUDA 12.9 / PyTorch 2.11.0+cu129 / CUTLASS 4.7.1（3.5.0 与 4.2.0.0 亦验证过，
零改动编译通过且性能一致）。

`ops.py` 默认 `TORCH_CUDA_ARCH_LIST='8.9'`（可用环境变量覆盖）：FP8 路径用的
`SM89_16x8x32` 原子只在 `__CUDA_ARCH__ >= 890` 下启用。fp16 路径 8.0 与 8.9 实测无差异。
