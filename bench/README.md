# bench — 变体 benchmark

用来回答"换个 tile / 换个精度 / 换个 warp 数会怎样"，以及为
[docs/DESIGN_RULES.md](../docs/DESIGN_RULES.md) 的三条定律提供实测依据。

## 设计约束：measure the shipped kernel

所有变体的 kernel body 与 `gemm_l40s/csrc/gemm_tn.cu` **逐字节相同**——
`gemm_kernel.cuh` 和 `gemm_kernel_swz.cuh` 不是手抄的副本，而是由
[`gen_kernel_headers.sh`](gen_kernel_headers.sh) 从 kernel 源生成的：

```bash
./bench/gen_kernel_headers.sh     # 改过 gemm_tn.cu 后重跑，git diff 就能看出 bench 是否漂移
```

生成时只做三件事，每件都有必要性（脚本里有注释）：

1. 加 `#pragma once`、`#include <torch/extension.h>`；
2. 把 `extern __shared__ T shm_data[]` 换成类型擦除形式——模板类型的 `extern __shared__`
   **同一编译单元内无法用两种 `T` 实例化**（nvcc: `declaration is incompatible`），
   而 fp16-vs-bf16 对照正好需要；
3. `_swz` 版本额外只替换 `blockIdx → tile` 的映射（2D grid → 1D grid + group-M 重排）。

变体之间的差别只在 **config 模板参数**，保证比较的是配置而不是实现。

## 文件

| 文件 | 作用 |
|---|---|
| `gen_kernel_headers.sh` | 从 `gemm_tn.cu` 生成下面两个头文件 |
| `gemm_kernel.cuh` | 原版 kernel body（生成物） |
| `gemm_kernel_swz.cuh` | 仅 CTA→tile 映射不同的版本（生成物） |
| `variants.cu` | 12 个 fp16 tile / stage / 累加位宽变体 |
| `variants2.cu` | bf16 + group-M swizzle |
| `variants3.cu` | **warp 网格参数化**（`kWarpM_/kWarpN_`）+ 三处线程布局按参数推导 |
| `variants_fp8.cu` / `bench_fp8.py` | FP8 config sweep（tile × stages × warps × promotion 策略）vs `torch._scaled_mm`；含 blockwise 路径开销测量 |
| `bench.py` | 主 sweep（12 shape × 12 变体），含冷 L2 计时、cuBLAS kernel 名抓取 |
| `bench2.py` | bf16 / swizzle 对照，`CUTLASS_DIR` 切版本 |
| `bench3.py` | bf16 调优 sweep，打印 `acc/thread`、`regs`、`lmem`、`ctas/SM` |
| `bench_triton.py` | Triton autotune 对照组 |
| `bench_orig.py` | 直接跑 `gemm_l40s.ops.matmul`（走 `ops.py` 的原样配置） |
| `probe_fp8.py` | `torch._scaled_mm` 的 FP8 上限 |
| `probe_extra.py` | 形状契约边界实证（**会触发 CUDA 崩溃，单独进程跑**） |
| `podpush.sh` / `podpush_big.sh` | 往远程 cluster pod 投文件 |
| `data/` | 全部原始日志，见 [data/README.md](data/README.md) |

## 跑法

```bash
git submodule update --init --depth 1
export CUTLASS_DIR=$PWD/gemm_l40s/csrc/cutlass-3.5.0   # 目录名是历史遗留，内容是 v4.7.1
export GEMM_ARCH=8.9                                    # L40S；ops.py 里写死的是 8.0

./bench/gen_kernel_headers.sh
python3 bench/bench.py --cold --json out.json          # 主 sweep
python3 bench/bench2.py                                # bf16 + swizzle
python3 bench/bench3.py                                # bf16 warp / tile / stage 调优
python3 bench/bench_triton.py                          # Triton 对照
python3 bench/probe_fp8.py                             # FP8 上限
python3 bench/probe_extra.py                           # 形状边界（会崩）
```

计时用 `torch.cuda.Event` 取**中位数**（不是均值），warmup 20 + 计时 100 次。
`--cold` 在每次调用前用 256 MB 缓冲冲刷 L2——L40S 的 L2 有 96 MB，
不冲刷的话小 shape 的 A/B 全驻留，测出来是"假热"数字（冷热差可达 30%）。

## 在远程 cluster L40S 容器上跑

```bash
J=<job-name>
./bench/podpush.sh     $J bench/bench3.py /tmp/gemm/bench/bench3.py   # 小文件
./bench/podpush_big.sh $J cutlass_inc.tgz /tmp/gemm/inc.tgz           # 大文件（20k 分块）
remote-cli job exec $J -- "cd /tmp/gemm; export CUTLASS_DIR=...; setsid nohup python3 -u bench/bench3.py < /dev/null > /tmp/gemm/out.log 2>&1 &"
```

`remote-cli` 的 WAF 限制（踩过的坑）：管道和重定向不能同时出现；命令里不能有单引号或 `$()`；
`base64 -d | cmd` 会被拦；20000 字符/块的 `echo -n ... > file` 能过。
每块写独立文件再 `cat` 合并，这样命令是幂等的（remote-cli 可能重放）。
