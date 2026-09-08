# 改造路线

按性价比排序。每项给出**改什么、怎么改、收益多少**。收益数字全部来自
[BENCHMARK.md](BENCHMARK.md) 的 L40S 实测。

**目标精度是 bf16（训练）和 FP8（推理）**；fp16 是现有出货路径，不是发展方向。
路线按此排序。

| 优先级 | 事项 | 精度 | 收益 | 依赖 |
|---|---|---|---|---|
| [P0-1](#p0-1-形状契约) | 形状契约：断言 → predication | 全部 | 静默错误变明确失败 | — |
| [P0-2](#p0-2-参数化三处硬编码) | 参数化三处硬编码 | 全部 | **bf16/fp8 的前置条件** | — |
| [P1-2](#p1-2-bf16-走-8-warp) | **bf16 走 8 warp** | **bf16** | **0.40-0.58× → 0.94-1.37×** cuBLAS | P0-2 |
| [P2-1](#p2-1-fp8-blockwise) | **FP8 CuTe kernel（bf16 输出）** — **已落地**，`gemm_fp8_tn.cuh` | **fp8** | **336-392 TFLOPS，`_scaled_mm` 的 1.02-1.62×，cuBLAS bf16 的 1.56-2.40×** | 独立 |
| [P1-1](#p1-1-tile-分发表) | Tile 分发表 | 全部 | 小 shape **+74%**，大 shape +8~14% | P0-2 |
| [P2-2](#p2-2-split-k--stream-k) | Split-K / Stream-K | 全部 | 小 M 已由 predication + tile 分发解决（1.13-1.23× 领先）；Stream-K 仍可简化 tile 表 | 可选 |
| [P3-1](#p3-1-bias-epilogue-向量化) | bias epilogue 向量化 | fp16 | ~1.4% | — |

P0-2 之所以是 bf16 和 FP8 的共同前置：两者都必须改 warp 网格
（bf16 为了不溢出，FP8 因为 atom 的 K 从 16 变 32），而改 warp 网格就会改变
`kMmaPM/kMmaPN`，进而改变 epilogue 的线程布局——写错是**静默算错**。
[`tests/test_bf16.py`](../tests/test_bf16.py) 的零容差 one-hot 门就是为此存在。

---

## P0-1 形状契约

`forward()` 用 `ceil-div` 算 grid，但 kernel 没有 predication。当前**只对 M/N/K 分别被
128/192/32 整除的 shape 成立**，而调用方没有任何检查。

### 第一步：把契约显式化（先做这个）

```cpp
torch::Tensor forward(torch::Tensor a, torch::Tensor b) {
  const int m = a.size(0), k = a.size(1), n = b.size(0);
  using Config = config::GemmConfig<cute::half_t, 128, 192, 32, 3>;
  TORCH_CHECK(m % Config::kTileM == 0 && n % Config::kTileN == 0 && k % Config::kTileK == 0,
              "gemm_l40s requires M%", Config::kTileM, "==0, N%", Config::kTileN,
              "==0, K%", Config::kTileK, "==0; got ", m, "x", n, "x", k);
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "gemm_l40s requires contiguous inputs");
  ...
}
```

不加断言的三种越界死法（实测）见[附录 #10](APPENDIX_PITFALLS.md)，
原始数据 `bench/data/shape_guard_probe.log`。

### 第二步：换成真 predication（要支持任意 shape 时）

CUTLASS 3.5 与 4.7.1 都提供了现成原语：

```cpp
// gmem -> smem：越界位置自动填 0，不需要分支
using g2s_copy_op = SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>;

// 配合 predicate tensor
Tensor cA = make_identity_tensor(make_shape(size<0>(gA), size<1>(gA)));   // 坐标张量
Tensor tAcA = g2s_thr_copy_a.partition_S(cA);
Tensor tApA = make_tensor<bool>(make_shape(size<1>(tAsA_copy), size<2>(tAsA_copy)));
CUTE_UNROLL
for (int i = 0; i < size<0>(tApA); ++i)
  for (int j = 0; j < size<1>(tApA); ++j)
    tApA(i, j) = get<0>(tAcA(0, i, j)) + iy * kTileM < m;

cute::copy_if(g2s_tiled_copy_a, tApA, tAgA_copy(_,_,_,itile), tAsA_copy(_,_,_,ismem_write));

// epilogue 的 smem -> gmem 同理用 copy_if
```

对照实现：`include/cutlass/gemm/collective/sm80_mma_multistage.hpp`。

---

## P0-2 参数化三处硬编码

这三处都被静默耦合到 `kThreadNum=128 / kTileK=32 / kMmaPM=kMmaPN=32`。
**不改这三处，P1 和 P2 的任何一项都做不了**（改了会静默算错）。

完整代码与推导见 [DESIGN_RULES.md 定律 3](DESIGN_RULES.md)。摘要：

```cpp
template <typename T_, int kTileM_, int kTileN_, int kTileK_, int kStage_,
          typename MmaOp_, int kWarpM_ = 2, int kWarpN_ = 2>    // ← warp 网格开放为参数
struct GemmConfig {
  static constexpr int kMmaEURepeatM = kWarpM_;                 // (1) 不再写死 2
  static constexpr int kMmaEURepeatN = kWarpN_;
  static constexpr int kThreadNum    = size(MMA{});

  static constexpr int kG2SThrK = kTileK / 8;                   // (2) G2S 布局按参数推
  static constexpr int kG2SThrM = kThreadNum / kG2SThrK;
  static_assert(kG2SThrM * kG2SThrK == kThreadNum, "...");

  static constexpr int kS2GThrN = kMmaPN / 8;                   // (3) S2G 布局按参数推
  static_assert(kMmaPM * kS2GThrN == kThreadNum, "...");
  // ...
};
```

加上共享内存的类型擦除（否则一个扩展里没法同时有 fp16 和 bf16）：

```cpp
extern __shared__ __align__(16) char smem_raw[];
T *shm_data = reinterpret_cast<T *>(smem_raw);
```

可直接参考本仓 `bench/variants3.cu` 的完整实现（已在 L40S + CUTLASS 4.7.1 上验证）。

---

## P1-1 Tile 分发表

**这是提升最大的一项。** 单一固定 tile 是当前最主要的短板：实测最优 tile 在 12 个 shape 上
换了 5 次，而 cuBLAS 自己也在换（`128x128` / `128x64` / `256x128` / `cutlass_..._relu_256x128`）。

按 [定律 1](DESIGN_RULES.md) 的 waves 公式在 host 侧选，候选集用已测过的 5 个：

| 候选 tile | 适用区间 | 实测最优处 |
|---|---|---|
| 128×96×32 s3（2 CTA/SM） | 极小 M | M=256：41.3us vs 固定 tile 72.0us（**+74%**） |
| 128×128×32 s4 | 小 M | M=512：54.4us vs 73.1us（**+34%**） |
| 128×192×32 s3/s4 | 中 M（1024-2048） | M=1024：89.8us（1.42× cuBLAS） |
| 128×256×32 s3 | 大 N | 8192×12288×3072：3016.5us（**+9%**） |
| 256×128×32 s3 | 大 M | 4096×6144×6144：1465.1us（**+8%**） |

选择函数的实现见 [DESIGN_RULES.md 定律 1 的"落地"小节](DESIGN_RULES.md)。

**工程上**：用 `if constexpr` 展开成一个 `switch`，每个 tile 一份实例化。
12 个实例化的编译时间实测约 250-270 s（单 TU），可以拆成多个 `.cu` 并行编译。

---

## P1-2 bf16 走 8 warp

bf16 只有 f32 累加原子，按 [定律 2](DESIGN_RULES.md)，原 tile 128×192 每线程 192 个 f32
累加器必然溢出。**改 warp 网格 `(2,2)` → `(2,4)` 即可**，tile / smem / mma 总量都不变：

```cpp
using BF32 = cute::SM80_16x8x16_F32BF16BF16F32_TN;    // sm80/sm89 上唯一的 bf16 原子
cfg::GemmConfig<cute::bfloat16_t, 128, 192, 32, 3, BF32, /*kWarpM=*/2, /*kWarpN=*/4>
//                                                        ^^^^ 8 warp = 256 线程
```

| shape | cuBLAS bf16 | 原配置直接搬 | **8 warp 最优** |
|---|---|---|---|
| 1024×3072×3072 | 118.2us | 204.0us (0.58×) | **86.3us (1.37×)** |
| 4096×3072×3072 | 317.1us | 785.1us (0.40×) | 316.7us (1.00×) |
| 4096×6144×6144 | 1471.5us | 2959.8us (0.50×) | 1430.5us (1.03×) |
| 8192×12288×3072 | 3054.2us | 5925.5us (0.52×) | 2905.8us (1.05×) |

确定的收益是**消除溢出**（全 shape 0.40-0.58× → 0.94-1.05×）；1.37× 那个数是
wave 对齐叠加上来的，属于 P1-1 的功劳。

**使用边界**：warp 数是 tile 表的一个维度，只在会溢出时加（[附录 #11](APPENDIX_PITFALLS.md)），
详见 [BF16_TUNING.md](BF16_TUNING.md)。

---

## P2-1 FP8 blockwise

**状态：CuTe FP8 kernel 已落地**（`gemm_l40s/csrc/gemm_fp8_tn.cuh`，入口 `ops.matmul_fp8`），
per-tensor 与 per-row/per-column scale 都支持；128×128 blockwise scale 尚未做（见文末）。

### 实测（L40S，bf16 输出，`bench/data/fp8_sweep.log`）

| M×N×K | cuBLAS bf16 | `torch._scaled_mm` | **本 kernel（128×192 8w P2）** | vs `_scaled_mm` | vs cuBLAS bf16 |
|---|---|---|---|---|---|
| 1024×3072×3072 | 118.1us | 79.6us / 243 TF | **49.2us / 392 TF** | **1.62×** | **2.40×** |
| 4096×3072×3072 | 318.4us | 213.4us / 362 TF | **204.2us / 379 TF** | 1.04× | 1.56× |
| 4096×6144×6144 | 1438.2us | 891.6us / 347 TF | **848.3us / 365 TF** | 1.05× | 1.70× |
| 8192×12288×3072 | 3021.6us | 1880.3us / 329 TF | **1840.4us / 336 TF** | 1.02× | 1.64× |

精度与 `_scaled_mm` 同级（对量化参考 maxerr 7.88e-3 vs 7.92e-3）。

### 原理上的两件事（完整推导见 [KERNEL_ANATOMY §6](KERNEL_ANATOMY.md)、[DESIGN_RULES 定律 4](DESIGN_RULES.md)）

1. **从 fp16 kernel 到 e4m3 只改五处**：MMA 原子（layout 与 int8 相同，ldmatrix 分区照搬）、
   `kTileK` 32→64、swizzle `<3,3,3>`→`<3,4,3>`（字节级等价）、G2S 布局按参数推、累加 promotion。
2. **sm_89 fp8 tensor core 的累加不是全精度 fp32**（~2⁻¹³/步）。必须把部分和定期 FADD 进
   fp32 寄存器。每 64 K 提升一次只慢 3.5% 且不溢出；每 128 K（与 CUTLASS 逐位相同）会溢出慢 18%。

### 用法

```python
from gemm_l40s.ops import matmul_fp8
a8 = a.to(torch.float8_e4m3fn)                     # (M,K)
b8 = w.to(torch.float8_e4m3fn)                     # (N,K)
y = matmul_fp8(a8, b8)                             # bf16 (M,N), scale 1
y = matmul_fp8(a8, b8, scale_a=sa, scale_b=sb)     # sa: float 或 (M,)；sb: float 或 (N,)
```
契约：M%128、N%192、K%64；e4m3 contiguous；scale 为 float32。不满足时 `TORCH_CHECK` 明确失败。

### 128×128 blockwise scale（已落地）

`ops.matmul_fp8_blockwise(a8, b8, scale_a, scale_b)`——DeepSeek-V3 / vLLM W8A8 的量化方案：
activation 按 **1×128** 组（`scale_a: (M, K/128)`）、weight 按 **128×128** 块
（`scale_b: (N/128, K/128)`）。配套 `quant_fp8_activation` / `quant_fp8_weight` 两个量化助手。

关键洞察是**分配律让 promotion 间隔与 scale 块大小解耦**：
`(p1 + p2)·s = p1·s + p2·s`——一个 128-K scale 块内的每次 promotion 用同一个 scale 即可。
于是 blockwise 就是把 P2 promotion 的 FADD 换成 FMA，寄存器占用不变：

```cpp
const int kb = (itile * kTileK) / 128;               // 本 k-tile 所属的 scale 块
for i in accumulators:
  auto c = tCcD(i);                                  // identity tensor 给出的 (m, n) 全局坐标
  float s = sa[get<0>(c) * KB + kb] * sb[(get<1>(c) / 128) * KB + kb];
  tCrD(i) = fmaf(tCrAcc(i), s, tCrD(i));             // FADD -> FMA，寄存器占用不变
clear(tCrAcc);
```

kTileN=192 横跨 1.5 个 weight 块，`n → n/128` 在 CTA tile 内不是仿射映射——用
`make_identity_tensor` + `partition_C` 拿每个累加器元素的全局坐标（纯下标算术，零寄存器），
两次 scale load 落在每 warp 少数几条 L1 line 上。

开销来源是每次 promotion 每线程 96×(2 LDG + FMUL)。用 per-tensor 关掉 promotion 做对照
（369.5 → 368.3us，差值 ≈ 0）可以确认：**成本全在 blockwise 多出的那两次 `__ldg`**，
不在 promotion 的 FADD/clear。
`_scaled_mm` 不支持 blockwise 语义，本路径没有官方对位（生态对位是 vLLM 的 Triton
kernel，见 [POSITIONING.md](POSITIONING.md)）。

**已落地的优化：`kTileK=128`。** scale 块是 128-K，`kTileK=64` 让一个块内 promotion 跑两次
且两次同 scale（分配律 ⇒ 第二次冗余）。改成一个 k-tile 一个 scale 块后开销 +31% → +11%，
分发表全 M 区间 1.11-1.42×，相对误差 1.41e-3 → 1.42e-3。blockwise 因此有了独立于
per-tensor 的 tile 表（`FP8_BW_TILES`），由 `tests/test_fp8.py` 的分发断言钉住。

**已否决：scale 按 (m 行, n 块) 去重缓存进寄存器。** 想法对——瞄准的正是那些冗余 `__ldg`
——但 `sav[2][4] + sbv[2][6]` 多吃约 20 个寄存器，加在本已 255 regs + 72B spill 的 kernel 上
净亏（1024×3072×3072 冷态 1.22× → 1.14×），已回滚。实现时还踩到累加器 (m,n) 归属与
sub-mode 命名相反（见[附录](APPENDIX_PITFALLS.md)，探针 `bench/probe_layout.cu`）。

## P2-2 Split-K / Stream-K

`M=256` 时 grid 只有 32 个 CTA，L40S 有 142 个 SM → **0.23 wave，78% 的 SM 空转**。
这时候 tile 怎么调都到不了 42us 以下（cuBLAS 41.8us，本仓最优 41.3us）。

唯一的出路是**把 K 维拆开填满 SM**：

- **Split-K**：K=3072 拆 4 份 → CTA 数 32 → 128，配 `atomicAdd` 或两段 reduce。
  适合 K 大、M 小的解码场景（ASR / TTS 的 decode 阶段正在这个区间）。
- **Stream-K**（更好）：CUTLASS 3.x/4.x 内置 `StreamKScheduler`，
  把工作量按 SM 均分而不是按 tile 切，**一次解决所有 shape 的尾波问题**，
  不需要 P1-1 的分发表那么多手工候选。

如果要长期维护，直接上 Stream-K 比手写 Split-K 划算。

---

## P3-0 out= 参数（确定性 canary + serving 缓冲复用）

现在 `forward_fp8` / `forward_fp8_blockwise` 内部 `torch::empty` 分配输出，带来两个问题：

1. **写侧越界无法确定性验证**。`tests/test_fp8.py::test_partial_m_tile_writes_nothing_past_row_m`
   依赖缓存分配器把输出与探针排在同一块里，排不到就 skip（不会假通过，但也不是门）。
   本容器的 compute-sanitizer 不可用（见[附录](APPENDIX_PITFALLS.md)），所以目前 M predication
   的写侧正确性依据是：该 canary 在验证轮通过、以及 M=7/33 的逐位 one-hot 门（覆盖读侧）。
2. **serving 每次调用都分配**。decode 循环里输出形状固定，复用缓冲可省掉分配与潜在同步。

改法：给两个入口加可选 `out` 张量（校验 dtype/shape/contiguous 后直接写入）。
canary 测试随即变成确定性的——分配大缓冲、取视图作 out、尾部填哨兵、跑完检查尾部。

## P3-1 bias epilogue 向量化

当前 `gemm_bias_tn.cu` 的做法：

```cpp
auto tCgBias = thr_mma.partition_C(gBias);
for (int i = 0; i < size(tCrD); i++) tCrD(i) = tCrD(i) + tCgBias(i);
```

当前每线程 192 次标量读（命中 L1/L2），代价 1.4%（88.6 vs 87.4us @1024）。
改法：每 CTA 先把 `kTileN` 个 bias 合并进 SMEM 再读——`Biasshm` 就是为此预留的，
但启用前必须先把 `kShmSize` 补上 bias 区（当前指向分配界外，见[附录 #17](APPENDIX_PITFALLS.md)）：

```cpp
static constexpr int kShmSize =
    cute::max(shm_size_AB + kTileN, shm_size_C) * sizeof(T);
```

---

## 依赖关系与推荐顺序

```
P0-1 断言 ─┐
           ├─ 独立，先做，把静默错误挡在门口
P0-2 参数化 ┘
     │
     ├──► P1-2 bf16 8 warp        bf16 从 0.40-0.58× 到 0.94-1.05×
     │
     └──► P1-1 tile 分发表         小 shape +74%；把 warp 数并进同一张表
                                   （wave 对齐的 shape 上 bf16 再到 1.37×）

P2-1 FP8 blockwise                 与上面全部独立，可并行推进
                                   目标 365 TFLOPS，接口保持 bf16

P2-2 Stream-K                      M 小的场景多时做；它能替代 P1-1 的手工候选表
P0-1 第二步 predication            需要支持任意 shape 时做
```

**唯一的硬依赖是 P0-2**：不先把三处硬编码参数化，P1-1 和 P1-2 的任何改动都可能静默算错。

## P4 Grouped (MoE) blockwise GEMM — 进行中，**gather 路径尚未正确**

生态空白：DeepGEMM 的 masked grouped GEMM 是 Hopper 的；vLLM 把 CUTLASS blockwise 门在 sm90+，
L40S 一律回落 Triton。这是本仓唯一"别处没有"的方向。

### 已完成

- `gemm_fp8_blockwise_tn` 增加编译期 `kGather` 参数：同一个 kernel 两个实例化，
  **dense 路径代码生成不变**（121 tests 仍全过），不复制 150 行主循环。
- `launch_gemm_fp8_moe<Config>`：契约照 vLLM fused_moe 对齐，
  `a(T,K) / b(E,N,K) / sorted_token_ids(P) / expert_ids(P/kTileM) / out(P,N)`，
  上游的 `moe_align_block_size` 可原样复用。**tile 由调用方的对齐块决定**（BLOCK_M == kTileM），
  不是代价模型选的。
- padding 由 ZFILL 自然处理：A 行为零 ⇒ 输出行**精确为零**，不需要额外掩码。已实测成立。

### 未完成：grouped kernel 越界，破坏相邻显存

**先订正一个错误归因。** 之前把一连串 `cudaErrorInvalidValue` 记成"pod 的 fp8 环境问题"，
**这是错的——是本 kernel 自己在破坏 CUDA caching allocator。**

判据是调用顺序：

| 顺序 | 先跑的 | 后跑的 |
|---|---|---|
| grouped → dense | grouped **正确** | dense 错 |
| shipped → dense → grouped | 两者都正确 | grouped 输出 `std=nan`，出现 `-3.86e+30` |

**谁先跑谁对，后跑的坏掉** ⇒ grouped 在越界读写。所谓"环境坑"是它的下游症状。
（`torch.zeros`/`torch.cat` 对 float8 未实现是真的，与此无关。）

同时确认：**探针的 dense 参照本身是对的**（`shipped vs probe-dense` 0/32768 不同）——
这件事我一路当参照用却从没验过，是这轮才补上的。

### 已经排除的（每条都由实验而非推理排除）

| 假设 | 判据 | 结论 |
|---|---|---|
| copy 指令用法错 | 改写成显式 `cp.async` PTX | 排除，逐位相同 |
| 手写 gather 的地址算错 | `GATHER_DISABLE=1` 改调 dense 的 `copy_if` | **排除**，仍错 |
| A-scale 行 remap 错 | `GATHER_DISABLE=3` 再关掉 remap | 排除，仍错 |
| row_cache / expert 偏移错 | `GATHER_DISABLE=7` 三项全关 | **排除**，仍错 |
| 流水线 / stage 轮转 | K=128（ntile=1，无轮转） | **排除**，单 tile 已错 |
| 扩展没重建 | `rm -rf` 全量重编 | 排除 |

`GATHER_DISABLE=7` 时 kernel 体与 dense 等价却仍然出错，所以**问题在 kernel 体之外**：
`launch_gemm_fp8_moe` 的参数、网格，或 `<Config,true>` 这个实例化本身。

### 结论：性能上与 vLLM 打平，**不构成推动理由**

P0 的关键测量做完了（`bench/data/moe_vs_vllm.log`）。对手是从 wheel 里**逐字提取**的
vLLM Triton `fused_moe`（wheel 是 CUDA 13 装不进来，只能提取 kernel 源码），
用 vLLM 自己的 `get_default_config` 选配置，CUDA graph 下计时：

| shape | T | vLLM | 本仓 | 比值 |
|---|---|---|---|---|
| gate_up | 16 | 395.6us | 412.0us | 0.96× |
| gate_up | 256 | 622.1us | 622.1us | 1.00× |
| gate_up | 4096 | 1067.7us | 1039.5us | 1.03× |
| down | 16 | 199.7us | 217.0us | 0.92× |
| down | 1024 | 356.2us | 358.5us | 0.99× |
| down | 4096 | 568.3us | 611.9us | 0.93× |

**0.92-1.03×，基本打平、平均略输。** 而且对方还多做一件事：
它把 C 写成 `(M, topk, N)` 并按 `sorted_token_ids` **散写**，本仓写 `(P, N)` 连续序——
工作更多却不落下风，所以这个比值对我们是偏乐观的。

数值交叉验证过（最大差 1.19e-7 纯 bf16 末位、真实槽位全部写到、std 一致），
对比有效，不是对手提前退出。

> ⚠️ **之前报的 1.46-4.42× 是对着「`index_select` + 每专家一次 dense」——没人真跑的基线。**
> 真实对手 vLLM 的默认配置在 MoE 上是合理的（`BLOCK_SIZE_M` 随 T 从 16 变到 64、
> `GROUP_SIZE_M=32` 做 L2 复用），不是 dense blockwise 那种"不随 M 变的死默认"。
> 我把 dense 上的发现直接搬到了 MoE 上没有复核——和 M-fast 那次是同一类前提迁移错误。

### 还剩下的价值（都不是性能理由）

- **正确性与契约**：与 host-gather 参照逐位相同、padding 精确为零、契约与 `fused_moe` 对齐
- **是 CUDA 不是 Triton**，对不想依赖 Triton 编译期的部署是个选项
- **整链只散写一次**（vLLM 每次 GEMM 都散写）——这个差异只有把两次 GEMM 串起来才体现

### 下一步

1. **整链对比**（gate_up → SwiGLU+quant → down）而非单次 GEMM：
   这是唯一还可能出现差异的地方——本仓少一次散写，且量化那步有融合 kernel
2. 若整链仍打平 → 把 grouped 定位成「CUDA 备选实现」，不再投性能
3. **dense 路径的对比也要重做**：那里比的同样是未调优的 Triton 默认配置，
   而按已有实测，补配置能让它拿回 1.30-2.71×
4. `silu_mul_quant` 的对手也不该是 torch 组合——vLLM 有自己的融合 kernel，要与它比
