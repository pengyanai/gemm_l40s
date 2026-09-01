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
| [P2-1](#p2-1-fp8-blockwise) | **FP8 blockwise（bf16 输出）** | **fp8** | **365 TFLOPS = fp16 的 1.5-1.75×** | 独立 |
| [P1-1](#p1-1-tile-分发表) | Tile 分发表 | 全部 | 小 shape **+74%**，大 shape +8~14% | P0-2 |
| [P2-2](#p2-2-split-k--stream-k) | Split-K / Stream-K | 全部 | M=256 上 1.5×+ | 可替代 P1-1 |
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

实测不加这条会发生什么（`bench/data/shape_guard_probe.log`）：

```
M=1000  N=3072  K=3072  →  跑通，向输出张量尾部越界写 ~147 KB（UB）
M=1024  N=3000  K=3072  →  跑通、无报错，3,072,000 个元素中 73,620 个是错的
M=1024  N=3072  K=3050  →  CUDA error: misaligned address，并污染后续 context
```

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

**注意**：warp 数是 tile 表的一个维度，不是全局默认——不溢出的场景下加 warp 反而慢 6-9%。
详见 [BF16_TUNING.md](BF16_TUNING.md)。

---

## P2-1 FP8 blockwise

**L40S 上最大的一块肉，也是升级到 CUTLASS 4.7.1 唯一真正的理由。**

实测 `torch._scaled_mm`（e4m3）在这台 L40S 上的天花板：

| shape | fp16 | fp8 | 加速 |
|---|---|---|---|
| 1024×3072×3072 | 125.1us / 154.5 TF | 82.5us / **234.4 TF** | 1.52× |
| 4096×3072×3072 | 332.3us / 232.6 TF | 211.5us / **365.5 TF** | 1.57× |
| 4096×6144×6144 | 1433.7us / 215.7 TF | 871.8us / **354.7 TF** | 1.64× |
| 8192×12288×3072 | 3290.9us / 187.9 TF | 1876.8us / **329.5 TF** | 1.75× |

**365 TFLOPS 比这份 kernel 的最好成绩（242 TFLOPS）还高 51%。**

### 路线 A：直接用 CUTLASS 的成品（推荐先做这条验证收益）

4.7.1 里有现成的 SM89 配置，**FP8 输入 + f32 累加 + bf16 输出**，
就是 DeepSeek-V3 那套 128×128 blockwise scaling：

```cpp
// 见 test/unit/gemm/device/gemm_f8t_f8n_bf16t_tensor_op_f32_blockwise_sm89.cu
using ElementA = cutlass::float_e4m3_t;
using ElementB = cutlass::float_e4m3_t;
using ElementOutput = cutlass::bfloat16_t;          // 外部接口仍是 bf16
using ElementAccumulator = float;
int const kScaleBlock = 128;

using Gemm = cutlass::gemm::device::GemmBlockwise<
    ElementA, LayoutA, ElementB, LayoutB, ElementOutput, LayoutC,
    ElementAccumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm89,
    cutlass::gemm::GemmShape<64, 128, 128>,      // threadblock
    cutlass::gemm::GemmShape<64,  64, 128>,      // warp
    cutlass::gemm::GemmShape<16,   8,  32>,      // mma（注意 K=32，不是 16）
    float, LayoutScale, kScaleBlock,
    EpilogueOutputOp, ThreadblockSwizzle, /*stages=*/3, 16, 16, false,
    cutlass::arch::OpMultiplyAdd>;
```

**关键点：接口可以继续是 bf16。** 不需要改模型的 dtype，只在 GEMM 内部走 FP8。

### 路线 B：把 FP8 原子换进本仓的 CuTe config（要自定义 epilogue 时才做）

```cpp
using mma_op = cute::SM89_16x8x32_F32E4M3E4M3F32_TN;   // f32 累加
// 或 cute::SM89_16x8x32_F16E4M3E4M3F16_TN             // f16 累加，更快但精度更险
```

需要连带调整的：

| 项 | 变化 |
|---|---|
| `kTileK` | atom 的 K 从 16 变 32 → `kTileK` 至少 64 |
| `SmemLayoutAtom` | `Swizzle<3,3,3>` 的参数按 1 字节元素重推（原来是按 2 字节 half 算的） |
| `S2RCopyAtom` | `ldmatrix` 的 layout 要按 fp8 重算 |
| scale 的处理 | per-tensor / per-block scale 融进 epilogue —— 正好用得上 stride-0 广播那个技巧 |

**建议先做路线 A 拿到真实收益数字，再决定要不要投路线 B。**

---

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

## P3-1 bias epilogue 向量化

当前 `gemm_bias_tn.cu` 的做法：

```cpp
auto tCgBias = thr_mma.partition_C(gBias);
for (int i = 0; i < size(tCrD); i++) tCrD(i) = tCrD(i) + tCgBias(i);
```

每线程 192 次**非合并 GMEM 标量读**（虽然会命中 L1/L2）。实测代价 1.4%
（88.6us vs 87.4us @1024×3072×3072）——不大，但顺手可以修。

改法：每个 CTA 先把 `kTileN` 个 bias 合并搬进 SMEM，再从 SMEM 读。
**config 里的 `Biasshm` 显然就是为此预留的**：

```cpp
T *Biasshm = Bshm + cute::cosize(SmemLayoutB{});   // 已声明，但从未使用
```

⚠ 启用前必须先把 `kShmSize` 算对——当前是 `max(shm_size_AB, shm_size_C)`，
**不含 bias 区**，直接用 `Biasshm` 会写到分配范围外。要么删掉这个指针，要么补上：

```cpp
static constexpr int shm_size_bias = kTileN;
static constexpr int kShmSize =
    cute::max(shm_size_AB + shm_size_bias, shm_size_C) * sizeof(T);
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
