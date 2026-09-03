# bf16 on L40S：优化方案

训练主力是 bf16，而 bf16 在 sm_89 上有一个绕不开的前提：
**只有 `SM80_16x8x16_F32BF16BF16F32_TN` 一个 MMA 原子，必须 f32 累加**
（`cute/arch/mma_sm80.hpp` 全文只此一条 bf16 的 16×8×16）。

这不是坏消息——真正的杠杆不在累加位宽上（实测它只值 6%），而在
**f32 累加器带来的寄存器压力**，而这有纯配置层的解法。

---

## 方案一：加 warp 数（收益 0.40-0.58× → 0.94-1.37×）

### 原理

```
acc/thread = kTileM × kTileN / kThreadNum
f32 累加时每个累加器占 1 个寄存器（f16 是两个打包进一个）
硬上限 255 寄存器/线程 → f32 累加下 acc/thread > 128 必溢出
```

原 config 把 warp 网格写死成 `kMmaEURepeat = (2,2,1)` → `kThreadNum = 128`，
于是 **tile 面积单方面决定寄存器压力**。128×192 在 bf16 下就是 192 个 f32 累加器，必炸。

**加 warp 是纯赚的降压手段**：tile 不变、smem 不变、mma 总量不变，
只是把同样的累加器摊到更多线程上。

### 改法

```cpp
// config 增加两个模板参数
template <typename T_, int kTileM_, int kTileN_, int kTileK_, int kStage_,
          typename MmaOp_, int kWarpM_ = 2, int kWarpN_ = 2>
struct GemmConfig {
  static constexpr int kMmaEURepeatM = kWarpM_;      // 原来写死 2
  static constexpr int kMmaEURepeatN = kWarpN_;      // 原来写死 2
  // ... kThreadNum = size(MMA{}) 自动变成 256
};

// bf16 用 8 warp
using BF32 = cute::SM80_16x8x16_F32BF16BF16F32_TN;
cfg::GemmConfig<cute::bfloat16_t, 128, 192, 32, 3, BF32, /*kWarpM=*/2, /*kWarpN=*/4>
```

⚠ 必须同时把两处 copy 的线程布局改成按参数推导，否则 **静默算错**
（实测 `maxerr` 从 7.81e-3 变成 4.06，kernel 正常返回无报错）。
完整代码见 [DESIGN_RULES.md 定律 3](DESIGN_RULES.md)，可运行实现见 `bench/variants3.cu`。

### 效果：静态属性

| 配置 | kThreadNum | acc/thr | regs | lmem | ctas/SM |
|---|---|---|---|---|---|
| bf16 128×192 **4 warp**（原配置直接搬） | 128 | 192 | **255** | **256 B 溢出** | 1 |
| **bf16 128×192 8 warp** | 256 | **96** | **180** | 0 | 1 |
| bf16 128×256 8 warp | 256 | 128 | 228 | 0 | 1 |
| bf16 256×128 8 warp | 256 | 128 | 230 | 0 | 1 |
| bf16 128×128 4 warp | 128 | 128 | 228 | 0 | 2 |

### 效果：实测（CUTLASS 4.7.1 / sm_89）

单点 M=1024 N=3072 K=3072：

| 变体 | 延迟 | TFLOPS | vs cuBLAS bf16 |
|---|---|---|---|
| cuBLAS bf16 | 118.2us | 163.5 | 1.00× |
| **bf16 128×192 s3 8 warp** | **86.3us** | **224.1** | **1.37×** |
| bf16 128×192 s4 8 warp | 87.9us | 219.8 | 1.34× |
| bf16 128×256 s4 8 warp | 96.5us | 200.3 | 1.23× |
| bf16 256×128 s3 8 warp | 97.4us | 198.4 | 1.21× |
| bf16 128×128 s3 4 warp | 109.1us | 177.2 | 1.08× |
| bf16 128×192 s3 4 warp（原配置直接搬） | 204.0us | 94.8 | 0.58× |

跨 shape：

| shape | cuBLAS bf16 | 原配置直接搬 | **8-warp 最优** |
|---|---|---|---|
| 1024×3072×3072 | 118.2us | 204.0us (0.58×) | **86.3us (1.37×)** v4 |
| 4096×3072×3072 | 317.1us | 785.1us (0.40×) | **316.7us (1.00×)** v2 |
| 4096×6144×6144 | 1471.5us | 2959.8us (0.50×) | **1430.5us (1.03×)** v2 |
| 8192×12288×3072 | 3054.2us | 5925.5us (0.52×) | **2905.8us (1.05×)** v5 |

**确定的收益是消除溢出**：全 shape 从 0.40-0.58× 拉到 0.94-1.05×。
1.37× 那个数是 wave 对齐（M=1024 时 128×192 落到 0.90 wave）叠加上来的，
属于 [定律 1 / tile 分发表](DESIGN_RULES.md) 的功劳，不是 warp 数本身的。

### 使用边界：只在会溢出时加 warp

| 对照 | 4 warp | 8 warp | |
|---|---|---|---|
| fp16 128×192（不溢出）@1024 | 84.0us | 89.4us | 8 warp 慢 6% |
| fp16 128×192（不溢出）@8192×12288 | 3001.9us | 3273.5us | 8 warp 慢 9% |
| bf16 128×128（不溢出）@1024 | 109.1us | 117.7us | 8 warp 慢 8% |

不溢出时加 warp 只增加 `__syncthreads()` 参与者、降低每线程 ILP。
连"8 warp 换来 2 CTA/SM 更高占用率"（bf16 128×128，regs 228→128）也是负收益——
再次说明这个 kernel 不是延迟受限的。

**所以 warp 数应该是 tile 表的第 5 个维度**（`tile, stages, warps` 一起选），不是全局默认值。

### 顺带调过的其他维度

| 维度 | 结论 |
|---|---|
| `kStage` 3→4 | shape 相关：1024 上慢 2%，8192×12288 上 128×256 快 3%（2905.8 vs 3000.0）。**值得进 tile 表** |
| `kStage` 3→2 | 1024 上持平，大 shape 慢 3%。smem 省了但寄存器不变，CTA/SM 仍受寄存器限制 |
| `kTileK` 32→64 | 同样 shape 相关：1024 上慢 5%，4096×6144×6144 上快 8%（1426.7 vs 1550.2） |
| 64×256 窄 M tile | 全部 shape 0.81-0.92×，是候选里最差的 |

---

## 方案二：FP8（已实现，收益 vs cuBLAS bf16 1.56-2.40×）

bf16 的 MMA 速率是硬件定死的，方案一最多把它调到与 cuBLAS 同级。
**要真正超过，只能换 mma 的数据类型——但外部接口可以继续是 bf16。**

这条路已经走通：`gemm_fp8_tn.cuh` / `ops.matmul_fp8`，e4m3 进、bf16 出，1024×3072×3072 上
49.2us（cuBLAS bf16 118.1us，`torch._scaled_mm` 79.6us）。实现细节与踩到的累加精度问题见
[KERNEL_ANATOMY §6](KERNEL_ANATOMY.md) 与 [ROADMAP P2-1](ROADMAP.md#p2-1-fp8-blockwise)。
下面保留最初的天花板测量与 CUTLASS 成品方案作为对照。

### 天花板实测（`torch._scaled_mm`，e4m3）

| shape | fp16 | fp8 | 加速 |
|---|---|---|---|
| 1024×3072×3072 | 125.1us / 154.5 TF | 82.5us / **234.4 TF** | 1.52× |
| 4096×3072×3072 | 332.3us / 232.6 TF | 211.5us / **365.5 TF** | 1.57× |
| 4096×6144×6144 | 1433.7us / 215.7 TF | 871.8us / **354.7 TF** | 1.64× |
| 8192×12288×3072 | 3290.9us / 187.9 TF | 1876.8us / **329.5 TF** | 1.75× |

**365 TFLOPS，比这份 kernel 的最好成绩（242 TFLOPS）还高 51%，
比 cuBLAS bf16（200-245 TFLOPS）高 1.5-1.75×。**

### CUTLASS 4.7.1 已有现成的 SM89 配置

`test/unit/gemm/device/gemm_f8t_f8n_bf16t_tensor_op_f32_blockwise_sm89.cu`：

```cpp
using ElementA = cutlass::float_e4m3_t;        // FP8 输入
using ElementB = cutlass::float_e4m3_t;
using ElementOutput = cutlass::bfloat16_t;     // ← bf16 输出，外部接口不变
using ElementAccumulator = float;
int const kScaleBlock = 128;                   // 128×128 blockwise scale（DeepSeek-V3 那套）

using Gemm = cutlass::gemm::device::GemmBlockwise<
    ElementA, LayoutA, ElementB, LayoutB, ElementOutput, LayoutC,
    ElementAccumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm89,
    cutlass::gemm::GemmShape<64, 128, 128>,    // threadblock
    cutlass::gemm::GemmShape<64,  64, 128>,    // warp
    cutlass::gemm::GemmShape<16,   8,  32>,    // mma —— 注意 K=32 不是 16
    float, LayoutScale, kScaleBlock,
    EpilogueOutputOp, ThreadblockSwizzle, 3, 16, 16, false,
    cutlass::arch::OpMultiplyAdd>;
```

**这是升级到 CUTLASS 4.x 唯一真正的理由**——3.5.0 里连 `cute/arch/mma_sm89.hpp`
这个文件都不存在。

### 如果要在本仓的 CuTe config 里自己写（需要自定义 epilogue 时）

4.7.1 的 `cute/arch/mma_sm89.hpp` 提供 8 个原子：

```cpp
SM89_16x8x32_F32E4M3E4M3F32_TN    // e4m3 × e4m3，f32 累加
SM89_16x8x32_F16E4M3E4M3F16_TN    // e4m3 × e4m3，f16 累加（更快，精度更险）
SM89_16x8x32_F32E4M3E5M2F32_TN    // 混合格式
SM89_16x8x32_F32E5M2E5M2F32_TN
// ... 以及对应的 F16 累加版本
```

连带要改的：

| 项 | 变化 |
|---|---|
| `kTileK` | atom 的 K 从 16 变 32 → `kTileK` 至少 64 |
| `SmemLayoutAtom` | `Swizzle<3,3,3>` 按 1 字节元素重推（原来按 2 字节 half 算） |
| `S2RCopyAtom` | `ldmatrix` 的 layout 按 fp8 重算 |
| scale | per-tensor / per-block scale 融进 epilogue —— 正好用 stride-0 广播那个技巧 |

**建议先用成品验证收益数字，再决定要不要自己写。**

---

## 落地顺序

```
1. 参数化三处硬编码                        ← 硬前置，不做后面会静默出错
2. bf16 走 8 warp（改两个模板参数）          ← 0.40-0.58× 变 0.94-1.05×
3. 把 (tile, stages, warps) 并进一张分发表    ← wave 对齐的 shape 上再拿 1.37×
4. 用 CUTLASS GemmBlockwise 验证 FP8         ← 与 1-3 独立，目标 365 TFLOPS，接口保持 bf16
```

---

## 附：两条硬约束（调 config 会撞上）

1. **`SM75_U32x4_LDSM_N`（`ldmatrix.x4`）强制值级重复 `kValRepN ≥ 2`**
   降到 1 会得到 `copy_atom.hpp:206  "TiledCopy uses too few vals for selected CopyAtom"`。
   想降必须换成 `SM75_U32x2_LDSM_N`。

2. **Epilogue 的 C 暂存区复用 `sA` 的一级 smem**，要求
   `kTileM × kTileK ≥ kMmaPM × kMmaPN × kSmemLayoutCBatch`。
   `64×256` 配 8 warp 会踩到，解法是 `kSmemLayoutCBatch = 1`。

3. **smem 超限静默变成 `ctas_per_sm = 0`**，运行时才报 `cudaErrorLaunchOutOfResources`。
   L40S 每 SM 100 KB smem，`128×192×64 s3` 要 120 KB 直接超。
   launch 前用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 查一次。
