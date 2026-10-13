# 三条可以手算的设计定律

把 CuTe GEMM 的调优从"试错"变成"计算"。三条都能在写代码前用纸笔算出来，
本次 L40S 实测全部对得上。

---

## 定律 1 — Wave 量化：tile 尺寸的选择依据

```
CTA 总数   = ⌈M / kTileM⌉ × ⌈N / kTileN⌉
并发容量   = SM_COUNT × ctas_per_sm
waves      = CTA 总数 / 并发容量
```

`ctas_per_sm` 由 smem 和寄存器共同决定，用
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 直接查，别猜。

### 判据

分两部分：**轮数**（机器要跑几遍才把所有 CTA 做完）× **单个 CTA 的代价**。

```
CTA 总数 = ⌈M / kTileM⌉ × ⌈N / kTileN⌉
轮数     = ⌈CTA 总数 / SM_COUNT⌉
单 CTA   ≈ kTileM·kTileN            (MMA 代价项)
          + (kTileM + kTileN)·B     (操作数流量项，B = 50)
cost     = 轮数 × 单 CTA            ← 取最小的那个 tile
```

K 对所有候选是同一个值，会被约掉，所以不出现。
轮数里的 `⌈⌉` 就是 wave 量化：多出来的零头要占满一整轮。

### ⚠️ 占用率不是吞吐的倍数

轮数的分母是 **SM 数，不是 SM × ctas_per_sm**。同一个 SM 上并存的两个 CTA
**共用同一批 tensor core**——占用率买到的是延迟遮蔽，不是两倍吞吐。

按 `SM × occ` 去除会得到一个荒谬的推论：**占用率高的 tile 反而被扣分**。
实测后果（`bench/data/grid_sweep.csv`，M=16、N=4096、blockwise）：

| tile | CTA | occ | `CTA/(SM·occ)` | 实测 |
|---|---|---|---|---|
| 128×128 | 32 | 1 | 0.23 | 62.5us |
| 64×128 | 32 | 1 | 0.23 | — |
| 64×64 | 64 | 2 | **0.23** | — |
| 32×64 | 64 | 2 | **0.23** | **15.5us** |

窄 tile 的 CTA 数翻倍，被 occ 翻倍**精确抵消**，四个候选打成平手，
"最宽优先"于是留下了最差的那个——**慢 4.03×**。

### blockwise 的第三个因子

blockwise 每个 k-tile 做一次 promotion、每个累加元素两次 scale `__ldg`，
它占 CTA 的比例 ∝ `1/kTileK`（见[定律 4](#定律-4--sm_89-fp8-tensor-core-的累加不是全精度-fp32)）：

```
cost ×= (kTileK + 28) / kTileK        // 仅 blockwise；per-tensor 的 promotion 实测免费
```

28 不是拟合出来的，是实测开销反推的：`(1+g/64)/(1+g/128) = 1.31/1.11` ⇒ g ≈ 28。

### 记录网格上的回放验证

`bench/data/grid_sweep.csv` 记录每个形状的 forced-tile 时间；
`tests/test_fp8.py::test_dispatch_regret_against_recorded_grid` 用它约束当前分发结果。
K=4096 与 K=8192 都已反复查看并用于调参，属于回归数据，不能再把后者作为独立留出集。

当前保留 `kBytePrice=50`、`kPromoBias=28`，固定项为0。`6000` 候选在 K=4096
退化、K=8192改善，未采纳；其它常数组合的 refit 结果不能归给当前代码。
网格回放只验证选择器对记录数据的表现，新增形状的性能仍需同轮真机 A/B。

### L40S 上的验证（142 SM）

| shape | tile | CTA | ctas/SM | waves | 效率上界 | 实测 vs cuBLAS |
|---|---|---|---|---|---|---|
| 1024×3072×3072 | 128×192 | 128 | 1 | **0.90** | 90% | **1.42×** |
| 1024×3072×3072 | 128×128 | 192 | 2 | 0.68 | 68% | 1.11× |  ← 此列**不可**用来除 waves，见上
| 4096×3072×3072 | 128×192 | 512 | 1 | 3.61 | 90% | 0.92× |
| 256×3072×3072 | 128×192 | 32 | 1 | **0.23** | 23% | **0.59×** |
| 256×3072×3072 | 128×96 | 64 | 2 | 0.23 | — | 1.03× |

`M=256` 那两行说明 waves 不是唯一因素——0.23 wave 时 **78% 的 SM 是空转的**，
此时 tile 再怎么调都救不回来，要换成 **Split-K / Stream-K** 把 K 维拆开填满 SM（见 ROADMAP）。

### 落地：tile 分发表

出货实现是 `gemm_l40s/csrc/gemm_fp8_tn.cu` 的 `tile_cost()` + 每张表一个的 argmin
（tile 表本身在 `fp8_tiles.hpp`，per-tensor 与 blockwise 各一张）：

```cpp
double tile_cost(int m, int n, int tm, int tn, int tk, int sm, bool blockwise) {
  const double ctas   = double((m + tm - 1) / tm) * double((n + tn - 1) / tn);
  const double rounds = std::ceil(ctas / double(sm));          // 分母是 SM，不是 SM×occ
  const double per_cta = double(tm) * tn + double(tm + tn) * kBytePrice;
  const double promo   = blockwise ? (tk + kPromoBias) / double(tk) : 1.0;
  return rounds * per_cta * promo;                             // 取最小
}
```

平票时保留表里靠前的（表按最宽优先排），即"同代价选冗余最少的"。
它不做任何 CUDA 查询——`ctas_per_sm` 的占用率查询随旧判据一起删掉了，分发只剩纯算术。

---

## 定律 2 — 累加器寄存器：tile 的硬上限

```
acc/thread      = kTileM × kTileN / kThreadNum
累加器寄存器数   = acc/thread × (f32 累加 ? 1 : 0.5)     # f16 两个打包进一个 32-bit 寄存器
```

**硬上限 255 寄存器/线程。** 再加上流水的地址/描述符寄存器（这份 kernel 约 30-90 个），
实际判据是：

```
f32 累加：acc/thread > 128  →  几乎必然溢出到 local memory
f16 累加：acc/thread > 256  →  几乎必然溢出
```

### L40S 实测对照（`cudaFuncGetAttributes`）

| 配置 | kThreadNum | acc/thread | regs | lmem | 结果 |
|---|---|---|---|---|---|
| fp16 128×192 4 warp | 128 | 192 | 216 | 0 | 正常（f16 只占 96 寄存器） |
| **bf16 128×192 4 warp** | 128 | 192 | **255** | **256 B** | **溢出 → 0.40-0.58× cuBLAS** |
| **bf16 128×192 8 warp** | **256** | **96** | **180** | 0 | 正常 → 0.94-1.37× cuBLAS |
| bf16 128×128 4 warp | 128 | 128 | 228 | 0 | 临界但不溢出 |
| bf16 256×128 4 warp | 128 | 256 | 255 | 880 B | 溢出 |
| bf16 256×128 8 warp | 256 | 128 | 230 | 0 | 正常 |

### 关键推论

**`kThreadNum` 是设计变量，不是常数。** 原 config 把 warp 网格写死成 `(2,2,1)` = 128 线程，
于是 tile 面积单方面决定了寄存器压力。放开它之后：

```
加 warp 数 = 把同样的累加器摊到更多线程上
           = tile 不变、smem 不变、mma 总量不变，纯降寄存器压力
```

**但只在会溢出时才用。** 实测：不溢出的场景下加 warp 反而慢 6-9%
（更多 `__syncthreads()` 参与者 + 每线程指令级并行下降）。
所以 warp 数应该是 tile 表的第 5 个维度，不是全局默认值。

### 顺带解释了 fp16 的一个现象

`128×192` 配 f32 累加时 `acc/thread=192` 会溢出，实测慢 2.2×。
这一度看起来像"fp16 累加比 f32 累加快 2×"，其实是溢出惩罚——
换成两边都不溢出的 128×128 对照，累加位宽只值 **1.06×**（中位，12 个 shape）。

---

## 定律 3 — 线程布局必须由参数推导

config 里两处 copy 的线程布局都写成了同一个字面量：

```cpp
// L268-272  G2SCopyA
make_layout(make_shape(Int<32>{}, Int<4>{}), make_stride(Int<4>{}, Int<1>{}))
// L299-303  S2GCopyC
make_layout(make_shape(Int<32>{}, Int<4>{}), make_stride(Int<4>{}, Int<1>{}))
```

**它们的含义完全不同**，只在 `kThreadNum=128 / kTileK=32 / kMmaPM=kMmaPN=32` 这组特定取值下相等：

| | 语义 | 通用形式 |
|---|---|---|
| `G2SCopyA` | 覆盖 (kTileM, kTileK) 的 gmem→smem 搬运，每线程 8 个元素（16 B） | `(kThreadNum / (kTileK/8), kTileK/8)` |
| `S2GCopyC` | 覆盖 epilogue 的 C tile `(kMmaPM, kMmaPN)`，每线程 8 个元素 | `(kMmaPM, kMmaPN/8)` |

### 正确写法（含守卫）

```cpp
// --- gmem -> smem：线程沿 K 方向按 16B 分，其余分给 M/N ---
static constexpr int kG2SThrK = kTileK / 8;                    // 每线程 8 个元素 = 16 B
static constexpr int kG2SThrM = kThreadNum / kG2SThrK;
static_assert(kG2SThrM * kG2SThrK == kThreadNum,
              "G2S thread layout must cover exactly kThreadNum threads");

using G2SCopyA = decltype(make_tiled_copy(
    g2s_copy_atom{},
    make_layout(make_shape(Int<kG2SThrM>{}, Int<kG2SThrK>{}),
                make_stride(Int<kG2SThrK>{}, Int<1>{})),
    make_layout(make_shape(Int<1>{}, Int<8>{}))));

// --- epilogue smem -> gmem：必须精确铺满 (kMmaPM, kMmaPN) ---
static constexpr int kS2GThrN = kMmaPN / 8;
static_assert(kMmaPM * kS2GThrN == kThreadNum,
              "epilogue thread layout must cover kMmaPM x kMmaPN exactly");

using S2GCopyC = decltype(make_tiled_copy(
    S2GCopyAtomC{},
    make_layout(make_shape(Int<kMmaPM>{}, Int<kS2GThrN>{}),
                make_stride(Int<kS2GThrN>{}, Int<1>{})),
    make_layout(make_shape(Int<1>{}, Int<8>{}))));
```

### 为什么这条要单独立一条

改 warp 数而没同步改 epilogue 那处时，**结果是静默错误的**：本次评估实测
`maxerr` 从 `7.81e-03` 变成 `4.06`，kernel 正常返回，无任何报错。
两个 `static_assert` 把它变成编译期失败。

### 同族的第三处：共享内存声明

```cpp
// 原写法：模板类型的 extern __shared__，同一 TU 内无法用两种 T 实例化
//   nvcc: "declaration is incompatible with previous shm_data"
// extern __shared__ T shm_data[];

extern __shared__ __align__(16) char smem_raw[];
T *shm_data = reinterpret_cast<T *>(smem_raw);
```
不改这处就无法在一个扩展里同时提供 fp16 和 bf16。

---

## 附：两条被原子强制的硬约束

调 config 时会撞上，先记下来省得试：

1. **`SM75_U32x4_LDSM_N`（`ldmatrix.x4`）强制值级重复 `≥ 2`**
   即 `kMmaPN = kValRepN × kMmaEURepeatN × 8` 里的 `kValRepN` 不能降到 1，否则
   `copy_atom.hpp:206  static_assert "TiledCopy uses too few vals for selected CopyAtom"`。
   想降必须同时换成 `SM75_U32x2_LDSM_N`。

2. **Epilogue 的 C 暂存区复用 `sA` 的一级空间**，要求
   ```
   kTileM × kTileK  ≥  kMmaPM × kMmaPN × kSmemLayoutCBatch
   ```
   `64×256` 配 8 warp 会踩到（`64×32=2048 < 32×64×2=4096`），
   解法是把 `kSmemLayoutCBatch` 降到 1，或给 C 单独开 smem。

3. **smem 超限会静默变成 `ctas_per_sm = 0`**，运行时才报
   `cudaErrorLaunchOutOfResources`。launch 前用
   `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 查一次，为 0 就换配置。
   L40S 每 SM 100 KB smem，`128×192×64 s3` 要 120 KB 直接超。

---

## 定律 4 — sm_89 fp8 tensor core 的累加不是全精度 fp32

```
观察：每次 mma 对 running sum 的加法带 ~2^-13 的相对误差（远大于 fp32 的 2^-24）
后果：K=3072 累积 96 次后，输出对量化参考的 maxerr 是正确实现的 2 倍（一整个 bf16 ulp）
```

实测（`bench/data/fp8_sweep.log`，1024×3072×3072，最差元素）：
ref = 2.250206，CUTLASS (`torch._scaled_mm`) = 2.2500，raw tensor-core 累加 = **2.2344**。

### 解法：定期提升到 fp32 寄存器

```cpp
auto tCrD   = partition_fragment_C(gD);   // 真正的 fp32 累加器
auto tCrAcc = partition_fragment_C(gD);   // tensor core 的 scratch
clear(tCrD); clear(tCrAcc);
for each k-step:
  gemm(tiled_mma, tCrAcc, A, B, tCrAcc);            // tensor core 只累加 kPromoteSteps 步
  if (++kstep == kPromoteSteps) {
    for i: tCrD(i) += tCrAcc(i);  clear(tCrAcc);   // 普通 FADD，全精度
    kstep = 0;
  }
promote residue after the loop
```

这正是 CUTLASS `mma_multistage_blockwise.h` 里 `tmp_accum_` 的做法，也是 DeepSeek-V3 论文
"promotion to CUDA cores every 128 elements" 的做法。

### 它和定律 2 的耦合

| 配置（128×192 8 warp） | 累加器寄存器 | regs | lmem | 延迟 |
|---|---|---|---|---|
| 不提升 | 96 | 186 | 0 | 47.5us |
| **每 2 步（64 K）** | **192** | **250** | **0** | **49.2us** |
| 每 4 步（128 K，= CUTLASS） | 192 | 255 | 40 B | 58.1us |
| per-atom（4 寄存器 scratch） | 100 | 198 | 0 | 54.5us（ALU 开销） |

**定律 2 在 FP8 下要按两份累加器算**：`2 × kTileM × kTileN / kThreadNum ≤ ~192`。
128×192 8 warp 刚好卡在线内；128×256 / 256×128 8 warp（2×128=256）必溢出，实测慢 15-30%。

### promotion 间隔必须落在 k-tile 边界上（blockwise 由 static_assert 强制）

上表里"每 4 步（128 K）"那行 spill 40 B、比每 2 步慢 18%，容易被读成"P4 不可用"。
真正的原因是它在 `kTileK=64` 下做——一次 promotion 跨越两个 k-tile，scratch 的生命期
被拉长，编译器分配不下来。把 `kTileK` 一起提到 128，一个 k-tile 重新等于一次 promotion：

| 配置 | regs | lmem | blockwise 4096³ |
|---|---|---|---|
| kTileK=64, P2（每 k-tile promotion 一次） | 242 | 0 | 481.4us |
| kTileK=64, P4（跨两个 k-tile） | 255 | 40 B | 更慢，不用 |
| **kTileK=128, P4（仍是每 k-tile 一次）** | **254** | **0** | **409.6us** |

对 blockwise 这一步还额外划算：scale 块本来就是 128-K，`kTileK=64` 等于在一个 scale 块内
用同一个 scale 做两次 promotion，第二次纯属冗余（分配律）。故 blockwise 的表整体走
`kTileK=128`（`kPromoteSteps = kTileK/32 = 4`，正是 `static_assert` 要求的关系），
全 M 区间 1.11-1.42×。

唯一的例外是 128×192：kTileK=128 下它塞不下 3 stage（120 KB > 99 KB 上限）且 spill，
而它在 N=3072 的 0.90-wave 拟合足以压过 promotion 的节省——该条目留在 kTileK=64。

> 推论：`kTileK` 同时是**流水线参数**和**promotion 节拍参数**。改它之前先问它会不会把
> scratch 的生命期拉过 k-tile 边界，以及（blockwise）会不会让一个 scale 块被切成多次。

### 一条硬约束（实测踩到）

G2S 的行 tiler 是 `kThreadNum / (kTileK/16)`，tile 的行数必须是它的整数倍：
16 warp（512 线程）时 tiler = 128 行，`kTileN = 192` 除不尽 → cute **静默越界**，运行时
`illegal memory access`。已在 config 里加 `static_assert`。（16 warp 本身也不可行：
`__launch_bounds__(512)` 把寄存器压到 128/线程，任何 promotion 配置都溢出。）

## Epilogue 与 tile 菜单约束

`fp8_tiles.hpp` 是 dispatcher 与 forced-tile bench 共用的菜单。per-tensor 使用六档 kTileK=64；
blockwise 除 128×192 外使用 kTileK=128，后者保留 k64 的容量/性能折中。B2 菜单仅保留
128×128 和 64×128，每 CTA 包含完整的 128 列 scale group；grouped 的 tile height 必须等于
调用方 `block_m`，避免跨专家边界取错 `expert_ids`。

SwiGLU 当前为 32×128、stage=2，shared-memory 容量按 A+2B 与 C staging 的较大值计算。
它计算 FP32 `silu(gate)*up` 后经 BF16 staging 量化；64×128 曾 launch failure，尚无资源报告
确认寄存器因果。B2 的 amax 当前来自 FP32 accumulator，值来自 BF16 staging，桶边界附近
可能与独立 BF16 量化不同。数值等价验证应固定相同 GEMM tile 与累加顺序。

默认Python标量scale按device缓存，避免重复分配。`GEMM_ARCH`为空时仍使用8.9，
避免环境中present-but-empty变量使扩展编译全部架构。独立量化的scale采用真除法，
Torch fallback使用tensor divisor；reciprocal multiply可在FP8桶边界改变量化值。


## 2026-10-13 契约与实现检查

- Grouped B2 的 `block_m` 从 Python 经 pybind 传给 dispatcher，候选 `TM` 必须匹配对齐高度。
- 所有 FP8 launcher 先验 rank、CUDA、同设备、正尺寸，再读取尺寸与指针；输出不得与输入、scale 或 routing 重叠。Grouped 索引范围由调用方保证：负 token 是 padding，非负 token < T，0 <= expert < E。
- Kernel dynamic-smem attribute 与硬件参数按 CUDA device 缓存，使用当前 stream，并检查 attribute/launch 错误。Legacy fp16 同样使用输入设备与当前 stream。
- 当 K tile 数少于 pipeline prologue 深度，额外 stage 复制最后一个有效 tile，保留 cp.async fence 组数量；计算仍只执行真实 K tile 数。无需越界预取。
- B2 的每行 scale 由一个线程写一次。量化值仍经 BF16 staging，amax 暂取 FP32 accumulator；这两条精度路径不可混称。
- Canonical SW128 使用纯 layout 类型，经 `as_position_independent_swizzle_layout` 去掉 pointer flag 后与现有 k128 layout 静态等价；k64 布局保持原样。没有使用 SM90 MMA。

逐项数值与性能验收以 `bench/cutlass_api_ab.py`、全量 pytest 及 sanitizer 日志为准；实现完成不代表测量已通过。

- 多份 CUDA extension 同进程 A/B 时，dynamic-smem 配置 cache 必须库内链接。`ensure_smem_cap` 使用 `static inline`，避免 GNU unique TLS 状态跨 `.so` 合并。
- 传输 tar 保留源 mtime 时，头文件可能比远端旧对象早，Ninja 增量检查不会重建。验收前显式 touch 修改的头文件/translation unit，并记录 binary SHA256；源码哈希与“build成功”不能代替实际编入验证。

- Mainloop 退出后执行 `cp_async_wait<0>()` 和 CTA barrier，再复用 A/B shared memory 作 epilogue scratch。short-K 的额外 stage 已限定安全地址，但最后一轮 ldmatrix 读与其他 warp 的 R2S 写仍需显式排序。racecheck 在 per-tensor/grouped/legacy 路径检测到该缺口。
