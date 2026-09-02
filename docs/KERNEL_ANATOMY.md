# 技术原理：这份 CuTe kernel 逐层拆解

面向"我要读懂 / 我要拿它改"的读者。行号对应 `gemm_l40s/csrc/gemm_tn.cu`。

## 0. 它算的是什么

```
D[M,N] = A[M,K] @ B[N,K]^T          # 注意 B 是 (N,K) row-major，即 "TN" 布局
```
TN 布局的意义：A 和 B 的 **K 维都是最内层连续维**。这让两者可以用完全相同的
`SmemLayoutAtom` / `G2SCopy` / `S2RCopy`，config 里 `using G2SCopyB = G2SCopyA;` 就是这个原因。
nn.Linear 的权重正是 `(out_features, in_features)` = `(N, K)`，所以这个布局是为推理场景选的。

## 1. 数据通路：三级搬运，两级流水

```
GMEM ──cp.async(128b)──▶ SMEM ──ldmatrix(x4)──▶ RMEM ──mma.16816──▶ ACC
     └─ kStage=3 级软件流水 ─┘  └─ 2 级寄存器双缓冲 ─┘
```

| 级 | 指令 | 代码位置 | Copy Atom |
|---|---|---|---|
| GMEM→SMEM | `cp.async.cg.shared.global` 16B/线程 | L107-116, L152-156 | `SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>` |
| SMEM→RMEM | `ldmatrix.sync.aligned.x4.m8n8` | L124-125, L145-148 | `SM75_U32x4_LDSM_N` |
| 计算 | `mma.sync.aligned.m16n8k16.f16.f16` | L165-167 | `SM80_16x8x16_F16F16F16F16_TN` |
| ACC→GMEM | 经 SMEM 中转，`STG.128` | L172-209 | `UniversalCopy<uint128_t>` |

### 1.1 主循环的双层流水（L129-168）——这是全文最值得学的部分

```cpp
for (itile in 0..ntile) {              // K 方向 tile 循环
  for (ik = 0; ik < nk; ++ik) {        // tile 内 K 子块（nk = kTileK/16 = 2）
    if (ik == nk - 1) {                // 【流水点 A】最后一个子块前，等一级 cp.async 落地
      cp_async_wait<kStage - 2>();     //   只等到"还剩 kStage-2 个在飞"，不是全等
      __syncthreads();
      ismem_read = (ismem_read + 1) % kStage;
    }
    // 【预取 ik+1 的寄存器】：本轮 mma 还没发，下一轮的操作数已经在路上
    copy(s2r, tAsA(_,_,ik_next,ismem_read), tCrA_view(_,_,ik_next));
    copy(s2r, tBsB(_,_,ik_next,ismem_read), tCrB_view(_,_,ik_next));

    if (ik == 0) {                     // 【流水点 B】第一个子块时补发下一个 tile 的 gmem→smem
      if (itile_to_read < ntile) { copy(g2s, ...); ismem_write = (ismem_write+1) % kStage; }
      cp_async_fence();                // 无条件 fence，保证 wait 的计数语义一致
    }
    gemm(tiled_mma, tCrD, tCrA(_,_,ik), tCrB(_,_,ik), tCrD);   // 才发本轮 mma
  }
}
```

三个关键设计：
1. **`cp_async_wait<kStage-2>()` 而不是 `<0>`**：只要求"最老的那一级到齐"，其余 `kStage-2` 级继续在飞。
   这是多级流水能藏住延迟的根本；写成 `wait<0>` 就退化成同步双缓冲。
2. **`cp_async_fence()` 放在 `if (itile_to_read < ntile)` 外面**：尾部 tile 不再发新拷贝时，
   仍然发一个空 fence，让 `wait<kStage-2>` 的计数不错位。这是初学者最容易写错的地方。
3. **`#pragma unroll 1` 在外层 (L130)、`#pragma unroll` 在内层 (L134)**：外层禁止展开控制代码膨胀，
   内层全展开让 `tCrA(_,_,ik)` 的寄存器索引变成编译期常量。顺序反了性能就没了。

### 1.2 Swizzle 消 bank conflict（L234-243）

```cpp
using SmemLayoutAtom = decltype(composition(
    Swizzle<3, 3, 3>{},                                     // <B=3, M=3, S=3>
    make_layout(make_shape(_8{}, Int<kTileK>{}),            // 8 行 × 32 列 half
                make_stride(Int<kTileK>{}, _1{}))));
```
`Swizzle<B,M,S>` 的语义：把地址的第 `M` 位起的 `B` 位，与第 `M+S` 位起的 `B` 位做 XOR。
这里 `M=3` → 以 $2^3=8$ 个 half（16 B）为最小重排单位（正好是 `ldmatrix` 一个线程取的宽度），
`B=3` → 8 路重排，`S=3` → 跨 8 行做 XOR。效果是 `ldmatrix` 的 32 个线程访问 32 个不同 bank，
**无 bank conflict，且不需要 padding**（padding 会破坏 `cp.async` 的 16B 对齐）。

### 1.2b 两处 `make_layout(make_shape(Int<32>{}, Int<4>{}))` 是巧合，不是通用写法 ⚠

`G2SCopyA`（L268-272）和 `S2GCopyC`（L299-303）的线程布局都写成 `(32,4) stride (4,1)`。
它们看起来一样，实际含义完全不同：
- G2S 的 `(32,4)`：4 = `kTileK/8`（每线程搬 16 B），32 = `kThreadNum/4`；
- S2G 的 `(32,4)`：32 = `kMmaPM`，4 = `kMmaPN/8`。

在 `kThreadNum=128 / kTileK=32 / kMmaPM=kMmaPN=32` 这一组特定取值下两者恰好相等。
**任何改动 warp 数、`kTileK` 或值级重复的人，如果没同步改这两处，会得到静默错误的结果**
（本次评估实测：`maxerr` 从 7.81e-3 变成 4.06，无任何报错）。正确的通用形式见
[DESIGN_RULES.md 定律 3](DESIGN_RULES.md)。

### 1.3 Epilogue 走 SMEM 中转（L170-209）

累加器在寄存器里是 mma 的原生分布（每线程持有分散的 2×2 片段），直接写回 GMEM 会退化成
**8 个 `STG.32` 非合并写**。这里先 `R2S` 落到 SMEM（`UniversalCopy<int>`，一次 4B），
再 `S2G` 用 `UniversalCopy<uint128_t>` 一次 16B 合并写出。
`kSmemLayoutCBatch=2` 表示分 2 批做，SMEM 复用 `sA` 的空间（L172 `sA(_,_,ismem_read).data()`），
所以 `kShmSize = max(AB, C)` 而不是相加。

## 2. TiledMMA 是怎么拼出来的（L248-262）

```cpp
mma_atom          = SM80_16x8x16_F16F16F16F16_TN     // 一条 mma 指令：16×8×16
kMmaEURepeat      = (2, 2, 1)                        // 4 个 warp 排成 2×2 → 128 线程
kMmaP             = (1*2*16, 2*2*8, 1*1*16) = (32, 32, 16)   // 一次 TiledMMA 覆盖 32×32×16
```
注意 `kMmaPN = 2 * kMmaEURepeatN * 8 = 32` 里那个额外的 **`2`**：让每个 warp 在 N 方向做 2 次 atom，
即 **值级(value-level)重复**，把每线程的累加器从 4 个变成 8 个，提高 mma 指令的算访比。
`kTileM/kMmaPM = 128/32 = 4`、`kTileN/kMmaPN = 192/32 = 6` → 每线程
`128×192/128 = 192` 个累加器（fp16 两个打包进一个 32-bit 寄存器 → 96 个寄存器）。

**这里埋着 bf16 的雷**：换成 f32 累加后，同样 192 个累加器要占 **192 个寄存器**，
加上流水的地址/描述符寄存器直接顶到 255 上限并溢出到 local memory，性能腰斩。
根因是 `kThreadNum` 被 `kMmaEURepeat=(2,2,1)` 写死成 128——
`acc/thread = kTileM × kTileN / kThreadNum`，改成 8 warp 即可把它降到 96。
见 [BF16_TUNING.md](BF16_TUNING.md)。

## 3. Bias 变体（gemm_bias_tn.cu）

```cpp
Tensor Bias = make_tensor(gmem_ptr(bias), make_shape(m,n), make_stride(0, _1{}));  // stride-0 广播
...
auto tCgBias = thr_mma.partition_C(gBias);
for (i = 0; i < size(tCrD); i++) tCrD(i) = tCrD(i) + tCgBias(i);                   // L175-179
```
用 **stride-0 张量做广播**是 CuTe 里很漂亮的写法，`partition_C` 直接给出与累加器同分布的 bias 视图，
不需要手算索引。代价是这 96 次读全是**非合并的 GMEM 标量读**（虽然会命中 L2/L1）。
实测 bias 版本比无 bias 版本慢 1.4%（88.6us vs 87.4us @1024×3072×3072），代价可接受但不是最优；
更优做法是每个 CTA 先把 `kTileN` 个 bias 合并加载进 SMEM（`Biasshm` 显然是为此预留的，但**从未实现**）。

## 4. 与 CUTLASS "正规"写法的关系 —— 什么时候用哪个

这份代码停在 **CuTe 原语层**，没有用 CUTLASS 3.x/4.x 的 `CollectiveMma` /
`CollectiveEpilogue` / `GemmUniversalAdapter`。这是一个有意义的取舍：

| | 裸 CuTe（本仓） | CollectiveBuilder / GemmUniversal |
|---|---|---|
| 代码量 | 210 行 kernel + 110 行 config | ~30 行声明 |
| 每条指令是否可见 | 全部可见，可逐行改 | 藏在模板里 |
| 边界处理 | 要自己写（见 [ROADMAP P0-1](ROADMAP.md)） | 自带 predication |
| tile 选择 | 手工（见 [DESIGN_RULES 定律 1](DESIGN_RULES.md)） | Builder 按 arch 选 + profiler 调优 |
| 自定义 epilogue | 直接改 L170-209 | 要写 EVT（Epilogue Visitor Tree） |
| Split-K / Stream-K | 无 | 内置 `StreamKScheduler` |
| 编译时间 | 单个实例 ~20 s | 更慢 |

**选择建议**：

- **要做 cuBLAS 给不了的融合**（`GEMM + bias + SwiGLU`、`GEMM + per-channel dequant`、
  `GEMM + 写出 fp8 激活`）→ **用裸 CuTe**。epilogue 就在眼前，改起来直接；
  EVT 的表达力强但学习曲线陡。这是本仓最合适的用途。
- **要一个通用、覆盖任意 shape 的 GEMM** → **用 CollectiveBuilder**。
  predication、tile 分发、Stream-K 都是白送的，自己重写这些不划算。
- **要学 CuTe / 要精确控制每条 PTX** → 本仓这种写法是最好的教材，
  因为 `PipelineAsync` 之类的抽象会把上面第 1 节那些坑全部藏起来，反而学不到。

## 5. 一句话总结每层的可复用价值

| 层 | 可复用性 |
|---|---|
| 主循环双层流水（1.1） | ★★★★★ 直接抄，换任何 tile/dtype 都成立 |
| Swizzle 消 bank conflict（1.2） | ★★★★ 抄，但 `Swizzle<B,M,S>` 参数要按元素字节数重推（fp8 时必须改） |
| 线程布局（1.2b） | ★★ **不要抄字面量**，按 [定律 3](DESIGN_RULES.md) 的公式推 |
| Epilogue SMEM 中转（1.3） | ★★★★ 抄，且 smem 复用技巧很实用 |
| TiledMMA 拼装（2） | ★★★ 抄结构，但 warp 网格要开放成参数（见 [定律 2](DESIGN_RULES.md)） |
| stride-0 bias 广播（3） | ★★★★ 抄，做任意 per-channel 参数的融合都用得上 |

---

## 6. FP8 kernel（`gemm_fp8_tn.cuh`）：从 fp16 kernel 到 e4m3 改了什么

结构刻意与 `gemm_tn.cu` 保持一致（同样的多级 `cp.async` 流水、`ldmatrix`、smem 中转 epilogue），
可以逐行对照。1 字节元素带来的改动只有五处，每处都能从上面的原理推出来：

| 项 | fp16 kernel | FP8 kernel | 为什么 |
|---|---|---|---|
| MMA 原子 | `SM80_16x8x16_F16F16F16F16_TN` | `SM89_16x8x32_F32E4M3E4M3F32_TN` | K 从 16 变 32；operand layout 与 int8 的 `SM80_16x8x32_S32S8S8S32_TN` **完全相同**，所以 `ldmatrix.x4` 的分区照搬 int8 路径即可 |
| `kTileK` | 32 | 64 | 保持每 stage 两个 K 原子（`nk=2`），寄存器双缓冲结构不变 |
| smem swizzle | `Swizzle<3,3,3>` on (8, 32) half | `Swizzle<3,4,3>` on (8, 64) e4m3 | **字节级完全相同的置换**：`M=3` 对 half 是 8 元素 = 16 B，对 1 字节元素 16 B = 16 元素 → `M=4`。`ldmatrix` 每线程行读 16 B 与元素类型无关，保住字节级 swizzle就保住了 bank-free |
| G2S 线程布局 | 写死 `(32, 4)` | `(kThreadNum/(kTileK/16), kTileK/16)`，每线程 16 元素 | 定律 3；并加了 `kTileM/N % 行tiler == 0` 的 `static_assert`——16 warp 时 192 行除不尽 128 行 tiler 实测直接**非法访存** |
| 累加 | fp16 in tensor core | **fp32 scratch + 定期 FADD 提升** | 见 §6.1，这是 FP8 独有的一层 |

Epilogue 多了一步：scale 在 fp32 里乘完再 cast 到 bf16。`scale_a[M]` / `scale_b[N]` 用
stride-0 广播张量 + `partition_C` 取到与累加器同分布的视图（和 bias kernel 同一个技巧），
per-tensor 就是 stride 全 0 的退化情况。

### 6.1 sm_89 fp8 tensor core 不是全精度 fp32 累加

第一版 kernel 直接用 tensor core 累加，对量化参考的 maxerr 是 `torch._scaled_mm` 的 **2 倍**
（1.58e-2 vs 7.92e-3）。最差元素：ref=2.250206，`_scaled_mm`=2.2500，我们=**2.2344**——
fp32 累加器本身偏离 ≥2e-4，相对 ~2⁻¹³，远超 fp32 舍入。K=3072 的 96 次 mma 每次都对
running sum 做一次有限精度的加法，误差累积到一个 bf16 ulp 就可见了。
这是 DeepSeek-V3 在 H800 上记录的同一现象，CUTLASS 为此有 `fp8_accumulation.hpp`（sm90）和
`mma_multistage_blockwise.h` 的 `tmp_accum_`（sm89）。

解法只有一种：**mma 写进一个清零的 scratch 片段，定期用普通 FADD 加进真正的 fp32 累加器**。
代价是每线程多一份累加器（定律 2 要按 `2 × acc/thread` 算）。实测（128×192 8 warp，1024×3072×3072）：

| `kPromoteSteps` | 含义 | regs | lmem | 延迟 | vs `_scaled_mm` |
|---|---|---|---|---|---|
| 0 | 不提升（raw） | 186 | 0 | 47.5us | 1.68×，但误差 2× |
| **2** | 每 64 K 提升 | 250 | 0 | **49.2us（+3.5%）** | **1.62×**，误差同级 |
| 4 | 每 128 K 提升 | 255 | 40 B | 58.1us | 与 `_scaled_mm` **逐位相同**（它也是 128 K），但溢出 |
| −1 | per-atom 4 寄存器 scratch | 198 | 0 | 54.5us | 8 ALU op/mma 反而更贵 |

P2 与 P4 的差别全在寄存器：scratch 生命期越短编译器分配得越好。这也解释了为什么 per-atom
（寄存器几乎零开销）反而输：它把成本从寄存器搬到了 ALU 发射槽。

**结论**：FP8 kernel 的可用精度取决于 promotion，而 promotion 的可用性取决于寄存器——
定律 2 在 FP8 下要按两份累加器算，128×192 8 warp（96×2=192）是 255 上限内最大的那个 tile。

### 6.2 blockwise scale 骑在 promotion 上（`gemm_fp8_blockwise_tn`）

DeepSeek-V3 的量化方案要求每个 128-K 块有自己的 scale：
`D[m,n] = Σ_kb sa[m,kb]·sb[n/128,kb]·(该块内的部分点积)`。
看起来要在 K 循环里做逐块乘法，但 §6.1 的 promotion 恰好提供了现成的挂点——
**把 promotion 的 FADD 换成 FMA 就是 blockwise**，寄存器占用一字不变：

- 分配律让 promotion 间隔与 scale 块解耦：64-K 间隔的两次 promotion 用同一个 kb 的 scale，
  结果与单次 128-K promotion 数学相同（`(p1+p2)·s = p1·s + p2·s`）。
  上一版结论"blockwise 需要会溢出的 P4 间隔"是错的，不需要。
- 每元素的 `(m, n)` 全局坐标来自 `make_identity_tensor(shape(M,N))` + `partition_C`——
  identity tensor 不占寄存器，坐标是纯下标算术。这解决了 kTileN=192 横跨 1.5 个 weight 块、
  `n → n/128` 在 tile 内非仿射的问题。
- uniform scale（全 1）时与 per-tensor kernel **逐位相同**（测试
  `test_blockwise_agrees_with_per_tensor_when_scales_are_uniform` 把 FMA 路钉在 FADD 路上）。
- 开销：**+26-29% vs per-tensor**（每 promotion 每线程 96×2 次 L1 scale load + FMUL）。
  去重缓存（8 行 + ≤3 n 块 / 线程）可把 load 数降 ~17×，留作后续优化。
- 另一个教训进了 `ops.py`：Python 侧每次调用 `torch.ones(1)` 造默认 scale = 两次额外
  kernel launch ≈ 18us——比 M=1024 的 GEMM 本身还贵三分之一。默认/浮点 scale 按 device 缓存。
