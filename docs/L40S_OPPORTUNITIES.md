# L40S (sm_89) 尚未挖掘的优化空间

本仓 FP8 路径已在 decode 区间领先 NVIDIA 栈 1.13-1.23×（[POSITIONING](POSITIONING.md)）。
这份文档回答下一步：**还有什么可挖、每项值多少、代价多大**。

所有"实测"数字来自 `bench/data/*.log`；所有**估算**都标注了推导依据，不要当实测引用。

---

## 0. 前提：sm_89 到底有什么

下表逐条查证过 `gemm_l40s/csrc/cutlass-3.5.0/`（CUTLASS 4.7.1）源码，不是凭印象。

| 能力 | sm_89 | 依据 |
|---|---|---|
| FP8 e4m3/e5m2 MMA | **有** | `cute/arch/mma_sm89.hpp` 8 个原子（本仓已用） |
| FP8 2:4 结构化稀疏 | **有** | `cutlass/arch/mma_sparse_sm89.h`：`SparseMma<GemmShape<16,8,64>, float_e4m3_t, ..., arch::Sm89>`，`kSparse=2`，有单测 |
| Stream-K 调度 | **有** | `gemm/threadblock/threadblock_swizzle_streamk.h` **无 arch 门槛**（2.x device API） |
| `cp.async` 全系 | 有 | `cute/arch/copy_sm80.hpp`（CACHEGLOBAL / CACHEALWAYS / 两者的 ZFILL） |
| `ldmatrix` 含转置版 | 有 | `copy_sm75.hpp`：`SM75_U32x{1,2,4}_LDSM_N` 与 `..._MOVM_T` |
| mbarrier（PTX 层） | **部分** | `mbarrier.init/arrive/test_wait` 是 sm_80+；但 `mbarrier.try_wait` 要 sm_90 |
| CUTLASS `barrier.h` 封装 | **不可用** | 整个文件被 `__CUDA_ARCH__ >= 900` 门住（`CUDA_BARRIER_ENABLED`），sm_89 下退化为 `CUTLASS_NOT_IMPLEMENTED()` |
| TMA / wgmma / cluster / DSMEM | **无** | `cute/arch/copy_sm90_tma.hpp`、`mma_sm90_gmma.hpp`、`cluster_sm90.hpp` 均 sm_90 起 |

> **两处需要纠正的常见预期**
>
> 1. "sm_80+ 有 mbarrier，所以能用 CUTLASS 的 barrier 封装做 warp specialization" —— **不成立**。
>    硬件指令确实在，但 CUTLASS 的封装是 sm_90 门控的，且它用的 `try_wait` 本身就要 sm_90。
>    在 sm_89 上要么写裸 PTX（`test_wait` + 自旋），要么用 libcu++ 的 `cuda::barrier`。
> 2. CUTLASS **没有 `sm80_pipeline.hpp`**（只有 sm90/sm100）。它自己的
>    `sm80_mma_multistage.hpp` 主循环用的就是 `cp_async_wait<Stages-2>() + __syncthreads()`
>    ——**与本仓完全同款**。即 NVIDIA 自己在 sm_80/89 上也没做 warp specialization。
>    这是判断 A1 收益时最重要的一条旁证。

### 本仓现状（作为下面所有估算的基准）

| 项 | 现状 |
|---|---|
| 主循环同步 | 每个 k-tile **1 次** `__syncthreads()`（`gemm_fp8_tn.cuh:289`）；K=3072、kTileK=64 → 48 次 |
| tile 分发 | 手工 6 档（128×192 / 128×128 / 64×192 / 64×128 / 64×64 / 32×64）按 wave 占用率选 |
| 达成带宽 | 小 M 383-444 GB/s；大 M 392 TFLOPS |
| 已知瓶颈 | 小 M **占用受限**（M 128→512：FLOP×4 而时间 +1.5%），非带宽受限 |

---

## A. 仿 sm90、用 sm80/89 原语实现的结构性优化

### A1. Warp specialization（producer/consumer 角色分离）

**机制**：sm90 把一个 warpgroup 专做 TMA 取数、其余专做 wgmma，用 mbarrier 做细粒度
生产者-消费者同步，从而消除全块 barrier。

**在 sm_89 上为什么收益远低于预期**——三条独立理由：

1. **`cp.async` 不是单线程批量操作**。TMA 由**一个线程**发起整块拷贝，所以 sm90 拿一个
   warpgroup 当 producer 不损失取数吞吐。而 `cp.async` 每线程搬 16 B：一个 128×64 的 fp8
   tile = 8192 B，需要 512 个线程-次。当前 256 线程做 2 轮；若只留 1 个 warp 当 producer，
   要 16 轮，**取数发射并行度掉 8×**。producer 会成为新瓶颈。
2. **同步开销的天花板本来就不高**。48 次 block barrier，每次假设 100-200 cycle 的落后线程
   等待，合计 4800-9600 cycle ≈ **2.1-4.2 us @2.3 GHz**（*估算*，按 barrier 典型开销外推）。
   对照 M=128 的 24.1 us kernel，即使全部消除也只有 **9-17% 上界**。
3. **当前瓶颈不在这里**。小 M 实测是占用受限（填 CTA 直接换加速），大 M 已到 392 TFLOPS。
   同步不是任一端的主导项。

**结论**：**不建议做**。工程量大（裸 PTX mbarrier + 自旋 `test_wait`，无 CUTLASS 支撑，
NVIDIA 自己在这一代也没做），收益上界 9-17% 且实际会被 producer 发射并行度损失吃掉一部分。

**若仍要做**，唯一合理形态是"半特化"：不分离 warp 角色，而是把 barrier 粒度从 block 降到
warp 组（`bar.sync` 带 barrier id），只同步真正共享 smem stage 的那几个 warp。工程量小得多，
收益是上面 9-17% 的一部分。

---

### A2. Persistent 与 Stream-K：分别评估

Persistent CTA 循环领取输出 tile，可以改变 tile 交接与缓存复用，但不会在输出 tile 数
少于 SM 数时自动增加有效并行度。Stream-K 则拆分 K 工作，需跨 CTA 的 partial-sum fixup。
CUTLASS 的 Ampere Stream-K 调度可作为源码参考；可移植的调度思想不代表直接适配本仓
per-token 1×128 scales 与 SM89 promotion。

只有新的固定工作点或机制证据值得重开此项。不能用 wave 的相关性外推 1.5–2.0× 收益，
也不能承诺替代所有 tile 菜单。若拆 K，每段必须先完成对应 scale block 的 promotion，
再归约已经缩放的 FP32 partial sums；scale 不能重复施加。

---

### A3. Ping-pong：epilogue 与 mainloop 重叠

**机制**：sm90 的 pingpong schedule 让两个 warpgroup 交替，一个做 mainloop 时另一个做
epilogue，从而隐藏 epilogue 的 smem 中转与写出。

**sm_89 上的对应做法**：不需要 warp 角色分离，只需**软件流水化 epilogue**——把当前 tile
的 R2S/S2G 与下一个 tile 的前几个 k-step 交错。前提是 persistent kernel（A2），否则一个
CTA 只做一个 tile，没有"下一个 tile"可重叠。

**收益估算**：本仓 epilogue 为 fp32→bf16→smem→`STG.128`，含 2 次 `__syncthreads()`
（`gemm_fp8_tn.cuh:388,393`）。占 kernel 时间估计 5-10%（*估算*，按 M=128 时
`M×N` 输出 0.79 MB 相对 B 的 9.4 MB 流量比外推）。重叠后可回收其中大部分。

**依赖 A2**。单独做没有意义。

---

## B. 算子融合 —— 本仓的长期价值所在

cuBLAS 结构上给不了这些。下面的流量账区分 **L2 命中**与 **HBM**：本仓实测 B 常驻 96 MB L2，
所以中间激活的往返也多半落在 L2（L2 带宽量级 ~2 TB/s，HBM 864 GB/s）——**用 HBM 带宽算
省下的时间会高估，两个口径都给出**。

### B1. GEMM + SwiGLU：已实现并测量

`matmul_fp8_swiglu_act` 共享 A、计算 gate/up 双 B tile，在 FP32 中做 SwiGLU，再输出 FP8
和 per-128 scales。当前使用 32×128 tile、stage=2；六个测点 cold 为 0.63–0.75×，graph
为 0.43–0.83×，不支持替换相应两核路径。M=1/32 eager 有正收益，适用条件见
[BENCHMARK](BENCHMARK.md)。64×128 launch failure 的寄存器原因尚未通过资源报告确认。

### B2. GEMM 写下一层 FP8 激活：已实现，收益按路径区分

`matmul_fp8_act` 与 `moe_blockwise_gemm_act` 在 epilogue 写 FP8 与 `(rows,N/128)` scales，
省 BF16 global-memory 一写一读及独立量化 launch。值仍经 FP32→BF16 smem→FP32→FP8，
当前 amax 来自 FP32 fragment。每 CTA 覆盖完整的 128 列 group，归约不跨 CTA。

省流量为 `4·rows·N` 字节；不融合时 BF16 写读和 FP8 写合计约 `5·rows·N`，融合仍需
约 `rows·N` 的 FP8 写与 scale 写。流量比例不能直接当性能倍率。

Dense 表中 graph 比值均小于 1；grouped 的 T=32/256/2048 cold 为 1.18/1.26/1.38×，
graph 为 1.24/1.29/1.41×，T=1 三种口径均小于 1。中间张量小于 L2 的测点也有收益，
不能用容量阈值代替 A/B。完整数据与分配策略限制见 [BENCHMARK](BENCHMARK.md)。

---

### B3. GEMM + per-channel dequant（W8A8 反量化融合）

**机制**：本仓 blockwise 已经在 promotion 时做 FMA scale，per-channel（per-N）dequant
是它的退化情况——**已经支持**（`scale_b` 可为长度 N 的向量）。

**剩余空间**：把 dequant 与后续的 bias/激活合并成一趟（即 B1 的一部分）。单独看
**无新增收益**，列出是为了说明这块已经做完。

---

### B4. QKV 融合投影 ★★ 已实测，收益比原估计大一个量级

**原估计是错的。** 早先按"A 只取一次"估收益 <5%，但那不是主要机制——A 在小 M 本来就小、
且大概率 L2 命中。真正的机制是 **KV 头少导致 N 极小**：Qwen3-30B-A3B 只有 4 个 KV 头，
k_proj/v_proj 的 N=512，无论选哪个 tile 都只有 **16 个 CTA 铺 142 个 SM**。
三次填不满的发射合成一次填得好的发射，是 GPU 侧的收益，不只是 CPU 侧的。

**实测**（`bench/bench_qkv_merge.py`，K=2048，split=[4096,512,512] vs merged N=5120）：

| M | split eager | merged eager | | split graph | merged graph | |
|---|---|---|---|---|---|---|
| 1 | 29.1us | 15.3us | 1.91× | 14.1us | **5.2us** | **2.71×** |
| 64 | 29.5us | 15.8us | 1.87× | 16.8us | 7.3us | **2.29×** |
| 256 | 32.9us | 27.2us | 1.21× | 26.0us | 21.3us | 1.22× |
| 512 | 45.5us | 52.5us | 0.87× | 38.5us | 44.3us | **0.87×** |

**注意收益在 CUDA graph 下变大而不是变小。** eager 的固定开销加在分子分母上，把比值压平了；
去掉它才看见真实差距。M=64 时各投影的 GPU 时间：

```
N=4096   7.98us   128 CTA / 142 SM
N=512    5.41us    16 CTA / 142 SM   <- 1/8 的工作量，2/3 的时间
N=512    5.19us    16 CTA / 142 SM
N=5120   7.47us    80 CTA / 142 SM   <- 合并后，比 q_proj 单独还快
```

**M≥512 反转（0.87×）**，两个原因叠加：合并后的 N=5120 在 M=512 恰好是代价模型的残差形状
（网格实测 1.05-1.08× 偏差，见 `grid_sweep.csv`），且 160 CTA 落在 142 SM 的整数上方、
尾波很差，而拆开时 q_proj 的 128 CTA 是 0.90 wave。

**落地方式（关键）**：合并是权重布局的一次性决定，但**调用时仍可自由二选一**——
B 是 (N,K) 行主序，q/k/v 恰好是连续的行块，且边界 4096/4608/5120 全部 128 对齐，
scale 张量 `(40, 16)` 的行块 0-31 / 32-35 / 36-39 同样对齐。
**切片零拷贝**，所以：权重按合并存，M 小走一次调用、M 大走三次调用，交叉点在 256~512 之间。

**对模型的量级**：decode 每步省 0.43 ms（48 层），对一个 ~33.6 ms 的 MoE 带宽受限步长约 1.3%
——与"算子优化在 decode 上值约 2%"的结论一致。

---

### B5. GEMM + RMSNorm

RMSNorm 需要整行 hidden 维的平方和，本仓 B2 只在单个 128 列 group 内求 amax，
两者归约范围不同。将 RMSNorm 融进当前 epilogue 需要新增跨 CTA 归约或后续 pass，
不能作为 B2 的低成本直接扩展。先在真实链中测 RMSNorm 段占比，再决定是否立项。

---

## C. L40S 独有资源

### C1. 96 MB L2 + `cudaAccessPolicyWindow`（L2 persistence）

**机制**：把权重区间标记为 persisting，让它在 L2 里不被普通访问驱逐。

**权重驻留边界**（*计算值*）：

| 权重形状 | fp8 大小 | 占 L2 |
|---|---|---|
| 3072×3072 | 9.4 MB | 9.8% |
| 4096×4096 | 16.8 MB | 17.5% |
| 11008×4096（FFN） | 45.1 MB | 47.0% |
| 8192×8192 | 67.1 MB | 69.9% |

**但对 LLM decode 基本不成立**——这是最需要说清的一点：
一次 decode step 要遍历**所有层**，7B 模型 fp8 权重约 7 GB ≫ 96 MB，
单步内没有任何权重复用；跨 step 的复用早被后续层冲掉。**L2 persistence 在这里没有对象可钉**。

**成立的场景**（按可用性排序）：

| 场景 | 为什么成立 |
|---|---|
| **小模型 / 单层反复调用** | 权重总量 < ~60 MB 时可整体钉住 |
| **MoE 热专家** | 少数专家被高频命中，钉住这几个专家的权重 |
| **Prefill 分块** | 同一层权重对多个 chunk 重复使用 |
| **Benchmark 循环本身** | ← 见下方警告 |

> **对我们自己数据的重要警告**：本仓所有 benchmark 在循环里反复用同一个 B，
> **B 天然常驻 L2**。这解释了为什么 cuBLAS bf16 实测达成 1110 GB/s，超过 864 GB/s 的
> HBM 规格。**真实 decode 中所有实现都会更慢**，因为要从 HBM 取权重。
> 相对比较仍然有效（同等条件），但绝对数字偏乐观——引用时要说明。

---

### C2. e4m3 2:4 结构化稀疏

**机制**：`SparseMma<GemmShape<16,8,64>, float_e4m3_t, ..., arch::Sm89>`，`kSparse=2`，
`kMetaSizeInBits=2`。同一条指令的 K 从 32 翻到 64 → **理论算力 2×**；
A 操作数存储 0.5 B/元素 + 2 bit metadata = **0.75 B/元素**（dense 1.0）。

**三道门槛**：

1. **需要 2:4 剪枝 + 微调**。每 4 个元素恰好 2 个非零，是训练/后训练工作，不是 kernel 工作。
2. **CUTLASS 约定稀疏的是 A 操作数**，而本仓布局 A=激活、B=权重。要让**权重**稀疏，
   需要交换操作数或改用 NT 布局——牵动整个 mainloop 的 layout 推导。
3. **decode 用不上**。2× 是算力收益，而小 M 实测是占用/访存受限（M 128→512 FLOP×4
   时间仅 +1.5%）。**只在 prefill / 大 M 兑现**，那里我们本来就只与 `_scaled_mm` 打平。

**结论**：**优先级低**。除非已有 2:4 剪枝好的模型，否则收益兑现路径太长。
存储减半（0.75 vs 1.0 B）倒是能缓解 C1 的 L2 驻留压力，属于附带收益。

---

### C3. 142 SM 的非 2 的幂特性 —— 我们优势的结构性来源

**142 = 2 × 71，而 71 是质数**，因子只有 {1, 2, 71, 142}。这意味着**几乎任何 CTA 数都无法
整除 SM 数**，wave 量化的余数几乎总是存在。

**为什么这是我们赢的原因**：厂商库的 tile 启发式按常见配置（2 的幂 SM 数、H100 的 132 SM）
调优，在 142 上必然留下余量；而我们在 host 侧**实际计算** wave 效率再选 tile（[定律 1](DESIGN_RULES.md)），
能吃掉这部分。实测 fp16 侧 1.13-1.42×、FP8 小 M 侧 1.13-1.23× 都源于此。

**还能怎么利用**：
- 71 是质数 ⇒ 没有任何 tile 划分能整除 ⇒ **Stream-K（把工作量而非 tile 数均分）在 L40S 上
  比在 132 SM 的 H100 上更有价值**。这是 A2 优先级高的又一个理由。
- 反向提醒：任何"凑整"的 tile 表都只能逼近，无法根治——不要在 tile 档位上无限加档。

---

## D. 不值得做（避免重复投入）

| 方向 | 为什么不做 | 证据 |
|---|---|---|
| TMA / wgmma / cluster / DSMEM | 硬件不存在（sm_90+） | `copy_sm90_tma.hpp` 等的 arch 门 |
| 用 CUTLASS `barrier.h` 做 warp spec | 整文件 `__CUDA_ARCH__>=900` 门控；其 `try_wait` 也要 sm_90 | `cutlass/arch/barrier.h:43` |
| 完整 warp specialization | `cp.async` 是每线程操作，producer warp 会成为新瓶颈；收益上界仅 9-17%；NVIDIA 自己在 sm_80 也没做 | 见 A1；`sm80_mma_multistage.hpp` 用同款 `__syncthreads` |
| 对 B 可驻留 L2 的形状套用 group-M rasterization | 既有测点无收益；大权重场景已有 M-fast 例外 | `round1_full.log`、`mfast_grid_ab.log` |
| 单纯提高占用率 | bf16 128×128 从 4→8 warp 拿到 2 CTA/SM，全 shape 慢 8-12% | `round4_bf16_tuning_c471.log` |
| 16-warp 配置 | `__launch_bounds__(512)` 把寄存器压到 128/线程，任何 promotion 配置都溢出 | `fp8_sweep.log` |
| per-atom promotion | 省寄存器但 8 ALU op/mma，实测全 shape 慢于 P2 | `fp8_sweep.log` |
| 追 HBM roofline 当目标 | B 常驻 L2，cuBLAS 实测 1110 GB/s > 864 HBM 规格；判据应是 wave 数 | `smallm_baseline.log` |
| 通用 bf16/fp16 GEMM | 最好 0.94-1.05×，仅 wave 对齐点例外 | [POSITIONING](POSITIONING.md) |
| RMSNorm 直接并入 B2 | 需要整行归约，B2 只有 per-128 group 归约 | 见 B5 |

---

## E. 当前行动表

| 项 | 状态/边界 | 验证要求 |
|---|---|---|
| B2 | dense/grouped 已实现；正收益见 B2 测点 | 同轮 CUDA 两趟对照，分开 eager/graph/cold |
| SwiGLU epilogue | 已实现；当前 graph/cold 测点负收益 | 新资源或布局改动需固定 tile A/B |
| QKV 合并 | 已有实测，调用方拼权重 | 复用现有测点，不重新扫轴 |
| `out=` | FP8 路径已支持 | 固定地址、先 warmup，再 capture |
| CUTLASS packed FP8 conversion | 独立固定点 A/B 通过，见 BENCHMARK | RNE 字节/scale 精确对照、S2G segment 布局证明 |
| CuTe gather | 已实现；安全修复后的独立 A/B 通过 | 负 slot 安全地址与 ZFILL、输出/性能 A/B |
| canonical SW128 layout | 静态等价/数值门通过，性能持平 | 归一化布局等价门，SM89 编译与运行 |
| epilogue/mainloop 重叠 | 研究候选 | 先量同步/epilogue 成本与寄存器资源 |
| L2 cache policy | 未有直接旧/新 hint A/B | 同 kernel、同 shape、只改 hint |
| Persistent/Stream-K | 非自动加速结论 | 新前提成立时再做固定点验证 |
| 2:4 稀疏 | 需已剪枝模型与专用布局 | 不与稠密数值契约混用 |

冷 L2 是缓存受冲刷场景的测量方式，不能等同全部 serving。冷态收益可能上升或下降。
既有 scale 去重寄存器缓存实验已回退，不应再从冷态表自动推导“必做”。
