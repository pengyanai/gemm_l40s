# 优化技术思路：每一项为什么成立

本仓做的每项优化，背后都是一个可以事先算出来、事后被实测证实的机制。
这篇按"问题 → 机制 → 为什么在 L40S 上成立 → 实测验证"的顺序记录推理链，
供后来者判断哪些结论能迁移、哪些是 sm_89 特有的。

数字全部可溯源到 `bench/data/*.log`；定律编号对应 [DESIGN_RULES.md](DESIGN_RULES.md)。

---

## 0. 一条贯穿全文的判断方法

GEMM 优化里最容易犯的错，是**用错了瓶颈模型**。同一个 kernel 在不同 (M,N,K) 下可能分别是
计算受限、带宽受限、占用受限、寄存器受限——用错模型会把力气花在不动的那一维上。

本仓踩过两次，都记在附录里：

| 错误模型 | 导致的错误判断 | 实测真相 |
|---|---|---|
| 「fp16 累加快 2×，所以 accumulate 位宽是杠杆」 | 以为 2.2× 来自 MMA 速率 | 同 tile 不溢出对照只有 **1.06×**；2.2× 是**寄存器溢出**惩罚 |
| 「小 M 受 HBM 带宽限制」 | 算出 12.3us 下限并当目标；据此判定 split-K 会反噬 | B 常驻 **96 MB L2**，cuBLAS 实测达成 **1110 GB/s > 864 HBM 规格**；真实约束是**占用率** |

**判据顺序**（按这个顺序问，能避开上面两类错误）：

```
1. 算 wave 数        → 机器是不是根本没填满？（定律 1）
2. 查 regs / lmem    → 是不是在溢出？（定律 2）
3. 算 acc/thread     → 换 dtype 后寄存器压力翻倍了吗？
4. 比 达成 GB/s      → 与同 shape 的 cuBLAS 比，差一个量级才谈带宽
5. 最后才看 TFLOPS   → 只有前四条都健康时，算力才是瓶颈
```

一个实操信号：**时间对工作量不敏感 = 占用受限**。实测 N=K=3072 时 M 从 128→512
（FLOP 翻 4 倍），时间只从 47.1→47.8us（**+1.5%**）——kernel 绝大部分时间在等，
此时任何 tile 内部的微优化都是白做，唯一有效的动作是把 CTA 填满。

---

## 0b. 测量卫生：三个会让整张表作废的坑

优化结论只有在测量可信时才成立。这三个都是实测踩到的，每一个都能让趋势整体失真：

| 坑 | 后果 | 规避 |
|---|---|---|
| **从 GPU 冷态起测** | 空闲 210 MHz，扫描中爬到 1965 MHz——小 M 在低频测、大 M 在高频测，**表内部不可比** | 测前跑满负载预热到时钟稳定；跨轮只比比值不比绝对值 |
| **每次 launch 调驱动 API** | `cudaFuncSetAttribute` 放在 launch 路径上，小 M 端到端 **+96%**——测的是包装不是 kernel | 一次性化（函数内 `static`）；用「Python 入口 vs 直调 binding」交替顺序测量来隔离 |
| **`os.environ.setdefault` 设 arch** | 变量存在但为空值时不被覆盖 → nvcc 为 7 个架构各编一遍，编译 5.1× 慢 | 无条件赋值 |

第二条尤其隐蔽：它**随 M 变化**（M=8 时 +96%，M=4096 时 −0.3%），看起来像是"小 M 有额外瓶颈"
这样的算法结论，实际只是一个恒定 ~14us 的固定开销被小 M 的短运行时放大。
**判别方法：把疑似开销换算成绝对值**——若它随规模基本恒定，那是固定开销不是算法特性。

---

## 1. Wave 量化：为什么 tile 尺寸是小 M 的唯一杠杆

### 机制

一个 CTA 占一个 SM 的一份 slot，GPU 按 wave 调度：

```
CTA 数 = ⌈M/kTileM⌉ × ⌈N/kTileN⌉
waves  = CTA 数 / (SM 数 × ctas_per_sm)
效率上界 ≈ waves / ⌈waves⌉
```

waves=1.05 是最差情形：多出的 0.05 要占满一整轮，尾波浪费 95%。
waves=0.90 反而接近最优——一波干完、零尾波。

### 为什么在 L40S 上格外重要

L40S 有 **142 个 SM**，不是 2 的幂。而主流 hidden size 全是 2 的幂或其倍数
（3072、4096、6144），`⌈N/kTileN⌉` 落在 142 的整数分之一上纯属巧合。
cuBLAS 的启发式表要覆盖所有架构，142 这个尴尬数字在其调优优先级里排在 H100 之后——
**这就是我们能赢的结构性来源**，不是我们实现更好。

`kTileN=192` 之所以在 1024×3072×3072 上赢 1.42×，正是因为
`⌈3072/192⌉ × ⌈1024/128⌉ = 16 × 8 = 128 CTA`，落在 142 SM 上 = **0.90 wave**。
换个 shape 这个巧合就没了——所以单一固定 tile 必然在多数 shape 上输。

### 实测验证

小 M 区间 gap 与 wave 数**单调对应**，无例外：

| wave | 0.11 | 0.23 | 0.45 | 0.90 |
|---|---|---|---|---|
| 我们 / `_scaled_mm` | 0.63× | 0.71-0.80× | 0.96× | **1.23×** |

盈亏平衡在 wave≈0.5，稳赢要 ≥0.9。这条关系精确到可以用来**预测**：
优化前 `kTileM=128` 在 M=128 只有 16 CTA（0.11 wave），预测会大幅落后——实测 0.63×，吻合。

### 落地方式：为什么"最宽优先"的启发式最后被删掉了

朴素的 `waves/⌈waves⌉` 有个众所周知的毛病：M 很大时所有 tile 的波数都远大于 1，
得分全部趋近 0.98，最窄的 tile 会靠舍入微弱胜出——方向正好反了。

早先的对策是加一层启发式：**从最宽 tile 出发，只在机器确实空转时才让路**
（`eff ≥ 0.85` 就立即采用，否则要更窄的 tile 好过 1.15 倍才换）。它治住了大 M，
但**掩盖了病因**：得分里根本没有"窄 tile 要多读操作数"这一项，
所谓"最宽优先"不过是把这一项硬编码成了顺序偏好。

代价在小 M 上现形。占用率被当成吞吐倍数写进分母后，窄 tile 翻倍的 CTA 数被
occ 翻倍精确抵消，几个候选打成平手，于是"最宽优先"把最差的那个留下了——
M=16 实测**慢 4.03×**（见[定律 1](DESIGN_RULES.md#定律-1--wave-量化tile-尺寸的选择依据)）。

把缺的那一项补进代价函数（`(kTileM+kTileN)·B`，B ≈ 50 MAC/byte），
启发式就不需要了：直接对 cost 取 argmin，大 M 自然选宽 tile（窄 tile 的流量项贵），
小 M 自然选窄 tile（轮数项贵）。**一个原本要用规则打补丁的地方，
补上真实机制之后规则就消失了。**

小 tile 的重复读在 L40S 上由 96 MB L2 吸收（B 矩阵最大 16.8 MB），HBM 冷流量不变——
所以 B 的值是对着 L2 带宽而不是 HBM 定的。换到 L2 小的卡上，这个常数要重估。

---

## 2. 累加器寄存器：为什么换 dtype 会改变最优 tile

### 机制

```
acc/thread     = kTileM × kTileN / kThreadNum
累加器寄存器数 = acc/thread × (f32 累加 ? 1 : 0.5)   # f16 两个打包进一个 32-bit
```

硬上限 255 寄存器/线程，再加上流水的地址与描述符寄存器，实用判据是
**f32 累加下 acc/thread > 128 几乎必然溢出**。

### 为什么这条决定了 bf16 的命运

sm_80/sm_89 上 bf16 **只有一个** MMA 原子 `SM80_16x8x16_F32BF16BF16F32_TN`——
必须 f32 累加，没有 bf16 累加可选。于是把 fp16 调好的 `128×192` 直接搬到 bf16：
每线程 192 个累加器从 96 个寄存器（fp16 打包）变成 **192 个**，`regs=255 + 溢出 256 B`，
性能腰斩到 cuBLAS 的 0.40-0.58×。

**关键推论：`kThreadNum` 是设计变量，不是常数。** 原 config 把 warp 网格写死成 `(2,2,1)`=128 线程，
于是 tile 面积单方面决定了寄存器压力。放开它之后，加 warp 就是纯降压手段：
tile 不变、smem 不变、mma 总量不变，只是把同样的累加器摊到 2 倍线程上。

| bf16 128×192 | acc/thr | regs | lmem | 结果 |
|---|---|---|---|---|
| 4 warp | 192 | 255 | **256 B 溢出** | 0.40-0.58× cuBLAS |
| **8 warp** | **96** | **180** | 0 | 0.94-1.37× cuBLAS |

### 使用边界（同样重要）

**只在会溢出时加 warp。** 不溢出的场景下加 warp 反而慢 6-9%——更多 `__syncthreads()` 参与者、
每线程指令级并行下降。连"8 warp 换来 2 CTA/SM 更高占用率"（bf16 128×128，regs 228→128）
也是负收益，全 shape 慢 8-12%。

所以 warp 数是 tile 表的一个维度（`tile × stages × warps` 一起选），不是全局默认值。

---

## 3. FP8：为什么 promotion 是必需的，以及它的成本在哪

### 机制

sm_89 的 FP8 tensor core **不是全精度 fp32 累加**：实测每步 mma 对 running sum 的加法带
**~2⁻¹³** 的相对误差，远大于 fp32 的 2⁻²⁴。K=3072 累积 96 次后，输出对量化参考的 maxerr
是正确实现的 2 倍——正好是一整个 bf16 ulp。

最差元素：ref = 2.250206，CUTLASS(`_scaled_mm`) = 2.2500，raw tensor-core 累加 = **2.2344**。

这是 DeepSeek-V3 在 H800 上记录的同一现象；CUTLASS 用 `fp8_accumulation.hpp`（sm90）与
`mma_multistage_blockwise.h` 的 `tmp_accum_`（sm89）处理。

解法唯一：**mma 写进清零的 scratch，定期用普通 FADD 加进真正的 fp32 累加器**。

### 成本在寄存器（per-tensor 路径的结论）

promotion 要多持一份累加器 → 定律 2 要按 **2 × acc/thread** 算。实测（128×192 8 warp）：

| 策略 | 延迟 | regs | lmem | 与 `_scaled_mm` |
|---|---|---|---|---|
| 不提升（raw） | 47.5us | 186 | 0 | 误差 2×，**不可用** |
| **每 64 K（P2）** | **49.2us（+3.5%）** | **250** | **0** | 误差同级 |
| 每 128 K（P4） | 58.1us | 255 | 40 B | **逐位相同**（CUTLASS 也是 128 K）但溢出 |
| per-atom（4 寄存器 scratch） | 54.5us | 198 | 0 | 8 ALU op/mma 反而更贵 |

P2 与 P4 的差别全在寄存器分配——**scratch 生命期越短，编译器分配得越好**。
per-atom 把成本从寄存器搬到 ALU 发射槽，结果更差。

### 顺带解开的一个死结

早先判断"blockwise scale 需要 P4 间隔，而 P4 会溢出"，结论是做不了。
**这是错的，分配律解开了它**：`(p1 + p2)·s = p1·s + p2·s`——只要一个 128-K scale 块内的
每次 promotion 用同一个 scale，promotion 间隔与 scale 块大小**完全无关**。

于是 blockwise 就是把 P2 promotion 的 FADD 换成 FMA，**寄存器占用一字不变**：

```cpp
const int kb = (itile * kTileK) / 128;          // 本 k-tile 所属的 scale 块
auto c = tCcD(i);                                // identity tensor 给的全局 (m,n)，零寄存器
float s = sa[m·KB + kb] * sb[(n/128)·KB + kb];
tCrD(i) = fmaf(tCrAcc(i), s, tCrD(i));
```

### 代价的真实位置，以及把它减半的那个参数

代价是每次 promotion 每线程 96×(2 LDG + FMUL)。它有多大、大在哪，由一组对照钉死：

| 对照 | 4096×4096×4096 | 说明 |
|---|---|---|
| per-tensor，promotion 每 k-tile | 369.5us | |
| per-tensor，**promotion 完全关掉** | 368.3us | 差值 ≈ 0 |
| blockwise，promotion 每 k-tile（kTileK=64） | 481.4us | vs per-tensor **+28%** |
| blockwise，**kTileK=128** | 409.6us | +8% |

per-tensor 关掉 promotion 一分钱都省不下来 ⇒ **开销不在 promotion 的 FADD/clear，全在
blockwise 多出来的那两次 `__ldg`**。数量级也对得上：每 k-tile 每线程 ~384 条标量指令，
对每 warp 48 条 MMA 指令。

减半的办法不在几何而在 `kTileK`。scale 块是 128-K，而 `kTileK=64` 意味着**一个 scale 块内
promotion 跑两次、两次用同一个 scale**——由 `(p1+p2)·s = p1·s + p2·s`，第二次是纯冗余。
`kTileK=128` 配 `kPromoteSteps=4` 让一个 k-tile 恰好等于一个 scale 块，load 数量减半：

- blockwise 全 M 区间 **1.11-1.42×**（`bench/data/blockwise_*_ktilek128.log`）
- 累加深度 64→128 K，相对误差 1.41e-3 → **1.42e-3**（fp8 量化主导，累加深度不是瓶颈）
- 寄存器不变：`kTileK` 不进 `kAccPerThread`

注意与上表 P4 那一行的区别：那次 P4 是**在 kTileK=64 下**做的，scratch 的生命期跨了两个
k-tile，所以 spill 40 B、反而更慢；kTileK=128 的 P4 下一个 k-tile 又只对应一次 promotion，
生命期回到 tile 内，实测 254 regs / 0 B。**同一个 kPromoteSteps 值，成败取决于它是否与
k-tile 边界对齐。**

per-tensor 不跟这个改动：它的 promotion 没有 scale load（上表第 1-2 行），kTileK=128 在
M<4096 是持平或倒退。两条路因此有各自的 tile 表。

---

## 4. M predication：读侧填零、写侧跳过，为什么是两种语义

### 机制

decode 的 M 是任意值（1、7、33），而 tile 是 128 的倍数——最后一个 M-tile 必然是部分的。
读和写需要**不同**的处理：

- **读侧**：越界行必须产生 **0**，这样它们对累加器的贡献是精确 0，不污染有效行的结果。
- **写侧**：越界行必须**根本不写**，否则会破坏输出张量之外的内存。

CuTe 恰好用同一个 `copy_if` 接口表达了两者，区别在 Copy_Atom 的能力：

```
Copy_Atom::call 会探测 traits.with(bool)：
  SM80_CP_ASYNC_CACHEGLOBAL_ZFILL  有  → 谓词假时硬件填零   → 读侧
  UniversalCopy                    没有 → 谓词假时跳过该次拷贝 → 写侧
```

这不是猜的，是从 CuTe 源码确认的——两种语义正好各自对路，所以读写两侧都用 `copy_if`
但换不同的 atom 即可。B 保持非 ZFILL（N 方向契约未变，不必付这个代价）。

blockwise 路径还要额外保护 scale 读取：越界行的 `sa[m]` 不能读，行索引钳位到 `m-1`
（那些行的累加器本就是精确 0，钳位纯为访存安全）。

### 收益

M predication 本身不提速，它把契约从 `M%128` 放宽到 **M 任意**——
这是 serving 的硬门槛。真正的提速来自它解锁的小 tile 分发（第 1 节）。

---

## 5. 这些结论哪些能迁移

| 结论 | 迁移性 |
|---|---|
| 判据顺序（wave → regs → acc/thread → GB/s → TFLOPS） | **通用**，任何 GEMM kernel 调优都适用 |
| wave 量化决定 tile | **通用**，但 142 SM 这个具体数字是 L40S 的 |
| acc/thread ≤ 128（f32 累加） | **通用于 255 寄存器上限的架构**（sm_70 至 sm_90 都是） |
| 加 warp 只在溢出时有用 | 通用 |
| FP8 需要 fp32 promotion | **sm_89 特有的强度**；sm_90 的 wgmma 累加精度不同，需重测 |
| 分配律让 promotion 间隔与 scale 块解耦 | **纯数学，通用** |
| 缩 tile 的代价被 L2 吸收 | **L40S 特有**（96 MB L2）；L2 小的卡上这个权衡会反转 |
| 我们对 cuBLAS 的优势来自 142 SM 的调优空档 | **L40S 特有**，换卡即失效 |

后续可挖掘的方向见 [L40S_OPPORTUNITIES.md](L40S_OPPORTUNITIES.md)；
完整阶梯数据见 [LADDERS.md](LADDERS.md)。
