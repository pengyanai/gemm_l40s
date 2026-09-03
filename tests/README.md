# tests

## 为什么需要这些

在写这套测试之前，仓库里唯一的检查是 `test.py`：

```python
print(torch.allclose(o1, o2, rtol=1e-01, atol=1e-01))
```

三个问题：它只 `print` 从不 `assert`（**退出码恒为 0**，CI 里等于没有）；
`atol=1e-1` 而数据尺度就是 `0.1`，等于接受 100% 相对误差；
它构造了 `bias` 却从没调用 bias 路径。

这不是假想的风险。在做 bf16 调优时，`variants3.cu` 里一处 epilogue 线程布局写错，
`maxerr` 从 `7.81e-03` 变成 `4.06`——**kernel 正常返回，进程退出码 0**，
是靠人眼扫日志才发现的。这套测试就是为了让那一类错误没法再溜过去。

## 容差是推导出来的，不是拍出来的

单一 `atol` 无法给这个 kernel 设门：fp16 累加正常就有 ~2e-2 的最大误差，
fp32 累加只有 ~1e-3，而且两者都随 K 增长。松到能放过前者的阈值，对后者形同虚设。

[`tolerance.py`](tolerance.py) 给出的预算是：

```
tol = C · eps · scale(K) · rms(A) · rms(B) · order(M·N)

eps       该值经过的最窄格式的机器精度
          fp16 → 2⁻¹¹（10 位尾数）  bf16 → 2⁻⁸（7 位）  e4m3 → 2⁻⁴（3 位）
scale(K)  K        累加器本身是窄格式时（fp16 累加）：K 次加法各自对
                   量级 ~√K 的部分和舍入一次 → 误差 ~K
          √K       累加器是 fp32 时：累加对输出格式而言是精确的，
                   主导项是最后一次 cast，作用在量级 ~√K 的结果上
order()   √(2·ln(M·N))  —— M·N 个近高斯样本取最大值的期望
                   maxerr 是极值统计量，不建模这一项，预算在大输出上会差 4-6 倍，
                   模型就无法跨 shape 迁移
```

在 L40S 实测的**每一个** `maxerr` 上验证过（K ∈ {3072, 6144, 12288}，
M·N ∈ [0.8M, 100M]，三种「输入格式 × 累加器」组合）：
实测/模型的最差比值 **1.34**，所以 `C = 4` 留了约 3 倍余量。
对那个 epilogue bug（bf16，K=3072，maxerr 4.06）而言，预算是 0.046，**超标约 88 倍**，
不可能漏过。

`test_no_gpu.py::test_tolerance_model_bounds_measured_data` 把模型本身也纳入测试：
改了常数就会告诉你它是否还能覆盖实测数据、以及是否已经松到不成其为门。

## 分层：bf16 / fp8 是主，fp16 是遗留路径

出货的 `matmul()` 只有 fp16，但仓库调优的目标是 **bf16（训练精度）** 和
**FP8（L40S 上唯一显著快过 cuBLAS 的路径，实测 365 TFLOPS = bf16 的 1.5-1.75×）**。
测试按这个优先级组织。

| 文件 | 精度 | 需要 GPU | 作用 |
|---|---|---|---|
| [`test_bf16.py`](test_bf16.py) | **bf16** | 是 | **主**：每个 bf16 配置的精度门、配置间互相一致、8-warp 不溢出、零容差 one-hot 布局门 |
| [`test_fp8.py`](test_fp8.py) | **fp8 e4m3** | 是 | **主**：对量化参考的 kernel 正确性门、量化预算门、scale 生效门、e4m3 饱和门、P2-1 缺口哨兵 |
| [`test_variants.py`](test_variants.py) | 全部 | 是 | 跨精度的共性：占用率可启动、寄存器溢出必须被设计定律解释 |
| [`test_contract.py`](test_contract.py) | — | 是 | 形状契约；非整除 shape 的行为被钉住 |
| [`test_invariants.py`](test_invariants.py) | — | 是 | 确定性、输出不被别名、越界 canary、累加器动态范围 |
| [`test_no_gpu.py`](test_no_gpu.py) | — | 否 | 容差模型自检；`bench/` 头文件漂移门；README 契约声明 |
| [`test_fp16_structural.py`](test_fp16_structural.py) | fp16 | 是 | 遗留：出货路径的零容差布局门 |
| [`test_fp16_legacy.py`](test_fp16_legacy.py) | fp16 | 是 | 遗留：出货路径的精度门与 bias 路径 |

### 为什么 bf16 必须有自己的门，不能复用 fp16 的

- sm_80/sm_89 上 bf16 **只有一个** MMA 原子 `SM80_16x8x16_F32BF16BF16F32_TN`，
  永远是 f32 累加。误差形态和 fp16 完全不同，套用 fp16 预算不是放过垃圾就是误杀好 kernel。
- f32 累加器占的寄存器是 fp16 的两倍。`acc/thread = TM×TN/线程数` 超过 128 就溢出，
  代价约 2×，而且不查 `cudaFuncAttributes` 根本看不见。
  8-warp 配置存在的唯一理由就是压在这条线以下（[DESIGN_RULES 定律 2](../docs/DESIGN_RULES.md)）。
- 改 warp 数会改变 `kMmaPM/kMmaPN`，进而改变 epilogue 的线程布局。**写错是静默的**。

### 为什么 FP8 要两套门

e4m3 只有 3 位显式尾数（半 ulp = 2⁻⁴ = 0.0625），**把操作数量化进 e4m3 带来的扰动
远大于 kernel 内部的任何误差**。所以：

- **kernel 正确性门**：和「同一批 e4m3 值反量化后在 fp32 里相乘」的参考比。
  量化被消掉，剩下的只有累加和输出 cast，预算很紧，真 bug 藏不住。
- **量化预算门**：和全精度真值比，用 `quantisation_budget()`。
  这一条同时断言 FP8 的误差**确实大于 bf16**——否则说明操作数压根没被量化，测试是空的。

另外两条钉住 e4m3 的格式语义：`float8_e4m3fn` 的 `fn` 是 **finite, NaN only**——
它**没有 inf**，溢出直接变 **NaN** 并沿整行传播。这既是无 scaling 的 FP8 流水线的真实失效方式，
也正是 blockwise scaling 存在的理由；同时它不是静默的（静默地 wrap 成一个像样的有限值会危险得多）。

CuTe FP8 kernel（`ops.matmul_fp8`）的门在同一文件的下半部分：对量化参考的精度门、one-hot
逐位门、单元素定位门、power-of-two scale 精确门、per-row/col scale 门、输入契约门、确定性门、
全部 FP8 配置互相一致门，以及**与 `torch._scaled_mm` ≤ 1 bf16 ulp 且 <2% 元素不同**的一致性门。

最后这条是被实际 bug 教出来的：第一版 kernel 纯 tensor core 累加，对量化参考的误差仍在预算内，
但和 `_scaled_mm` 比有 645k/3.1M 个元素不同、163k 个差超过 1 ulp——sm_89 fp8 tensor core
的累加精度只有 ~2⁻¹³/步。旧的 4-ulp 门放过了它；现在的门不会。
另有 `test_fp8_tensor_core_internal_precision` 把单条 mma 内部的对消行为记录进测试日志。

blockwise 路径（`matmul_fp8_blockwise`）的门：分块 fp32 参考、**power-of-two scale + one-hot
的零容差门**（把 kb / n-block / 坐标三重索引全部钉死，扫过每个 k 块）、uniform scale 时与
per-tensor kernel 逐位相同（FMA 路对 FADD 路）、outlier 隔离门（一个 3000 的激活离群值下
blockwise 的平均误差必须比 per-tensor 好 ≥4×——这是 blockwise 存在的理由本身）、契约门。

### 零容差的结构门是最强的一层

`test_bf16.py::test_bf16_one_hot_is_exact` 和 `test_fp16_structural.py` 里，
每个期望值都是**精确可表示**的，断言的是**逐位相等**，完全绕开容差之争：

- `A[i,:] = e_j` → `C[i,n]` 必须逐位等于 `B[n,j]`（K−1 项是精确 0）
- A、B 各一个非零元 → 输出**有且仅有一个**非零元，且落在算得出的位置
- `A = I` → `C` 必须逐位等于 `B^T`
- `A = 0` → `C` 必须逐位全 0（抓未初始化累加器 / 残留 smem）

任何 tile 映射、线程布局、swizzle、epilogue 分区的错误都会在这里变成硬失败。

## 跑法

```bash
git submodule update --init --depth 1

python3 -m pytest tests/                       # 全部
python3 -m pytest tests/test_bf16.py tests/test_fp8.py -v   # 只跑主路径
python3 -m pytest tests/test_no_gpu.py         # 无需 GPU / 编译器，适合每次提交

./run_tests.sh                                 # 等价入口
./run_tests.sh --no-gpu                        # 只跑不需要 GPU 的门
```

`ops.py` 用相对路径 `load()` 扩展，所以必须**从仓库根目录**跑；`conftest.py` 会 chdir。

bf16 用的变体模块要编译（首次约 4 分钟 nvcc），构建目录固定在 `bench/build_tests/`，
之后每次跑 ninja 都是 no-op。

## 这套门被验证过确实会响

一套没被证明能抓到目标 bug 的测试只是装饰。所以用真实的那个 bug 做了注入验证：
把 `variants3.cu` 的 epilogue 线程布局改回硬编码形式（即"以为 `(32,4)` 能通用"的那个错误），
重新编译，再用同一批门去测。结果记录在提交说明里。

实测（`bench/variants3.cu` 的 epilogue 布局改回硬编码形式后，M=1024 N=3072 K=3072）：

```
v0  bf16 128x128x32 s3  4warp    maxerr=7.814e-03  budget=4.734e-02   0.2x  passes
v1  bf16 128x192x32 s3  4warp    maxerr=7.820e-03  budget=4.740e-02   0.2x  passes
v2  bf16 128x256x32 s3  8warp    maxerr=4.004e+00  budget=4.736e-02  84.5x  GATE FIRES
v4  bf16 128x192x32 s3  8warp    maxerr=3.953e+00  budget=4.734e-02  83.5x  GATE FIRES
v5  bf16 128x256x32 s4  8warp    maxerr=4.318e+00  budget=4.736e-02  91.2x  GATE FIRES
v7  bf16 128x192x32 s4  8warp    maxerr=4.301e+00  budget=4.740e-02  90.7x  GATE FIRES
v8  bf16 128x128x64 s3  4warp    maxerr=4.178e+00  budget=4.738e-02  88.2x  GATE FIRES
v10 bf16 128x128x32 s3  8warp    maxerr=3.844e+00  budget=4.736e-02  81.2x  GATE FIRES
v12 bf16 64x256x32  s3  8w cb1   maxerr=4.214e+00  budget=4.737e-02  89.0x  GATE FIRES
v14 fp16 128x256x32 s3  8warp    maxerr=4.559e+00  budget=3.282e-01  13.9x  GATE FIRES
v15 fp16 128x192x32 s3  8warp    maxerr=3.946e+00  budget=3.285e-01  12.0x  GATE FIRES
...
10/15 variants rejected by the derived budget
```

**通过的 5 个恰好是两处线程布局碰巧相等的配置**——
`kMmaPM = kThreadNum/(kTileK/8)` 且 `kMmaPN/8 = kTileK/8` 时两者重合，bug 不可见。
这正是[定律 3](../docs/DESIGN_RULES.md) 要讲的事，也是当初这个 bug 能藏住的原因：
原始配置刚好落在那个巧合上。所有 8-warp bf16 配置（即推荐的 bf16 路径）全部被拒。

## 目前预期为 xfail 的项

`test_contract.py::test_indivisible_shape_is_rejected_or_correct` 现在是 **xfail**：
kernel 没有 predication，`N=3000` 时 3,072,000 个元素里有 73,620 个静默算错。
这一条写成「要么拒绝该 shape，要么算对」，等
[docs/ROADMAP.md](../docs/ROADMAP.md) 的 P0-1 落地后它会转绿，**届时必须把 xfail 标记删掉**
——一个在修复后还静默通过的测试会让修复慢慢腐烂。
