# 定位：对比 NVIDIA 栈，优势在哪、该用在哪

全部结论来自 L40S 实测（[BENCHMARK.md](BENCHMARK.md)、`bench/data/*.log`）。

## 一句话

**在 L40S 上做 FP8 推理（尤其 decode 区间和 blockwise 量化），本仓有真实且可观的优势——
这恰好是 NVIDIA 官方栈在 sm_89 上照顾最少的角落；通用 GEMM 和训练场景没有优势，也不该往那儿投。**

## 四个真实优势

### 1. FP8 小/中 M —— decode 区间赢 60%

| M（N=3072, K=3072） | NVIDIA（`_scaled_mm`→CUTLASS sm89） | 本仓 | 优势 |
|---|---|---|---|
| 1024 | 79.6us / 243 TF | **49.2us / 392 TF** | **1.62×** |
| 4096 | 213.4us / 362 TF | 204.2us / 379 TF | 1.04× |
| 8192×12288 | 1880.3us / 329 TF | 1840.4us / 336 TF | 1.02× |

大 M 双方都贴硬件上限（~360-400 TF），打平；小 M 的 60% 来自**特化**：NVIDIA 的 kernel
要服务所有 shape（predication + 通用 tile 启发式），且 sm_89 的 142 SM 在其调优优先级里
排在 H100 之后。M≤2048 正是**推理 decode / 低并发 serving 的工作区间**。

### 2. Blockwise FP8（DeepSeek/W8A8）on sm_89 —— 生态空档

`torch._scaled_mm` 不支持 blockwise；**vLLM 把 CUTLASS blockwise 路径门在 sm90+、
SGLang 门在 sm120，L40S 上两者都回落到 Triton kernel**——而 Triton 在 sm89 dense GEMM
上实测全面落后 cuBLAS 13-100%（[附录 #6](APPENDIX_PITFALLS.md)）。
本仓 blockwise：64.4us @ 1024×3072×3072。该 shape 仍走 kTileK=64 的 128×192（wave 拟合
0.90，压过 promotion 的节省）；其余 M 已切到 kTileK=128，blockwise 相对 per-tensor 的开销
从 +31% 降到 +11%，分发表全区间 1.11-1.42×（[BENCHMARK](BENCHMARK.md)）。
已完成直接 A/B（同输入同语义，`bench/data/blockwise_ab.log`）：**18 组可比 shape 赢 16 组，
1.08-1.93×**，最大优势区 M=512-1024（1024×3072×3072：67.0us vs 129.6us = 1.93×）；正确性同级。
输的 2 组是小 M + 大 K（M≤256, **K=6144**）：128×192 tile 只铺 16-24 个 CTA，142 SM 空转，
vLLM 的 BLOCK_M=64 占用更满。**注意这是 K=6144 的特定效应**——后续小 M 专项基线
（`bench/data/smallm_baseline.log`）显示 K=3072/4096 下 vLLM Triton 在整个小 M 区间垫底
（69-107us，我们 47us，cuBLAS bf16 27-38us），并非普遍更强。另一条生产事实：vLLM 的 L40S tuned 表只有 4 个 (N,K)，
其余 shape 全走默认 config——上表就是生产 vLLM 在这些 shape 的真实行为。

### 3. 已知 shape 的部署

shape 固定时按 [定律 1](DESIGN_RULES.md) 的 wave 量化选 tile，稳定吃到 cuBLAS 启发式在
142 SM 上留下的 8-15%（fp16 侧 1.13-1.42× 已测）。

### 4. Epilogue 自主权

本仓可自定义 epilogue；bias 广播、scale-in-promotion、B2 和 SwiGLU 已有实现。
可定制性是实现能力，性能优势由对应形状和执行方式的测量决定。

## 没有优势的地方

| 场景 | 现状 | 结论 |
|---|---|---|
| 通用 bf16/fp16 GEMM | 最好 0.94-1.05×，仅 wave 对齐点例外 | 别拿它换 cuBLAS |
| 训练 | 只有 TN forward；backward 需 NT/NN 的 dgrad/wgrad，均无 | 现阶段是推理算子 |
| N 任意的模型 | 契约放宽为 **N%192 或 N%128**（自动分发），4096/8192 系已可用；5120/1536 等仍不可用 | 覆盖主流 hidden size，非任意 N |
| Hopper (H100+) | sm_89 特化，无 TMA/wgmma | 不可移植，NVIDIA 领先代差级 |
| 维护 | cuBLAS 每版免费变快；本仓每个数字要自己重测 | 只投 niche，不铺面 |

## 小 M（decode 区间）已打通

M predication + 按 wave 占用率的 6 档 tile 分发落地后，**M 从"≤64 完全不支持、128-512 落后
1.25-1.59×"变成全区间领先**（N=K=3072，同轮实测，`bench/data/smallm_after.log`）：

| M | 优化前 | **优化后** | `_scaled_mm` | cuBLAS bf16 | vLLM Triton | 我们 vs 最优对手 |
|---|---|---|---|---|---|---|
| 1 | 不支持 | **24.6us** | 28.9 | 36.2 | 78.3 | **1.17×** |
| 7 | 不支持 | **23.6us** | 28.5 | 26.7 | 70.3 | **1.13×** |
| 32 | 不支持 | **23.9us** | 28.4 | 28.9 | 70.1 | **1.19×** |
| 64 | 不支持 | **23.9us** | 28.8 | 34.1 | 69.6 | **1.20×** |
| 128 | 47.1us | **24.1us** | 29.6 | 29.9 | 70.0 | **1.23×** |
| 256 | 47.5us | **28.8us** | 33.5 | 38.3 | 71.7 | **1.16×** |
| 512 | 47.8us | **39.5us** | 45.6 | 61.7 | 80.2 | **1.15×** |

N=K=4096 同样全区间领先（M=1：cuBLAS bf16 59.1us → 我们 23.8us）。达成带宽从 225-296 GB/s
提到 383-444 GB/s。两点意外：**blockwise 在小 M 反而快于 per-tensor**（M=1：22.2 vs 24.6us，
推测 scale 的 FMA 填进了本来空转的发射槽）；**vLLM Triton 在小 M 全区间垫底**。

> 口径：优化前后跨两轮（本轮频率更高），但与 cuBLAS / `_scaled_mm` 的对比是**同轮内**的，
> 结论以同轮对比为准。

## 冲刷 L2 场景——按路径看结果

本仓此前所有 benchmark 都在紧循环里反复调用同一组权重，**权重常驻 96 MB L2**
（证据：cuBLAS 达成1110 GB/s，超过864的HBM规格）。真实serving的缓存复用
取决于层序、权重规模和调度。`bench/bench_cold_l2.py` 在每次计时前写满 160 MB
缓冲区冲刷 L2（冲刷不计入计时），结果 `bench/data/cold_l2.log`：

| shape | 热态优势 | **冷态优势** | blockwise 冷态 |
|---|---|---|---|
| 128×3072×3072 | 1.55× | **1.33×** | 1.21× |
| 1024×3072×3072 | 1.56× | **1.41×** | 1.22× |
| 4096×3072×3072 | 1.11× | **1.13×** | **0.91×** |
| 1024×4096×4096 | 1.22× | **1.06×** | **0.89×** |
| 4096×4096×4096 | 1.04× | **1.01×** | **0.79×** |

这些测点的 per-tensor cold 比值仍为1.01–1.41×，blockwise大形状为0.79–0.91×。
缓存冲刷改变访存与复用状态；仅凭时间差不能证明具体scale load是因果。已有寄存器
scale缓存实验负收益并回退，不能从本表自动升级为“必做”。真实serving需测其真实
层序、batch与缓存复用，cold不构成全部部署的上下界保证。

## 契约现状

| 维度 | 契约 | 说明 |
|---|---|---|
| M | **任意**（含 1） | ZFILL predication，读侧零填充、写侧 `copy_if` 屏蔽 |
| N | %64（192/128 是快路径） | 6 档 tile 按 wave 占用率自动分发 |
| K | %64（blockwise 另需 %128） | |

## 当前部署与后续验证

任意正 M 与 N%64 的 FP8 契约、六档 tile 分发、caller-owned `out=` 均已实现；
N%128 的主流 hidden-size 家族已有专用菜单。部署先确认真实 shape、量化语义与执行方式。

B2 与 SwiGLU epilogue 已实现。grouped B2 在列出的 T=32/256/2048 形状有正收益，
T=1 为负；dense B2 与 SwiGLU 的 graph 测点均为负。完整三种计时结果见
[BENCHMARK](BENCHMARK.md)。这些是算子结果，连续 MoE 链和 Qwen3/Qwen3.5 serving
仍需端到端验证。

API 正确性与 CUTLASS packed conversion/CuTe gather/layout 已完成最终安全验收与固定点 A/B，
以及真实链的剩余成本；不能由单 GEMM 或分段时间相加推导整链收益。
