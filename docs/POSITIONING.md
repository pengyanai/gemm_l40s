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

GEMM + bias + 激活 + 量化写出一趟做完，是 cuBLAS 给不了的。bias（stride-0 广播）与
scale-in-promotion（blockwise 的 FMA）已演示了这个模式；真正的融合算子是后续价值所在。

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

## Serving 真实工况（冷 L2）——优势幸存，但要分路径看

本仓此前所有 benchmark 都在紧循环里反复调用同一组权重，**权重常驻 96 MB L2**
（证据：cuBLAS 达成 1110 GB/s，超过 864 的 HBM 规格）。真实 serving 里两次调用同一层之间
隔着整个模型的其它层，权重早被冲出 L2。`bench/bench_cold_l2.py` 在每次计时前写满 160 MB
缓冲区冲刷 L2（冲刷不计入计时），结果 `bench/data/cold_l2.log`：

| shape | 热态优势 | **冷态优势** | blockwise 冷态 |
|---|---|---|---|
| 128×3072×3072 | 1.55× | **1.33×** | 1.21× |
| 1024×3072×3072 | 1.56× | **1.41×** | 1.22× |
| 4096×3072×3072 | 1.11× | **1.13×** | **0.91×** |
| 1024×4096×4096 | 1.22× | **1.06×** | **0.89×** |
| 4096×4096×4096 | 1.04× | **1.01×** | **0.79×** |

三条结论：

1. **per-tensor 路径的优势幸存**：全部 shape 仍 ≥1.01×，小/中 M 保住 1.33-1.41×。
   价值主张在真实工况下成立。
2. **blockwise 在大 shape 冷态下反转成劣势**（0.79-0.91×）。它每次 promotion 都要读 scale，
   热态里这些读藏在 L2 中看不出来，冷态下变成真实访存。
   → [L40S_OPPORTUNITIES](L40S_OPPORTUNITIES.md) 里「scale load 去重缓存」的优先级应上调。
3. **cold/hot 比值暴露各实现的 L2 依赖度**：M=128 时 cuBLAS 慢 1.73×、`_scaled_mm` 只慢 1.46×，
   对手相对更抗跌，所以我们的优势在小 M 缩水最多（−14%）。

> 口径：这是「每次调用前 L2 全冷」的极端下界，真实 serving 介于冷热之间（同层的 A 可能还热）。
> 结论应读作**优势的下界**。

## 契约现状## 契约现状

| 维度 | 契约 | 说明 |
|---|---|---|
| M | **任意**（含 1） | ZFILL predication，读侧零填充、写侧 `copy_if` 屏蔽 |
| N | %64（192/128 是快路径） | 6 档 tile 按 wave 占用率自动分发 |
| K | %64（blockwise 另需 %128） | |

## 把 niche 坐实还差的事
1. ~~vLLM Triton blockwise A/B~~ **已完成**（见上）。剩余 gap：**M<128 不支持**（契约 M%128，
   vLLM 任意 M），且 **M≤512 时 cuBLAS bf16 / `_scaled_mm` 仍最快**。
   小 M 专项基线定量了这个 gap 并指出它**完全由 wave 数决定**（定律 1）：

   | wave | 0.11 | 0.23 | 0.45 | 0.90 |
   |---|---|---|---|---|
   | 我们 / `_scaled_mm` | 0.63× | 0.71-0.80× | 0.96× | **1.23×** |

   盈亏平衡在 wave≈0.5，稳赢要 ≥0.9。实测**不是带宽受限而是占用受限**（M 128→512 时
   FLOP 翻 4 倍而时间只涨 1.5%），所以填满 CTA 直接兑现加速——**已完成，见上表**。
2. ~~N%128 tile 变体~~ **已完成**：`Fp8Config128`（128×128×64 s3 8w P2，206 regs 无溢出）+
   `N%192→N%128` 自动分发。N=4096 系实测 vs `_scaled_mm`：M=256 **1.06×**、M=1024 **1.13×**、
   M=4096 1.03×、M=128 0.90×（同样是小 M 占用不足）。
2. **N%128 tile 变体**：解锁 4096/5120/8192 hidden-size 家族，niche 才能覆盖主流模型。
