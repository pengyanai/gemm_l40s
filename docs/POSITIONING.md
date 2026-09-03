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
本仓 blockwise：68.2us @ M=1024（per-tensor 52.6us 的 +29%）。
已完成直接 A/B（同输入同语义，`bench/data/blockwise_ab.log`）：**18 组可比 shape 赢 16 组，
1.08-1.93×**，最大优势区 M=512-1024（1024×3072×3072：67.0us vs 129.6us = 1.93×）；正确性同级。
输的 2 组是小 M + 大 K（M≤256, K=6144）：128×192 tile 只铺 16-24 个 CTA，142 SM 空转，
vLLM 的 BLOCK_M=64 占用更满。另一条生产事实：vLLM 的 L40S tuned 表只有 4 个 (N,K)，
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

## 把 niche 坐实还差的事

1. ~~vLLM Triton blockwise A/B~~ **已完成**（见上）。剩余 gap：**M<128 不支持**（契约 M%128，
   vLLM 任意 M），且 **M≤256 时 cuBLAS bf16 仍最快**——两个 FP8 kernel 都没为极小 M 调优。
   接 serving 需要小 M tile（64×N）或 Split-K。
2. ~~N%128 tile 变体~~ **已完成**：`Fp8Config128`（128×128×64 s3 8w P2，206 regs 无溢出）+
   `N%192→N%128` 自动分发。N=4096 系实测 vs `_scaled_mm`：M=256 **1.06×**、M=1024 **1.13×**、
   M=4096 1.03×、M=128 0.90×（同样是小 M 占用不足）。
2. **N%128 tile 变体**：解锁 4096/5120/8192 hidden-size 家族，niche 才能覆盖主流模型。
