# 附录：负结果与避坑速查

每条一行：现象 → 根因 → 规避。只留关键特征；数字与完整现场在"证据"列的日志/文档里。
正文各 md 中的负向内容均收拢至此。

| # | 现象 | 根因 | 规避 | 证据 |
|---|---|---|---|---|
| 1 | L2 group-M rasterization 无收益，大 shape 反慢 4-8% | **前提是 96MB L2 装得下整个 B**；A 已沿 grid.x 天然复用 | B 装得下就别做。⚠️ 前提会被违反：lm_head 的 B 有 297MB，此时 N-fast 网格每行 M-block 都要重读整个 B，换成 M-fast 拿到 **1.72-2.18×**（见 `mfast_grid_ab.log`，`prefer_m_fast()` 按 N·K vs L2 运行时判断） | `round2_bf16_swizzle.log` |
| 2 | "fp16 累加比 f32 快 2.2×"是假象 | 对照组 f32acc 寄存器溢出（255+256B lmem）；无溢出对照仅 1.06× | 做累加位宽 A/B 前先查 `lmem` | `round1_full.log`，[定律 2](DESIGN_RULES.md) |
| 3 | 16-warp 全配置溢出 + 全 shape 落后 | `__launch_bounds__(512)` 把寄存器上限压到 128/线程 | promotion 类 kernel ≤8 warp | `fp8_sweep.log` |
| 4 | 16-warp 下 `illegal memory access` | tile 行数除不尽 G2S 行 tiler `kThreadNum/(kTileK/16)`，cute 静默越界 | `static_assert` 已加进 `gemm_fp8_tn.cuh` | [定律 4](DESIGN_RULES.md) |
| 5 | per-atom promotion 反而慢（54.5 vs 49.2us） | 8 ALU op/mma，成本从寄存器转移到发射槽 | 用 P2（全片段 scratch，每 64K FADD） | `fp8_sweep.log` |
| 6 | Triton 全面落后 cuBLAS 13-100%，且写不了 BN=192 | `arange` 必须 2 的幂；而 192 正是 wave 对齐来源 | L40S dense GEMM 用 CuTe 手写 | `triton_autotuned.log` |
| 7 | arch 8.0↔8.9、CUTLASS 3.5→4.7.1 对现有 kernel 零性能差 | 升级价值只在新原子（`mma_sm89.hpp` FP8、`ZFILL`） | 为 FP8 升级，不为升级而升级 | `round3_cutlass42_sm80_fp8.log` |
| 8 | `extern __shared__ T shm_data[]` 编译失败 | 模板类型同 TU 无法两种 T 实例化 | `char smem_raw[]` + `reinterpret_cast` | [定律 3](DESIGN_RULES.md) |
| 9 | 改 warp/kTileK 后**静默算错**（maxerr 7.8e-3 → 4.06，退出码 0） | `(32,4)` 线程布局字面量是巧合，G2S/S2G 语义不同 | 按 [定律 3](DESIGN_RULES.md) 公式推 + `static_assert`；注入验证：10/15 配置被测试门拒绝 | `tests/README.md` |
| 10 | 非整除 shape 三种死法：M→越界写 147KB；N→静默错 73620 元素；K→misaligned crash | fp16 kernel 无 predication | FP8 路径已有 `TORCH_CHECK`；fp16 见 [ROADMAP P0-1](ROADMAP.md) | `shape_guard_probe.log` |
| 11 | 提占用率无收益：2 CTA/SM 反慢 8-12%；不溢出时加 warp 慢 6-9% | kernel 访存/流水受限，非延迟受限 | warp 数只在溢出时加（定律 2 的边界） | `round4_bf16_tuning_c471.log` |
| 12 | e4m3 的 outlier 迷思：3000 的离群值对 per-tensor 无害 | e4m3 是浮点格式，缩放不掉相对精度；动态范围 >3×10⁴ 才下溢进次正规区 | blockwise 防的是极端动态范围，不是一般 outlier | `tests/test_fp8.py` docstring |
| 13 | Python 包装比 kernel 贵 1/3（67.6 vs 49.6us） | 默认 scale 每调用 `torch.ones(1)`×2 = 两次额外 launch ≈18us | 按 device 缓存（`ops.py` 已修） | `fp8_blockwise_bench.log` |
| 14 | 编译报 `cusparse.h: No such file` | `ATen/cuda/CUDAContext.h` 连带引入，容器无此头 | 只要 stream 就用 `c10/cuda/CUDAStream.h` | commit `27bed04` |
| 15 | smem 超限静默变 `ctas_per_sm=0`，运行时才 `LaunchOutOfResources` | 属性查询不报错 | launch 前查 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | [定律 1](DESIGN_RULES.md) |
| 16 | `kValRepN` 降到 1 编译失败 | `ldmatrix.x4` 强制值级重复 ≥2 | 想降须换 `SM75_U32x2_LDSM_N` | [DESIGN_RULES 附](DESIGN_RULES.md) |
| 17 | `Biasshm` 声明未用且指向 smem 分配界外 | `kShmSize = max(AB, C)` 不含 bias 区 | 启用前先补 `kShmSize`（[ROADMAP P3-1](ROADMAP.md)） | `gemm_tn.cu` |
| 18 | kStage/kTileK 盲调正负各半；64×256 tile 全 shape 最差（0.81-0.92×） | 全是 shape 相关参数 | 进 tile 分发表按 [定律 1](DESIGN_RULES.md) 选，不做全局默认 | `round4_bf16_tuning_c471.log` |
| 19 | Epilogue C 暂存区写坏 A 的 smem | C 复用 sA 一级空间，要求 `kTileM×kTileK ≥ kMmaPM×kMmaPN×kSmemLayoutCBatch` | 不满足时 `kSmemLayoutCBatch=1`（static_assert 已守） | [DESIGN_RULES 附](DESIGN_RULES.md) |
| 小 M + 大 K 时大 tile 反输 Triton | 128×192 在 M≤256 只铺 16-24 CTA/142 SM，占用不足压过单 CTA 效率 | M≤256 需小 M tile（BLOCK_M=64 级）或 Split-K | `blockwise_ab.log`（128/256×3072×6144: 0.90/0.93×） |
| 跨轮 bench 绝对值漂移 ~15% | GPU 频率/热状态差异，非代码回归 | 每轮带同一回归 shape，跨轮只比比值不比绝对值 | `fp8_n128_bench.log` vs `fp8_sweep.log` 同点 1.66× vs 1.62× |
| blockwise 开销随 N 增大 | N=4096 跨 32 个 scale 块（3072 只 24），promotion 的 scale load 更分散 | 预期 +26%(N=3072)~+40%(N=4096)；去重缓存可降 | `fp8_n128_bench.log` |
| 把 HBM roofline 当小 M 的目标 | B 常驻 96MB L2（fp8 9.4-16.8MB），cuBLAS 实测 1110 GB/s 已超 864 HBM 规格 | 小 M 的约束是内存级并行度不是 HBM；判据用 wave 数不用 roofline | `smallm_baseline.log` |
| 用单点结论推广跨 K 的强弱 | vLLM Triton 在 M≤256 赢我们只在 K=6144 成立，K=3072/4096 下它全区间垫底 | 对手强弱要按 (M,N,K) 三维看，别只按 M | `blockwise_ab.log` vs `smallm_baseline.log` |
| compute-sanitizer 在本容器不可用 | pip 装的 12.9.79 与驱动 535.230.02（CUDA 12.2 代）不兼容，对平凡 CUDA 程序也报 "terminated before first instrumented API call" | 别当它是 kernel 的问题；写侧越界改用 out= 参数的确定性 canary（见 ROADMAP） | 平凡程序复现 |
| 每次 launch 调 `cudaFuncSetAttribute` | 它是真正的驱动调用，小 M 下 kernel 本体才 ~14us，开销完全可见（实测端到端 +96%） | 提升 smem 上限是 per-kernel 属性，用函数内 `static` 做成一次性 | `wrap.log`：修复后 +96% → +6.8% |
| 从 GPU 冷态起测阶梯 | 空闲时钟 210 MHz，扫描过程中爬到 1965 MHz——小 M 在低频测、大 M 在高频测，表内部不可比 | 测量前先跑满负载预热到时钟稳定，并在文档标注跨梯子只比比值 | `LADDERS.md` 口径节 |
| `os.environ.setdefault` 设 `TORCH_CUDA_ARCH_LIST` | 它只看 key 是否存在、不看值是否为空；pod 里该变量是空值 → 未被覆盖 → nvcc 为 7 个架构各编一遍 | 无条件赋值（`os.environ.get(...) or "8.9"`）；单模块编译 1116s → 218s | 实测 5.1× |
| 上一条只修了一处 | 当时改了 `tests/conftest.py`，`gemm_l40s/ops.py` 的同一行留到后来才发现——所有 bench 脚本都自己显式设了环境变量，恰好把它盖住 | 这类"进程级全局设置"的坑要按**入口点**清点，不是按出现次数；库自己的入口是最该修的那个 | 复现于一个没设环境变量的新脚本 |
| 梯子的第一个测点 | 从相对冷的状态起测，K=512 两轮给出 1.40× 与 0.93×（`_scaled_mm` 45.4→66.1us） | 预热覆盖到第一个真实测点，或首位插一个丢弃的哑测点 | `ladders.log` vs `ladders_mnk_fixed.log` |
| 用「重跑」代替「对照」 | 重复只能测噪声，解耦不了混淆变量：顺序梯子里「K 更大」与「跑得更靠后」完全混淆 | 配对测量（同迭代内紧邻计时）让共模时钟在比值中抵消 + bootstrap CI + 事先定死判据 | `k_dip_ab.log` |
| 只看比值判断性能异常 | 比值下降有两种成因——我方变慢或对方变快。K=8192 的「凹陷」实为 `_scaled_mm` 在 K≈7936 换 kernel 变快 9%，我方曲线完全平滑 | 看双方绝对值并除掉线性趋势（如 us-per-1k-K） | `k_dip_mechanism.log` |
| X-macro 的 tile 表里放模板 Config | 预处理器在编译器看到模板前就按逗号切参数，`GemmConfig<128,192,64,3,2,4,2>` 被当成 7 个实参 → "passed 10 arguments, but takes just 3" | 二选一：(a) Config 放最后、行宏收 `...`/`__VA_ARGS__`；(b) 先给 Config 起类型别名，行里就没有逗号——出货表 `gemm_fp8_tn.cu` 用的是 (b)，所以从没踩过 | `bench/tile_table.hpp` 头注释 |
| 照名字猜 MMA 累加器的 (m,n) 归属 | `SM80/89` 原子的两个 sub-mode 与 "(rows, cols)" 直觉相反：实测 **m 由 `(v1, im)` 决定、n 由 `(v0, in)` 决定** | 任何按 (m,n) 分组的 epilogue 优化（scale 去重、按行归约）先用 `bench/probe_layout.cu` 打印真实坐标 | 猜错导致 8 个测试挂、98304 元素错 49113 |
| 给已接近寄存器上限的 kernel 加"省算力"的缓存 | blockwise 128×192 本就 255 regs + 72B spill；scale 去重再吃 ~20 regs，省下的乘法抵不过多出来的 spill | 加缓存前先量 `regs`/`lmem`（`tile_table.hpp` 的 `base_attrs`）；已 spill 的 tile 只能减寄存器不能加 | 1024×3072×3072 冷态 1.22× → 1.14×，已回滚 |
| 杀掉编译中的进程 | torch 的 `cpp_extension.load` 用 `build_dir/lock` 做互斥，进程被 kill 时锁不会释放；此后每次 load 都**无声挂起**（无输出、无超时），看起来像编译很慢 | 杀完顺手 `rm -f <build_dir>/lock <build_dir>/.ninja_lock`；`build_dir` 由 `ops.py` 指定为仓内 `build/`，清 `~/.cache/torch_extensions` 无效 | 两个进程各挂 13 分钟，日志 0 字节 |
| 用计时验证一个确定性的选择 | 分发选中哪个 tile 是 (M,N) 的确定函数；拿它与**上一轮**的 forced-tile 计时比，被 4-15% 跨轮漂移淹没——tile 完全没变的那个 shape 同样"慢 11%" | 直接问选择器：`ops.fp8_tile_choice(M, N, blockwise)` 返回 `{id, TM, TN, kTileK, kStage}`，并用它写断言测试 | 8 个 shape 全被误标 MISMATCH |
| `pgrep -f <script>` 判存活 | 模式串同时匹配到自己那条 `remote-cli job exec ... pgrep -f <script>` 命令行，恒返回 ≥1 | 用 `pgrep -f` 时排除自身，或改判日志尾部的完成标记 | 监控连报两次假 done |
| 后台任务把 stderr 丢进 `/dev/null` | 崩溃时日志文件已被 `open(...,'w')` 建出来但 0 字节，与"还在编译"完全同形 | 脚本自身 `try/except` 把 traceback 写进同一个日志 | 排查绕了两轮 |
| 把占用率当吞吐倍数（`waves = CTA/(SM×occ)`） | 同 SM 上并存的 CTA 共用 tensor core，occ 买的是延迟遮蔽不是两倍吞吐；写进分母后"占用率高"反成扣分项，且窄 tile 翻倍的 CTA 数被 occ 精确抵消 → 候选全平票 | 轮数只除 SM 数；占用率不进打分。实测 M=16 由此选错 tile 慢 **4.03×** | `grid_sweep.csv`，`tile_cost()` |
| 用启发式绕过缺项的打分函数 | "最宽优先 + 空转才让路"治住了大 M，但它只是把"窄 tile 多读操作数"硬编码成顺序偏好；病因还在，换个区间就复发 | 把缺的项写进代价（流量项、promotion 项），argmin 直接可用，启发式随之删除 | 定律 1 改写前后 |
| 拿一张表既拟合又验证 | 8 个点上调出来的判据无法区分机制与噪声 | 网格按一个自由维度切两半（这里是 K），一半定常数一半只用来验；并检查常数是否落在平台中段 | K=4096 拟合 / K=8192 留出 |
| 结论只记住了做法、丢掉了前提 | 「rasterization 在这张卡上无收益」被当成普适结论，但它成立仅因为 B 装得进 L2；换个 N 就反转（B=297MB 时该做法值 2.18×，B=64MB 时做了亏 9%） | 每条否定结论都要把**前提**一起记下来，并在新形状上先检查前提是否还成立 | `mfast_grid_ab.log` 七个 shape 按 B 是否超 L2 干净分成两组 |
| 在 eager 下比较两个 kernel 的效率 | 每次调用的固定开销（Python+pybind+分配+发射，实测 10-15us）同时加在分子分母上，把比值**压向 1**；QKV 合并 eager 读作 1.91×，graph 下实为 2.71× | 算子效率一律在 CUDA graph 回放下比；eager 数只能用来估调用方的总成本 | `qkv_merge_graph.log` |
| 用 `static` 做「每个 kernel 只初始化一次」 | `ensure_smem_cap<Config, Kern>(Kern kern)` 的 static 按模板实参去重，而同一 kernel 模板的两个实例化（`<C,false>` / `<C,true>`）**函数类型相同** ⇒ 共用一个 static ⇒ 只有先启动的那个抬了动态 smem 上限，后启动的**启动失败**，输出留在未初始化状态 | kernel 作为**非类型模板参数**传入，每个 kernel 一个实例化；不能退化成每次 launch 都设属性（实测 +96%） | `moe_canary.py`：护栏 0 clobbered 但后跑的 kernel 仍错 |
| 把「谁先跑谁对」读成内存越界 | 启动失败与越界写产生同样的「后跑的坏掉」，但前者不改任何数据 | 先放护栏：护栏干净 ⇒ 不是越界 ⇒ 转去查启动本身（属性、smem、grid） | 同上；为此错误归因了两次 |
| 拿被测对象当参照 | 探针里的 dense 参照被当作地面真值用了一路，却从没与出货路径比过——而它恰恰是被污染的那一侧，导致「grouped 错」的读数完全反了 | **先确认量具**：三方对照（出货 / 探针参照 / 被测）是第一步，不是第八步 | 三方一跑出 `shipped vs probe-dense = 0` 立刻翻案 |
| 新文件里重犯已归档的坑 | `moe_canary.py` 又写了 `os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ...)`，为 sm_75 编译后 ptxas 报 `cp.async requires sm_80` | 附录里已有的坑要在**新文件模板**里就规避掉，不能只修一次出现的地方 | 本表上方同名条目 |
| 把 lm_head 的网格结论直接搬到 grouped MoE | 推理是「同一专家的多个 M-block 会各自重读该专家的权重，所以要 M-fast」——两处都错：M-fast 让相邻 CTA 变成**不同**专家（正是要避免的），而单专家权重只有 3MB、L2 本来就装得下，重读根本不发生 | 搬运一条结论前先问它的前提在新场景下是否成立（这里是「B 装不进 L2」）；实测 0.85-1.00×，从不更好 | `moe_mfast_ab.log` |
