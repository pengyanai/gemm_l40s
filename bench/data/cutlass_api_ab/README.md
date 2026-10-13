# CUTLASS API A/B

在 L40S SM89 上复现：

```bash
python bench/reproduce_cutlass_api_ab.py
bash bench/validate_cutlass_api.sh
```

`manifest.json` 给出实际源码 SHA256 与 CUTLASS submodule commit。各 patch 从已验收的最终
header 反向恢复一个阶段；公共 short-K、输入/输出契约、stream、shared-memory drain 和
CTA barrier 保持一致。复现脚本检查 hash，逐阶段 touch/rebuild 并保存独立 `.so`。

`results.json` 保存固定 dense/grouped 两形状、相邻阶段12轮AB/BA交替的全部计时样本。
输出buffer均预分配，每次CUDA graph capture20调用。`metadata.json` 保存GPU/软件版本及
binary SHA256。`run.log` 保存明确退出状态，`validation.log` 和 `acceptance.json` 保存
全量pytest、转换逐字节探针、memcheck和racecheck的最终验收证据。

三项改动：scalar FP8转换→NumericArrayConverter八元素转换与64-bit store；
现有Swizzle→静态类型等价的canonical SW128；手写gather copy→CuTe IndexedGather与ZFILL。
逐元素FP8字节和scale要求零差。跨GEMM tile的累加顺序不纳入这项API等价门。

数值与性能结论仅覆盖记录形状；普通数值测试通过不能代替racecheck。
