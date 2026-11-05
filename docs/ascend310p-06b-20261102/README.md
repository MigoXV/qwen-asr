# 单 NPU 310P / Qwen3-ASR-0.6B 实测数据

结果与方法见 [实测报告](../ascend310p-06b-20261102.md)。

- `results.json`：汇总；每组原始元数据保留实际镜像和源码提交。
- `latency-4-16.json`、`latency-4-16-*`：4/8/16 并发延迟补测，每档三轮、每轮至少 20 秒，独立于吞吐验收汇总。
- `final-*`：首次正式矩阵，15 轮、13,354 次请求，全部成功且逐字匹配原生参考。
- `post-backlog-*`：修复内部连接队列后，在新镜像上的完整 RPC 复验。
- `pre-backlog-failure`：首次 256 路完整音频预热失败证据，不计入成功吞吐。
- `final-quality-*`：16 kHz、8 kHz 各 946 次混合长度逐字一致性检查。
- `native-correctness.json`：同权重原生 FP16 参考，eager 耗时只作诊断。
- `deployment*.json`、`runtime.json`、`service-validation.json`：设备、挂载、版本、配置和接入验证。
- `audio/`：16 kHz 测试片段和 8 kHz 衍生 WAV；`audio-manifest.json` 记录格式、时长和 SHA256。
- `hotspots*.json`、`hotspots-*/`：采样分析与原始算子/API 统计。
- `*-hardware-kernels.jsonl.gz`：从原始 trace 提取的全部计算 kernel 区间，保留流、类型、时刻与时长。
- `profile-manifest.json`：完整 trace 的 SHA256、大小及紧凑区间数量。完整 trace 留在 w200。
- `final-trace-union.json`：跨流合并后的计算覆盖率，以及最长 CPU 标量等待与设备计算的重叠。
- `exploration/`：早期参数探索；其中的 30 秒负载早于业务长度约束，未混入最终业务验收。

各压测目录的 `raw.jsonl` 包含每轮、每请求的结果，`resources.jsonl` 保留原始设备采样，
`analyzed.json` 只关联正式轮次内的采样并核对参考转写，`summary.csv` 可直接读取。
失败请求的音频不会贡献成功吞吐，预热与 profiler 轮次不计入正式计时。
